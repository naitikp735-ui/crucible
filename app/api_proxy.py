"""Bearer-auth reverse proxy for the local model API: per-key prompts, daily limits, request logs."""
import argparse
import hmac
import json
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .db import count_usage_today, find_api_key, log_api_request

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
              "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length"}


def _bearer_token(header: str) -> str:
    parts = str(header or "").split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return ""


def _is_chat_completions(path: str) -> bool:
    return path.strip("/") in ("v1/chat/completions", "chat/completions")


def _is_generation(path: str) -> bool:
    return path.strip("/") in ("v1/chat/completions", "chat/completions",
                               "v1/completions", "completions")


def merge_system_prompt(payload, system_prompt):
    """Add the key's saved system prompt as one leading system message.

    A client system message is kept after the server prompt inside the same
    message; every other message stays in order. Empty saved prompts leave the
    request untouched.
    """
    prompt = str(system_prompt or "").strip()
    if not prompt or not isinstance(payload, dict):
        return payload
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return payload
    client_systems, rest = [], []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "system":
            content = m.get("content")
            if isinstance(content, str):
                if content.strip():
                    client_systems.append(content.strip())
            else:
                rest.append(m)
            continue
        rest.append(m)
    return {**payload, "messages": [
        {"role": "system", "content": "\n\n".join([prompt] + client_systems)},
        *rest,
    ]}


def _prompt_from_payload(payload):
    if not isinstance(payload, dict):
        return ""
    msgs = payload.get("messages")
    if isinstance(msgs, list):
        users = [str(m.get("content") or "") for m in msgs
                 if isinstance(m, dict) and m.get("role") == "user"]
        text = users[-1] if users else (str(msgs[-1].get("content") or "") if msgs else "")
        return text[:2000]
    if payload.get("prompt") is not None:
        p = payload.get("prompt")
        return (p if isinstance(p, str) else json.dumps(p, ensure_ascii=False))[:2000]
    return ""


def _reply_from_json(data):
    if not isinstance(data, dict):
        return ""
    try:
        choice = (data.get("choices") or [])[0]
        if isinstance(choice.get("message"), dict):
            content = choice["message"].get("content")
            if isinstance(content, list):
                content = "".join(str(c.get("text") or "") for c in content if isinstance(c, dict))
            return str(content or "")
        return str(choice.get("text") or "")
    except Exception:
        return ""


def _reply_from_sse(chunk):
    out = []
    for line in str(chunk or "").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except Exception:
            continue
        text = _reply_from_json(obj)
        if not text:
            try:
                delta = obj["choices"][0].get("delta") or {}
                text = delta.get("content") or ""
            except Exception:
                text = ""
        if text:
            out.append(str(text))
    return "".join(out)


def create_app(upstream: str, api_key: str = None, db_path: str = None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def lookup_key(token: str):
        if not token:
            return None
        row = find_api_key(db_path, token) if db_path else None
        if row:
            return row
        # Legacy single-key mode (and direct create_app callers/tests).
        if api_key and hmac.compare_digest(token, api_key):
            return {"id": None, "key": token, "label": "", "system_prompt": "", "daily_limit": 0}
        return None

    def record(key_row, method, path, prompt, response, status, started, unanswered=None):
        if not key_row.get("id"):
            return
        try:
            log_api_request(db_path, key_row["id"], key_row.get("label") or "", method, path,
                            prompt, response, status, int((time.time() - started) * 1000),
                            unanswered=unanswered)
        except Exception:
            pass

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
    async def proxy(path: str, request: Request):
        if request.method == "OPTIONS":
            return JSONResponse({"ok": True})
        key_row = lookup_key(_bearer_token(request.headers.get("authorization", "")))
        if not key_row:
            return JSONResponse(
                status_code=401,
                content={"error": {"message": "Invalid API key. Use Authorization: Bearer <key>.",
                                   "type": "invalid_request_error"}},
            )
        is_generation = _is_generation(path) and request.method == "POST"
        if is_generation and key_row.get("daily_limit") and key_row.get("id") and db_path:
            used = count_usage_today(db_path, key_row["id"])
            if used >= int(key_row["daily_limit"]):
                return JSONResponse(status_code=429, content={"error": {
                    "message": f"Daily limit reached for this key ({key_row['daily_limit']} requests). Try again tomorrow or raise the limit.",
                    "type": "rate_limit_error"}})
        url = f"{upstream}/{path}"
        if request.url.query:
            url += f"?{request.url.query}"
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
        body = await request.body()
        started = time.time()
        prompt_text = ""
        # mlx_lm.server only knows "default_model"; accept any model name from clients.
        ctype = request.headers.get("content-type", "")
        if body and "json" in ctype:
            try:
                payload = json.loads(body)
                if isinstance(payload, dict):
                    prompt_text = _prompt_from_payload(payload)
                    if "model" in payload:
                        payload["model"] = "default_model"
                    if _is_chat_completions(path) and key_row.get("system_prompt"):
                        payload = merge_system_prompt(payload, key_row["system_prompt"])
                    body = json.dumps(payload).encode("utf-8")
            except Exception:
                pass
        client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))
        try:
            req = client.build_request(request.method, url, headers=headers, content=body)
            resp = await client.send(req, stream=True)
        except Exception as e:
            await client.aclose()
            if is_generation:
                record(key_row, request.method, path, prompt_text, f"upstream unavailable: {e}",
                       502, started, unanswered=True)
            return JSONResponse(status_code=502, content={
                "error": {"message": f"Upstream model server unavailable: {e}", "type": "server_error"}})

        # Present a friendly model id on /v1/models instead of the local filesystem path.
        if request.method == "GET" and path.rstrip("/") in ("v1/models", "models") and resp.status_code == 200:
            try:
                data = json.loads(await resp.aread())
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    for item in data["data"]:
                        if isinstance(item, dict):
                            item["id"] = "crucible"
                return JSONResponse(data)
            except Exception:
                pass
            finally:
                await resp.aclose()
                await client.aclose()

        # Non-streaming JSON: present the friendly model id in chat/completion responses too.
        ctype_out = (resp.headers.get("content-type") or "").lower()
        path_norm = path.rstrip("/")
        if (resp.status_code == 200 and "application/json" in ctype_out
                and path_norm not in ("v1/models", "models")):
            try:
                data = json.loads(await resp.aread())
                if isinstance(data, dict) and "model" in data:
                    data["model"] = "crucible"
                reply_text = _reply_from_json(data)
                await resp.aclose()
                await client.aclose()
                if is_generation:
                    record(key_row, request.method, path, prompt_text, reply_text,
                           resp.status_code, started)
                return JSONResponse(data, status_code=resp.status_code)
            except Exception:
                try:
                    await resp.aclose()
                    await client.aclose()
                except Exception:
                    pass
                if is_generation:
                    record(key_row, request.method, path, prompt_text, "upstream returned malformed JSON",
                           resp.status_code or 502, started, unanswered=True)
                return JSONResponse(status_code=502, content={
                    "error": {"message": "Upstream returned malformed JSON", "type": "server_error"}})

        async def gen():
            collected = []
            logged = False

            def finish_log():
                nonlocal logged
                if logged or not is_generation:
                    return
                logged = True
                text = "".join(collected)
                record(key_row, request.method, path, prompt_text, text, resp.status_code, started)

            try:
                async for chunk in resp.aiter_raw():
                    if is_generation and len("".join(collected)) < 4000:
                        try:
                            collected.append(_reply_from_sse(chunk.decode("utf-8", "ignore")))
                        except Exception:
                            pass
                    yield chunk
            finally:
                finish_log()
                await resp.aclose()
                await client.aclose()

        if is_generation and resp.status_code >= 400:
            # Log failed streaming responses once with the status code.
            try:
                raw = await resp.aread()
            except Exception:
                raw = b""
            await resp.aclose()
            await client.aclose()
            record(key_row, request.method, path, prompt_text,
                   raw.decode("utf-8", "replace")[:1000], resp.status_code, started, unanswered=True)
            return JSONResponse(status_code=resp.status_code, content={
                "error": {"message": "Upstream model server returned an error.",
                          "type": "server_error"}})

        out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in HOP_BY_HOP}
        return StreamingResponse(gen(), status_code=resp.status_code,
                                 media_type=resp.headers.get("content-type"), headers=out_headers)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--db-path", default=None)
    args = ap.parse_args()
    uvicorn.run(create_app(args.upstream, args.api_key, args.db_path), host="127.0.0.1", port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
