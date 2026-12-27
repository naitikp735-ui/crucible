"""Tiny bearer-auth reverse proxy so the served model API requires Crucible's generated keys."""
import argparse
import hmac
import json

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .db import find_api_key

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
              "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length"}


def _bearer_token(header: str) -> str:
    parts = str(header or "").split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return ""


def _is_chat_completions(path: str) -> bool:
    return path.strip("/") in ("v1/chat/completions", "chat/completions")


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
            return {"id": None, "key": token, "label": "", "system_prompt": ""}
        return None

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
        url = f"{upstream}/{path}"
        if request.url.query:
            url += f"?{request.url.query}"
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
        body = await request.body()
        # mlx_lm.server only knows "default_model"; accept any model name from clients.
        ctype = request.headers.get("content-type", "")
        if body and "json" in ctype:
            try:
                payload = json.loads(body)
                if isinstance(payload, dict):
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
                await resp.aclose()
                await client.aclose()
                return JSONResponse(data, status_code=resp.status_code)
            except Exception:
                try:
                    await resp.aclose()
                    await client.aclose()
                except Exception:
                    pass
                return JSONResponse(status_code=502, content={
                    "error": {"message": "Upstream returned malformed JSON", "type": "server_error"}})

        async def gen():
            try:
                async for chunk in resp.aiter_raw():
                    yield chunk
            finally:
                await resp.aclose()
                await client.aclose()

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
