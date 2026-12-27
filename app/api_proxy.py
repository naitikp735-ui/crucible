"""Tiny bearer-auth reverse proxy so the served model API requires Crucible's generated key."""
import argparse
import json

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
              "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length"}


def create_app(upstream: str, api_key: str) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
    async def proxy(path: str, request: Request):
        if request.method == "OPTIONS":
            return JSONResponse({"ok": True})
        auth = request.headers.get("authorization", "")
        if auth != f"Bearer {api_key}":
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
                if isinstance(payload, dict) and "model" in payload:
                    payload["model"] = "default_model"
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
    ap.add_argument("--api-key", required=True)
    args = ap.parse_args()
    uvicorn.run(create_app(args.upstream, args.api_key), host="127.0.0.1", port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
