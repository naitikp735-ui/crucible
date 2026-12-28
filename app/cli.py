"""`crucible` command: start the local app and open it in the browser."""
import argparse
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser


def _port_open(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def _healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
            return '"ok"' in r.read().decode("utf-8", "replace")
    except Exception:
        return False


def _pick_port(host, wanted):
    if not _port_open(host, wanted):
        return wanted
    if _healthy(wanted):
        return wanted
    for p in range(wanted + 1, wanted + 20):
        if not _port_open(host, p):
            return p
    raise SystemExit(f"Ports {wanted}-{wanted + 19} are all busy. Set CRUCIBLE_PORT to a free port.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="crucible", description="Crucible — local model trainer for Apple Silicon")
    ap.add_argument("--port", type=int, default=int(os.environ.get("CRUCIBLE_PORT", "7860")))
    ap.add_argument("--no-open", action="store_true", help="Start the server without opening the browser")
    args = ap.parse_args(argv)
    host = "127.0.0.1"

    if _port_open(host, args.port) and _healthy(args.port):
        url = f"http://{host}:{args.port}"
        print(f"Crucible is already running at {url}")
        if not args.no_open and not os.environ.get("CRUCIBLE_NO_OPEN"):
            webbrowser.open(url)
        return 0

    port = _pick_port(host, args.port)
    url = f"http://{host}:{port}"
    if not args.no_open and not os.environ.get("CRUCIBLE_NO_OPEN"):
        def open_when_ready():
            for _ in range(150):
                if _healthy(port):
                    webbrowser.open(url)
                    return
                time.sleep(0.2)
        threading.Thread(target=open_when_ready, daemon=True).start()

    print(f"Crucible starting at {url}  (Ctrl+C to stop)", flush=True)
    try:
        import uvicorn
        uvicorn.run("app.main:app", host=host, port=port, log_level="warning")
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
