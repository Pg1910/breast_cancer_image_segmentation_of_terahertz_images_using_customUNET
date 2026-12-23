"""python -m breastseg  starts the app and opens it in the browser."""
import argparse
import socket
import sys
import threading
import time
import webbrowser

import uvicorn


def answers(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def open_when_ready(host: str, port: int) -> None:
    for _ in range(240):
        if answers(host, port):
            webbrowser.open(f"http://{host}:{port}")
            return
        time.sleep(0.5)


def main() -> None:
    a = argparse.ArgumentParser(prog="python -m breastseg")
    a.add_argument("--port", type=int, default=8001)
    a.add_argument("--host", default="127.0.0.1", help="keep the default so that only this computer can open it")
    a.add_argument("--no-browser", action="store_true", help="do not open the browser")
    o = a.parse_args()
    here = "127.0.0.1" if o.host == "0.0.0.0" else o.host
    if answers(here, o.port):
        sys.exit(f"Port {o.port} is already in use. Breast Image Segmentation may already be running at http://{here}:{o.port}\n"
                 f"To use another port: python -m breastseg --port {o.port + 10}")
    print(f"Breast Image Segmentation: http://{here}:{o.port}   (Ctrl+C stops it)", flush=True)
    if not o.no_browser:
        threading.Thread(target=open_when_ready, args=(here, o.port), daemon=True).start()
    uvicorn.run("breastseg.server:app", host=o.host, port=o.port, log_level="warning")


if __name__ == "__main__":
    main()
