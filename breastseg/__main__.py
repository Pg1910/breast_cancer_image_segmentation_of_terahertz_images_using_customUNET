"""python -m breastseg  starts the app at http://127.0.0.1:8001"""
import argparse

import uvicorn

if __name__ == "__main__":
    a = argparse.ArgumentParser(prog="python -m breastseg")
    a.add_argument("--port", type=int, default=8001)
    a.add_argument("--host", default="127.0.0.1", help="keep the default so that only this computer can open it")
    o = a.parse_args()
    uvicorn.run("breastseg.server:app", host=o.host, port=o.port, log_level="warning")
