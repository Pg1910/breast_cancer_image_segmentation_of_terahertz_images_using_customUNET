"""The web server: a small JSON API, and the page in web/."""
from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from breastseg.predict import KINDS, BadPicture, outline, read_picture, shapes
from breastseg.samples import ULTRASOUND, all_samples
from breastseg.thz import DATA as TERAHERTZ

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10 * 1024 * 1024
app = FastAPI(title="Breast image segmentation", docs_url="/api/docs", openapi_url="/api/openapi.json")
_one_at_a_time = threading.Lock()
samples = lru_cache(maxsize=1)(all_samples)


def benchmark() -> dict:
    out = {}
    for kind in KINDS:
        f = ROOT / "results" / f"{kind}.json"
        out[kind] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    return out


@app.get("/api/samples")
def get_samples() -> dict:
    return samples()


@app.get("/api/benchmark")
def get_benchmark() -> dict:
    return benchmark()


@app.post("/api/outline/{kind}")
def post_outline(kind: str, picture: UploadFile = File()) -> dict:
    if kind not in KINDS:
        raise HTTPException(404, "Choose ultrasound or terahertz.")
    data = picture.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is too large. The limit is 10 MB.")
    try:
        rgb = read_picture(data)
    except BadPicture as e:
        raise HTTPException(400, str(e)) from e
    with _one_at_a_time:
        mask = outline(kind, rgb)
    # The picture is used for this answer only. It is not stored.
    return {"width": rgb.shape[1], "height": rgb.shape[0], "model": shapes(mask), "area": {"model": round(float(mask.mean()), 4)}}


@app.exception_handler(Exception)
def unexpected(_, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": f"Something went wrong: {type(exc).__name__}"}, status_code=500)


@app.middleware("http")
async def always_check_for_updates(request, call_next):
    """After an update of the app, browsers must not keep showing the old page."""
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


app.mount("/pictures/ultrasound", StaticFiles(directory=ULTRASOUND / "pictures"), name="ultrasound")
app.mount("/pictures/terahertz", StaticFiles(directory=TERAHERTZ / "upright"), name="terahertz")
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
