"""The app: examples, uploads and error messages."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from breastseg.samples import ULTRASOUND
from breastseg.server import app

client = TestClient(app)


def png(size=(300, 200), mode="RGB", colour=128):
    b = io.BytesIO()
    Image.new(mode, size, colour).save(b, "PNG")
    return b.getvalue()


def send(data, kind="ultrasound", name="a.png"):
    return client.post(f"/api/outline/{kind}", files={"picture": (name, data)})


def test_pages_and_pictures_load():
    assert "Breast Image Segmentation" in client.get("/").text
    d = client.get("/api/samples").json()
    assert len(d["ultrasound"]) == 16 and len(d["terahertz"]) == 42
    for kind, rows in d.items():
        for s in rows:
            assert client.get(f"/pictures/{kind}/{s['file']}").status_code == 200
            assert s["reference"] and 0 <= s["scores"]["dice"] <= 1


def test_benchmark_is_complete():
    b = client.get("/api/benchmark").json()
    assert b["ultrasound"]["unet"]["images"] == 1875 and b["terahertz"]["unet"]["images"] == 42
    for part in b.values():
        assert part["unet"]["dice"]["mean"] > part["rule"]["dice"]["mean"]


def test_live_outline_matches_the_stored_one():
    """The network in the app must give the outline shown for the example."""
    s = client.get("/api/samples").json()["ultrasound"][0]
    d = send((ULTRASOUND / "pictures" / f"{s['name']}.png").read_bytes()).json()
    assert (d["width"], d["height"]) == (s["width"], s["height"])
    assert abs(d["area"]["model"] - s["area"]["model"]) < 0.005


@pytest.mark.parametrize("size, mode", [((300, 200), "RGB"), ((120, 900), "L"), ((64, 64), "RGBA"), ((2000, 1500), "RGB")])
@pytest.mark.parametrize("kind", ["ultrasound", "terahertz"])
def test_any_ordinary_picture_works(kind, size, mode):
    colour = (90, 90, 90, 0) if mode == "RGBA" else 90 if mode == "L" else (90, 90, 90)
    r = send(png(size, mode, colour), kind)
    assert r.status_code == 200 and (r.json()["width"], r.json()["height"]) == size


@pytest.mark.parametrize("data, code, words", [
    (b"not a picture", 400, "not a picture"),
    (b"", 400, "not a picture"),
    (png((20, 20)), 400, "too small"),
    (png((7000, 40)), 400, "too large"),
    (b"0" * (10 * 1024 * 1024 + 5), 413, "10 MB"),
    (b"<svg xmlns='http://www.w3.org/2000/svg'/>", 400, "not a picture"),
])
def test_bad_files_get_a_clear_answer(data, code, words):
    r = send(data)
    assert r.status_code == code and words in r.json()["detail"]


def test_unknown_kind():
    assert send(png(), "xray").status_code == 404
