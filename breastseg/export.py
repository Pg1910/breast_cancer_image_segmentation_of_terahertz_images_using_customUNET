"""Build the online copy of the app, which needs no server:  python -m breastseg.export

It is written to site/. There, the visitor's browser runs the network itself, with ONNX Runtime Web.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request

from breastseg import browser
from breastseg.samples import ULTRASOUND, all_samples
from breastseg.server import ROOT, benchmark
from breastseg.thz import DATA as TERAHERTZ

RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/"  # MIT licence
FILES = {
    "ort.wasm.min.js": "b8a78c408c40da65fdc8ba0846f7b2948e92a4c6d6b23cc8e4165e428ad95443",
    "ort-wasm-simd-threaded.mjs": "30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3",
    "ort-wasm-simd-threaded.wasm": "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d",
}


def main() -> None:
    out = ROOT / "site"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "web", out)
    (out / ".nojekyll").touch()
    shutil.copytree(ULTRASOUND / "pictures", out / "pictures" / "ultrasound")
    shutil.copytree(TERAHERTZ / "upright", out / "pictures" / "terahertz")
    (out / "data").mkdir()
    for name, value in (("samples", all_samples()), ("benchmark", benchmark())):
        (out / "data" / f"{name}.json").write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
    (out / "config.js").write_text("window.SAVED_COPY = true;\n", encoding="utf-8")
    browser.write(out / "network")
    (out / "ort").mkdir()
    for name, expected in FILES.items():
        data = urllib.request.urlopen(RUNTIME + name, timeout=120).read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"{name} is not the expected file. Nothing was published.")
        (out / "ort" / name).write_bytes(data)
    print(f"site/ written, {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
