"""Write a copy of the app that needs no server:  python -m breastseg.export

The copy in docs/ shows the example pictures and the benchmark. It cannot outline a
new picture, because the network is not there.
"""
from __future__ import annotations

import json
import shutil

from breastseg.samples import ULTRASOUND, all_samples
from breastseg.server import ROOT, benchmark
from breastseg.thz import DATA as TERAHERTZ


def main() -> None:
    out = ROOT / "docs"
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
    print("docs/ written")


if __name__ == "__main__":
    main()
