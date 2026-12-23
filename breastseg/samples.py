"""The example pictures shown in the app.

    python -m breastseg.samples --busbra DIR     choose the ultrasound examples again
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from breastseg import thz, ultrasound
from breastseg.metrics import scores
from breastseg.predict import outline, shapes

ULTRASOUND = Path(__file__).resolve().parents[1] / "data" / "ultrasound"
FOLD = 1  # The app's ultrasound network never saw the patients in this part of the published split.
EACH = 8
UPRIGHT = 480  # Side of the upright terahertz pictures.


def choose(folder: str) -> None:
    """Eight benign and eight malignant pictures, drawn at random from the test patients."""
    root = ultrasound.find_root(folder)
    info = {r["ID"]: r for r in csv.DictReader(open(root / "bus_data.csv", encoding="utf-8"))}
    fold = {r["ID"]: int(r["kFold"]) for r in csv.DictReader(open(root / "5-fold-cv.csv", encoding="utf-8"))}
    rng = np.random.default_rng(2024)
    if ULTRASOUND.exists():
        shutil.rmtree(ULTRASOUND)
    for part in ("pictures", "reference", "predicted"):
        (ULTRASOUND / part).mkdir(parents=True)
    index, people = [], set()
    for kind in ("benign", "malignant"):
        ids = sorted(i for i in info if fold[i] == FOLD and info[i]["Pathology"] == kind)
        n = 0
        for i in rng.permutation(ids):
            if info[i]["Case"] in people or n == EACH:
                continue
            people.add(info[i]["Case"])
            n += 1
            im = cv2.imread(str(root / "Images" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
            ref = cv2.imread(str(root / "Masks" / f"{i.replace('bus_', 'mask_')}.png"), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(str(ULTRASOUND / "pictures" / f"{i}.png"), im)
            cv2.imwrite(str(ULTRASOUND / "reference" / f"{i}.png"), (ref > 0).astype(np.uint8) * 255)
            cv2.imwrite(str(ULTRASOUND / "predicted" / f"{i}.png"), outline("ultrasound", cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)).astype(np.uint8) * 255)
            index.append({"name": str(i), "pathology": kind, "histology": info[i]["Histology"], "birads": info[i]["BIRADS"]})
    (ULTRASOUND / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(len(index), "ultrasound examples")


def _mask(folder: Path, part: str, name: str) -> np.ndarray:
    return cv2.imread(str(folder / part / f"{name}.png"), cv2.IMREAD_GRAYSCALE)


def _scores(pred: np.ndarray, ref: np.ndarray) -> dict:
    return {k: round(v, 4) for k, v in scores(pred, ref).items()}


def all_samples() -> dict:
    out = {"ultrasound": [], "terahertz": []}
    for i, o in enumerate(json.loads((ULTRASOUND / "index.json").read_text(encoding="utf-8")), 1):
        ref, pred = (_mask(ULTRASOUND, part, o["name"]) > 0 for part in ("reference", "predicted"))
        out["ultrasound"].append({
            "name": o["name"], "file": f"{o['name']}.png", "title": f"Image {i}", "detail": f"{o['pathology'].capitalize()}, {o['histology'].lower()}",
            "width": ref.shape[1], "height": ref.shape[0], "model": shapes(pred), "reference": shapes(ref),
            "area": {"model": round(float(pred.mean()), 4), "reference": round(float(ref.mean()), 4)}, "scores": _scores(pred, ref),
        })
    # The network and the scores use the notebook's pictures, which are turned and mirrored.
    # The app shows them upright, and the outlines are turned with them.
    upright = json.loads((thz.DATA / "upright.json").read_text(encoding="utf-8"))
    count: dict[str, int] = {}
    for o in sorted(thz.load_index(), key=lambda o: (o["sample"] == "normal", o["sample"], o["name"])):
        count[o["sample"]] = count.get(o["sample"], 0) + 1
        ref, pred = (_mask(thz.DATA, part, o["name"]) for part in ("reference", "predicted"))
        turn = np.array(upright[o["name"]]["matrix"])
        scan = upright[o["name"]]["scan_pixels"]
        view = [cv2.warpAffine(m, turn, (UPRIGHT, UPRIGHT), flags=cv2.INTER_CUBIC) > 127 for m in (pred, ref)]
        out["terahertz"].append({
            "name": o["name"], "file": f"{o['name']}.jpg", "title": f"{'Normal tissue' if o['sample'] == 'normal' else 'Sample ' + o['sample']}, scan {count[o['sample']]}", "detail": "",
            "width": UPRIGHT, "height": UPRIGHT, "model": shapes(view[0]), "reference": shapes(view[1]),
            "area": {"model": round(float((pred > 0).sum() / scan), 4), "reference": round(float((ref > 0).sum() / scan), 4)}, "scores": _scores(pred > 0, ref > 0),
        })
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--busbra", required=True)
    choose(a.parse_args().busbra)
