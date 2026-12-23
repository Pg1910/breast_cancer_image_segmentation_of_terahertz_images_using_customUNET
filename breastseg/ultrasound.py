"""The BUS-BRA breast ultrasound dataset (Gomez-Flores et al., 2024, CC BY 4.0).

1,875 images from 1,064 patients. Every lesion was outlined by a radiologist and
confirmed by biopsy. Download BUSBRA.zip from https://zenodo.org/records/8231412
and unpack it; the folder is found through --busbra or the BUSBRA_DIR variable.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import cv2
import numpy as np

SIZE = 256


def find_root(folder: str | Path | None = None) -> Path:
    base = Path(folder or os.getenv("BUSBRA_DIR", "data/busbra"))
    hit = next(iter(sorted(base.rglob("bus_data.csv"))), None) if base.exists() else None
    if hit is None:
        raise FileNotFoundError(f"BUS-BRA was not found in {base}. Download it from https://zenodo.org/records/8231412")
    return hit.parent


def fit(im: np.ndarray, size: int = SIZE, interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    """Scale to fit a square and pad with black, so shapes are never stretched."""
    h, w = im.shape[:2]
    q = size / max(h, w)
    nw, nh = max(1, round(w * q)), max(1, round(h * q))
    small = cv2.resize(im, (nw, nh), interpolation=interpolation)
    out = np.zeros((size, size) + im.shape[2:], im.dtype)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y:y + nh, x:x + nw] = small
    return out


def load(folder: str | Path | None = None) -> dict:
    root = find_root(folder)
    rows = list(csv.DictReader(open(root / "bus_data.csv", encoding="utf-8")))
    table = {r["ID"]: r for r in csv.DictReader(open(root / "5-fold-cv.csv", encoding="utf-8"))}
    images, masks = [], []
    for r in rows:
        images.append(fit(cv2.imread(str(root / "Images" / f"{r['ID']}.png"), cv2.IMREAD_GRAYSCALE)))
        mask = cv2.imread(str(root / "Masks" / f"{r['ID'].replace('bus_', 'mask_')}.png"), cv2.IMREAD_GRAYSCALE)
        masks.append((fit(mask, interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8))
    return {
        "id": [r["ID"] for r in rows],
        "patient": np.array([r["Case"] for r in rows]),
        "pathology": np.array([r["Pathology"] for r in rows]),
        "fold": np.array([int(table[r["ID"]]["kFold"]) for r in rows]),
        "image": np.stack(images),
        "mask": np.stack(masks),
    }


def split(data: dict, fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train, validation and test images for one of the five rounds.

    The test part is the one published with the dataset. The published validation part
    is not used: about 210 of its patients also have an image in the training part. One
    eighth of the remaining patients is set aside here instead, whole patients at a time.
    """
    test = data["fold"] == fold
    others = np.unique(data["patient"][~test])
    held = np.random.default_rng(fold).permutation(others)[: len(others) // 8]
    val = ~test & np.isin(data["patient"], held)
    parts = (~test & ~val, val, test)
    people = [set(data["patient"][x]) for x in parts]
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2]), "a patient is in two parts"
    return parts
