"""Outline the region in one picture."""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from breastseg.model import UNet
from breastseg.train import predict

SIZE = 256
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
KINDS = ("ultrasound", "terahertz")
MAX_SIDE = 6000


class BadPicture(ValueError):
    """The upload is not a picture this app can read. The message is shown to the user."""


@lru_cache(maxsize=len(KINDS))
def load_model(kind: str) -> UNet:
    saved = torch.load(WEIGHTS / f"{kind}.pt", map_location="cpu", weights_only=True)
    model = UNet(base=saved["base"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved["state"].items()})
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def read_picture(data: bytes) -> np.ndarray:
    """Bytes of a PNG, JPEG, BMP, TIFF or WebP file to an RGB array."""
    try:
        im = Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "BMP", "TIFF", "WEBP"])
        if max(im.size) > MAX_SIDE:
            raise BadPicture(f"The picture is too large. The longest side can be {MAX_SIDE} pixels.")
        if min(im.size) < 32:
            raise BadPicture("The picture is too small. Each side needs at least 32 pixels.")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        return np.asarray(im.convert("RGB"))
    except BadPicture:
        raise
    except Exception as e:
        raise BadPicture("This file is not a picture that can be read. Use PNG, JPEG, BMP, TIFF or WebP.") from e


def outline(kind: str, rgb: np.ndarray) -> np.ndarray:
    """The region as a mask of the same size as the picture."""
    h, w = rgb.shape[:2]
    q = SIZE / max(h, w)
    nw, nh = max(1, round(w * q)), max(1, round(h * q))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if q < 1 else cv2.INTER_LINEAR)
    y, x = (SIZE - nh) // 2, (SIZE - nw) // 2
    if kind == "ultrasound":
        square = np.zeros((SIZE, SIZE), np.uint8)
        square[y:y + nh, x:x + nw] = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    else:
        square = np.full((SIZE, SIZE, 3), 255, np.uint8)
        square[y:y + nh, x:x + nw] = small
    p = predict(load_model(kind), square[None])[0][y:y + nh, x:x + nw]
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5


def shapes(mask: np.ndarray) -> list[list[list[int]]]:
    """The outline as lists of points, with holes as their own lists. Specks under 0.02% of the picture are left out."""
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_L1)
    least = 0.0002 * mask.size
    return [c[:, 0].tolist() for c in found if len(c) > 2 and cv2.contourArea(c) >= least]
