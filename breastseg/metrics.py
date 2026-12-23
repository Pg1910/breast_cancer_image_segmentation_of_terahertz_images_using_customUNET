"""Overlap scores for one predicted mask against one reference mask."""
from __future__ import annotations

import numpy as np


def scores(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    p, r = pred.astype(bool), ref.astype(bool)
    tp, fp, fn = int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum())
    # A region that is missed completely scores 0. No smoothing term is added, so
    # an empty prediction can never be rewarded.
    dice = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return {
        "dice": dice,
        "iou": iou,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
    }


def summarise(rows: list[dict[str, float]], seed: int = 0, groups: list | None = None) -> dict:
    """Mean of each score with a 95% bootstrap interval.

    When groups are given (patients, or tissue samples) whole groups are resampled,
    because pictures from the same source are not independent of each other.
    """
    rng = np.random.default_rng(seed)
    keys = list(rows[0])
    x = np.array([[r[k] for k in keys] for r in rows])
    ids = np.arange(len(x)) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1].ravel()
    members = [np.flatnonzero(ids == g) for g in range(ids.max() + 1)]
    boots = []
    for _ in range(2000):
        pick = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        boots.append(x[pick].mean(0))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    out = {k: {"mean": round(float(x[:, i].mean()), 4), "low": round(float(lo[i]), 4), "high": round(float(hi[i]), 4)} for i, k in enumerate(keys)}
    out["median_dice"] = round(float(np.median(x[:, keys.index("dice")])), 4)
    out["images"] = len(x)
    out["groups"] = len(members)
    return out
