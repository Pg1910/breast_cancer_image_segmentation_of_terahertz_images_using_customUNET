"""Train the U-Net, and score it only on tissue samples or patients it never saw.

    python -m breastseg.train terahertz              cross-validation, then the final weights
    python -m breastseg.train ultrasound --busbra DIR
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from breastseg import thz, ultrasound
from breastseg.metrics import scores, summarise
from breastseg.model import UNet, combined_loss

ROOT = Path(__file__).resolve().parents[1]
RESULTS, WEIGHTS = ROOT / "results", ROOT / "weights"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """uint8 N x H x W (x 3) to the notebook's [-1, 1] range."""
    x = torch.from_numpy(images)
    x = x[:, None].expand(-1, 3, -1, -1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
    # contiguous() matters: without it the pixels stay in H x W x 3 order, and training was 6 times slower.
    return x.contiguous().float().div(127.5).sub(1)


@torch.no_grad()
def predict(model: UNet, images: np.ndarray, batch: int = 16) -> np.ndarray:
    """Probabilities, averaged over the picture and its mirror image."""
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = to_tensor(images[i:i + batch]).to(DEVICE)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            p = torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(3))).flip(3)
        out.append((p / 2)[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def fit(model: UNet, batches, steps: int, lr: float, log: str, validate=None, every: int = 0) -> UNet:
    """Train for a fixed number of steps. With validate, keep the best weights seen."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    best, kept, t, running = -1.0, None, time.time(), []
    for step, (x, y) in enumerate(batches, 1):
        model.train()
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            logits = model(x)
        loss = combined_loss(logits, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        running.append(loss.item())
        if every and (step % every == 0 or step == steps):
            d = validate(model) if validate else float("nan")
            print(f"{log} step {step}/{steps} loss {np.mean(running[-every:]):.3f} val dice {d:.3f} {time.time() - t:.0f}s", flush=True)
            if validate and d > best:
                best, kept = d, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if step >= steps:
            break
    if kept:
        model.load_state_dict(kept)
    return model


def save(model: UNet, name: str, base: int) -> None:
    WEIGHTS.mkdir(exist_ok=True)
    half = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"base": base, "state": {k: v.cpu() for k, v in half.items()}}, WEIGHTS / f"{name}.pt")


def write_result(name: str, data: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- terahertz

def thz_batches(values: list[np.ndarray], seed: int, steps: int, batch: int, workers: int = 6):
    """Pictures are drawn as they are needed. Half come from real scans, half are simulated."""
    def make(s: int):
        rng = np.random.default_rng([seed, s])
        ims, ms = [], []
        for j in range(batch):
            v = values[int(rng.integers(len(values)))] if values and j % 2 == 0 else thz.simulated_values(rng)
            a, m = thz.training_picture(v, rng)
            ims.append(a)
            ms.append(m)
        return to_tensor(np.stack(ims)), torch.from_numpy(np.stack(ms))[:, None].float()

    with ThreadPoolExecutor(workers) as pool:
        queue = [pool.submit(make, s) for s in range(min(2 * workers, steps))]
        for s in range(steps):
            yield queue.pop(0).result()
            if s + 2 * workers < steps:
                queue.append(pool.submit(make, s + 2 * workers))


def balanced(index: list[dict], leave_out: str | None) -> list[np.ndarray]:
    """Every tissue sample gets the same weight, however many scans it has."""
    groups: dict[str, list] = {}
    for o in index:
        if o["sample"] != leave_out:
            groups.setdefault(o["sample"], []).append(thz.load_values(o["name"]))
    top = max(len(g) for g in groups.values())
    return [g[i % len(g)] for g in groups.values() for i in range(top)]


def run_terahertz(steps: int, base: int, batch: int, final: bool) -> None:
    index = thz.load_index()
    rows = []
    held_out = thz.DATA / "predicted"  # What the app shows: outlines by a network that never saw that tissue sample.
    held_out.mkdir(exist_ok=True)
    for k, sample in enumerate(sorted({o["sample"] for o in index})):
        torch.manual_seed(k)
        model = fit(UNet(base=base).to(DEVICE), thz_batches(balanced(index, sample), 100 + k, steps, batch), steps, 2e-3, f"[{sample}]", every=steps // 2)
        held = [o for o in index if o["sample"] == sample]
        pics = np.stack([thz.load_picture(o["name"])[0] for o in held])
        for o, pic, p in zip(held, pics, predict(model, pics)):
            ref = thz.load_picture(o["name"])[1]
            cv2.imwrite(str(held_out / f"{o['name']}.png"), (p > 0.5).astype(np.uint8) * 255)
            rows.append({"name": o["name"], "sample": sample, "unet": scores(p > 0.5, ref), "rule": scores(thz.colour_rule(pic), ref)})
        print(sample, "unet", round(np.mean([r["unet"]["dice"] for r in rows if r["sample"] == sample]), 3), "rule", round(np.mean([r["rule"]["dice"] for r in rows if r["sample"] == sample]), 3), flush=True)
    groups = [r["sample"] for r in rows]
    write_result("terahertz", {
        "method": "Leave one tissue sample out: nine rounds, each tested on a sample the network never saw.",
        "unet": summarise([r["unet"] for r in rows], groups=groups),
        "rule": summarise([r["rule"] for r in rows], groups=groups),
        "per_scan": rows,
        "settings": {"steps": steps, "batch": batch, "base": base},
    })
    if final:
        torch.manual_seed(7)
        save(fit(UNet(base=base).to(DEVICE), thz_batches(balanced(index, None), 7, steps, batch), steps, 2e-3, "[final]", every=steps // 2), "terahertz", base)


# --------------------------------------------------------------- ultrasound

def us_batches(image: np.ndarray, mask: np.ndarray, seed: int, steps: int, batch: int):
    """The picture and its mask share one random flip, turn, zoom and shift."""
    rng = np.random.default_rng(seed)
    order: list[int] = []
    for _ in range(steps):
        while len(order) < batch:
            order += rng.permutation(len(image)).tolist()
        pick, order = order[:batch], order[batch:]
        x = torch.from_numpy(image[pick])[:, None].to(DEVICE).float() / 255
        y = torch.from_numpy(mask[pick])[:, None].to(DEVICE).float()
        n = len(pick)
        ang, zoom = np.radians(rng.uniform(-20, 20, n)), rng.uniform(0.8, 1.2, n)
        flip = rng.choice([-1, 1], n)
        theta = np.zeros((n, 2, 3), np.float32)
        theta[:, 0, 0], theta[:, 0, 1] = np.cos(ang) * zoom * flip, -np.sin(ang) * zoom
        theta[:, 1, 0], theta[:, 1, 1] = np.sin(ang) * zoom * flip, np.cos(ang) * zoom
        theta[:, :, 2] = rng.uniform(-0.12, 0.12, (n, 2))
        grid = F.affine_grid(torch.from_numpy(theta).to(DEVICE), x.shape, align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
        y = (F.grid_sample(y, grid, align_corners=False) > 0.5).float()
        g = lambda a, b: torch.from_numpy(rng.uniform(a, b, (n, 1, 1, 1)).astype(np.float32)).to(DEVICE)
        x = x.clamp(1e-4, 1) ** g(0.7, 1.4)
        x = (x * g(0.75, 1.25) + g(-0.08, 0.08) + torch.randn_like(x) * g(0, 0.05)).clamp(0, 1)
        yield x.expand(-1, 3, -1, -1) * 2 - 1, y


def threshold_rule(image: np.ndarray) -> np.ndarray:
    """A classical method for comparison: the largest dark area near the upper middle.

    Its five settings were the best of 48 combinations on 80 training images.
    """
    inside = cv2.morphologyEx((image > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    inside = cv2.erode(inside, np.ones((9, 9), np.uint8)) > 0
    if inside.sum() < 50:
        return np.zeros(image.shape, bool)
    g = cv2.GaussianBlur(image, (0, 0), 3)
    t, _ = cv2.threshold(g[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = cv2.morphologyEx(((g < 0.9 * t) & inside).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
    if n < 2:
        return np.zeros(image.shape, bool)
    size, side = st[1:, 4], image.shape[0]
    away = np.hypot(cen[1:, 0] - side / 2, cen[1:, 1] - side / 2 + 20) / side
    weight = np.sqrt(size) * np.exp(-(away / 0.18) ** 2)
    weight[size > 0.35 * image.size] *= 0.05  # Usually the shadow behind the tissue.
    return lab == 1 + int(np.argmax(weight))


def run_ultrasound(folder: str | None, folds: list[int], epochs: int, base: int, batch: int) -> None:
    d = ultrasound.load(folder)
    part = RESULTS / "_ultrasound_folds"
    part.mkdir(parents=True, exist_ok=True)
    for f in folds:
        # The validation patients pick the best checkpoint. The test patients are only used for the final score.
        train, val, test = ultrasound.split(d, f)
        torch.manual_seed(f)
        steps = epochs * int(train.sum()) // batch
        check = lambda m: float(np.mean([scores(p > 0.5, r)["dice"] for p, r in zip(predict(m, d["image"][val]), d["mask"][val])]))
        model = fit(UNet(base=base).to(DEVICE), us_batches(d["image"][train], d["mask"][train], f, steps, batch), steps, 2e-3, f"[fold {f}]", check, every=max(1, steps // 10))
        ids = np.flatnonzero(test)
        rows = [{"id": d["id"][i], "patient": str(d["patient"][i]), "pathology": str(d["pathology"][i]), "unet": scores(p > 0.5, d["mask"][i]), "rule": scores(threshold_rule(d["image"][i]), d["mask"][i])}
                for i, p in zip(ids, predict(model, d["image"][ids]))]
        (part / f"fold{f}.json").write_text(json.dumps(rows), encoding="utf-8")
        save(model, f"_ultrasound_fold{f}", base)
        print(f"fold {f}: unet {np.mean([r['unet']['dice'] for r in rows]):.4f} rule {np.mean([r['rule']['dice'] for r in rows]):.4f} on {len(rows)} images", flush=True)


def combine_ultrasound(folder: str | None, epochs: int, base: int, batch: int) -> None:
    """Join the five rounds. The app uses the network of round 1, so its examples come from that test part."""
    part = RESULTS / "_ultrasound_folds"
    if folder:  # Score the comparison method again, in case it was changed since the rounds were run.
        d = ultrasound.load(folder)
        at = {name: i for i, name in enumerate(d["id"])}
        for f in part.glob("fold*.json"):
            rows = json.loads(f.read_text(encoding="utf-8"))
            for r in rows:
                r["rule"] = scores(threshold_rule(d["image"][at[r["id"]]]), d["mask"][at[r["id"]]])
            f.write_text(json.dumps(rows), encoding="utf-8")
    (WEIGHTS / "ultrasound.pt").write_bytes((WEIGHTS / "_ultrasound_fold1.pt").read_bytes())
    per = {int(p.stem[4:]): json.loads(p.read_text(encoding="utf-8")) for p in sorted(part.glob("fold*.json"))}
    rows = [r for f in per.values() for r in f]
    pick = lambda who, rs: summarise([r[who] for r in rs], groups=[r["patient"] for r in rs])
    write_result("ultrasound", {
        "method": f"Five-fold cross-validation with the split published by the dataset's authors. {len(rows)} images, each scored once by a network that never saw that patient.",
        "unet": pick("unet", rows),
        "rule": pick("rule", rows),
        "by_pathology": {k: pick("unet", [r for r in rows if r["pathology"] == k]) for k in sorted({r["pathology"] for r in rows})},
        "by_fold": {str(k): round(float(np.mean([r["unet"]["dice"] for r in v])), 4) for k, v in per.items()},
        "per_image_dice": [round(r["unet"]["dice"], 3) for r in rows],
        "settings": {"epochs": epochs, "batch": batch, "base": base},
    })
    print("combined", len(rows), "images")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("task", choices=["terahertz", "ultrasound", "combine"])
    a.add_argument("--busbra")
    a.add_argument("--folds", default="1,2,3,4,5")
    a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--steps", type=int, default=900)
    a.add_argument("--base", type=int, default=32)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--no-final", action="store_true")
    o = a.parse_args()
    print("device", DEVICE)
    torch.backends.cudnn.benchmark = True
    if o.task == "terahertz":
        run_terahertz(o.steps, o.base, o.batch, not o.no_final)
    elif o.task == "ultrasound":
        run_ultrasound(o.busbra, [int(x) for x in o.folds.split(",")], o.epochs, o.base, o.batch)
        combine_ultrasound(o.busbra, o.epochs, o.base, o.batch)
    else:
        combine_ultrasound(o.busbra, o.epochs, o.base, o.batch)


if __name__ == "__main__":
    main()
