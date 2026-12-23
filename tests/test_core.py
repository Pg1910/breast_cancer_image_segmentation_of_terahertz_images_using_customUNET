"""Scores, training pictures and the patient split."""
import numpy as np
import pytest
import torch

from breastseg import browser, thz, ultrasound
from breastseg.metrics import scores, summarise
from breastseg.model import UNet, combined_loss
from breastseg.predict import shapes
from breastseg.train import to_tensor


def square(a, b, n=64):
    m = np.zeros((n, n), bool)
    m[a:b, a:b] = True
    return m


def test_scores_by_hand():
    s = scores(square(0, 10), square(0, 20))
    assert s["dice"] == 2 * 100 / (100 + 400) and s["iou"] == 0.25 and s["precision"] == 1 and s["recall"] == 0.25


def test_missing_a_region_scores_zero():
    s = scores(square(0, 0), square(5, 20))
    assert s["dice"] == 0 and s["iou"] == 0 and s["recall"] == 0


def test_interval_contains_the_mean():
    rows = [scores(square(0, 10 + i), square(0, 20)) for i in range(12)]
    d = summarise(rows, groups=[i // 3 for i in range(12)])["dice"]
    assert d["low"] <= d["mean"] <= d["high"]


def test_picture_and_mask_move_together():
    """In the notebook the flip was applied to the picture only. Here the red area must sit under the mask."""
    v = np.full((60, 60), 0.05, np.float32)
    v[8:26, 34:54] = 1.0  # One strong area, off centre, so that a missed flip would show.
    ok = 0
    for seed in range(12):
        im, mask = thz.training_picture(v, np.random.default_rng(seed))
        assert im.shape == (256, 256, 3) and mask.shape == (256, 256)
        if mask.sum() < 50:
            continue  # Cropped away.
        im = im.astype(int)
        other = ~mask.astype(bool) & (np.abs(im - 255).sum(2) > 60)
        redness = im[..., 0] - im[..., 2]
        assert redness[mask.astype(bool)].mean() > redness[other].mean() + 60
        ok += 1
    assert ok >= 8


def test_every_terahertz_scan_has_its_files():
    index = thz.load_index()
    assert len(index) == 42 and len({o["sample"] for o in index}) == 9
    for o in index:
        im, ref = thz.load_picture(o["name"])
        assert im.shape == (256, 256, 3) and ref.any()


def test_no_patient_is_in_two_parts():
    patient = np.repeat(np.arange(100), 2)
    data = {"patient": patient, "fold": np.repeat(np.arange(100) % 5 + 1, 2)}
    for fold in range(1, 6):
        parts = ultrasound.split(data, fold)
        assert sum(p.astype(int) for p in parts).tolist() == [1] * 200
        people = [set(patient[p]) for p in parts]
        assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2])


def test_network_shape_and_loss():
    net = UNet(base=8)
    x = torch.randn(2, 3, 64, 64)
    y = (torch.rand(2, 1, 64, 64) > 0.8).float()
    out = net(x)
    assert out.shape == y.shape
    good, bad = combined_loss((y * 2 - 1) * 12, y), combined_loss((1 - y * 2) * 12, y)
    assert good < 0.05 < bad


def test_shapes_follow_the_mask():
    out = shapes(square(10, 40))
    assert len(out) == 1 and {tuple(p) for p in out[0]} == {(10, 10), (10, 39), (39, 39), (39, 10)}
    assert shapes(np.zeros((50, 50), bool)) == []


def test_the_online_copy_uses_the_same_network(monkeypatch):
    """The network for the browser gives the same probabilities as the one in Python."""
    pytest.importorskip("onnxscript")
    onnx = pytest.importorskip("onnx")
    from onnx.reference import ReferenceEvaluator

    small = UNet(base=2).eval()
    monkeypatch.setattr(browser, "load_model", lambda kind: small)
    net = ReferenceEvaluator(onnx.load_from_string(browser.to_onnx("ultrasound")))
    picture = np.random.default_rng(0).integers(0, 256, (1, 256, 256), np.uint8)
    x = to_tensor(picture)
    expected = (torch.sigmoid(small(x)) + torch.sigmoid(small(x.flip(3))).flip(3)) / 2
    got = net.run(None, {"picture": x.numpy()})[0]
    assert np.abs(got - expected.detach().numpy()).max() < 0.01
