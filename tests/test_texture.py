"""Unit test klasifikasi slot tanpa latar (tekstur/tepi/warna)."""

import cv2
import numpy as np

from src.config import Params
from src.texture import (classify_texture_slot, occupied_mask,
                         occupied_score, slot_features)

H, W = 300, 300
SLOT = {"name": "s", "points": [[10, 10], [290, 10], [290, 290], [10, 290]]}


def _paving(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 80, np.uint8)
    for y in range(0, H, 12):
        for x in range(0, W, 12):
            g = int(rng.integers(45, 115))
            cv2.rectangle(img, (x, y), (x + 10, y + 10), (g, g, g), -1)
    noise = rng.normal(0, 14, (H, W, 1)).repeat(3, axis=2)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _car_on_paving():
    img = _paving()
    cv2.rectangle(img, (40, 40), (260, 260), (210, 210, 215), -1)
    cv2.rectangle(img, (60, 90), (240, 150), (40, 40, 45), -1)
    return img


def test_fitur_dasar_dalam_rentang():
    feats = slot_features(_paving(), SLOT, Params())
    for key in ("flatness", "edge_density", "color_ratio",
                "dark_ratio", "bright_ratio", "val_std"):
        assert 0.0 <= feats[key] <= 1.0, (key, feats[key])
    assert feats["area"] > 0


def test_mobil_lebih_terisi_daripada_paving():
    p = Params()
    paving = occupied_score(slot_features(_paving(), SLOT, p), p)
    mobil = occupied_score(slot_features(_car_on_paving(), SLOT, p), p)
    assert mobil > paving
    assert mobil >= p.texture_threshold > paving


def test_classify_texture_slot_status():
    p = Params()
    kosong = classify_texture_slot(_paving(), SLOT, p)
    terisi = classify_texture_slot(_car_on_paving(), SLOT, p)
    assert kosong["status"] == "kosong"
    assert terisi["status"] == "terisi"
    assert "features" in terisi and "score" in terisi


def test_occupied_mask_hanya_slot_terisi():
    p = Params()
    states = [
        classify_texture_slot(_paving(), SLOT, p),
        classify_texture_slot(
            _car_on_paving(),
            {"name": "t", "points": [[10, 10], [290, 10], [290, 290], [10, 290]]},
            p,
        ),
    ]
    mask = occupied_mask((H, W, 3), states)
    assert mask.shape == (H, W)
    assert int(mask.max()) == 255
