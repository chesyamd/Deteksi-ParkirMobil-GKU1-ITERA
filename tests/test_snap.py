"""Unit test penyelarasan tepi slot ke garis marka putih (snap)."""

import numpy as np

from src.config import Params
from src.snap import fit_boundary, snap_slots, white_mask

H, W = 300, 400


def _white_line_canvas(x_at_top, x_at_bottom, v=230):
    """Citra gelap dengan satu garis putih miring dari atas ke bawah."""
    img = np.full((H, W, 3), 40, np.uint8)
    for y in range(H):
        t = y / (H - 1)
        x = int(round(x_at_top + (x_at_bottom - x_at_top) * t))
        if 0 <= x < W:
            img[y, max(0, x - 1):min(W, x + 2)] = (v, v, v)
    return img


def _slot(x_left, x_right):
    return {
        "name": "s",
        "points": [[x_left, 40], [x_right, 40], [x_right, 260], [x_left, 260]],
    }


def test_white_mask_menandai_marka_putih():
    img = _white_line_canvas(100, 100)
    mask = white_mask(img, 195, 70)
    assert mask[150, 100] == 255
    assert mask[150, 20] == 0


def test_fit_boundary_menemukan_garis_miring():
    img = _white_line_canvas(100, 180)
    mask = white_mask(img, 195, 70)
    coef = fit_boundary(mask, x_expect=100, y_top=40, y_bot=260, search=45)
    assert coef is not None
    a, b = coef
    # kemiringan positif: x naik seiring y
    assert a > 0.2


def test_snap_menggeser_tepi_ke_garis():
    img = _white_line_canvas(100, 100)
    # slot awalnya jauh di kiri garis (x=70), harus digeser ke ~100
    slot = _slot(70, 200)
    out = snap_slots(img, [slot], Params())
    assert out[0]["snapped_left"] is True
    left_x = (out[0]["points"][0][0] + out[0]["points"][3][0]) / 2
    assert abs(left_x - 100) <= 6


def test_snap_tanpa_garis_membiarkan_tepi():
    img = np.full((H, W, 3), 40, np.uint8)  # tanpa marka
    slot = _slot(70, 200)
    out = snap_slots(img, [slot], Params())
    assert out[0]["snapped_left"] is False
    assert out[0]["snapped_right"] is False
    assert out[0]["points"] == slot["points"]
