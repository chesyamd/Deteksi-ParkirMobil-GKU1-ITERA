"""Penyelarasan tepi slot ke garis marka putih (snap-to-line).

Registrasi SIFT pada paving yang berulang bisa menghasilkan skala homografi
yang sedikit meleset, sehingga kotak slot bergeser dari marka. Modul ini
memperbaikinya: setelah ROI dipindahkan ke foto uji, tepi kiri/kanan tiap slot
digeser ke garis putih terdekat.

Konsep pengolahan citra:
- segmentasi warna: HSV, ambang kecerahan tinggi + saturasi rendah (marka putih);
- proyeksi/regresi linear: untuk tiap kolom dekat tepi slot, cari pusat garis
  putih per baris, lalu fit ``x = a*y + b`` (marka miring karena perspektif);
- pencarian lokal (search window) agar tidak menempel ke nat paving yang jauh.

Bila garis tidak ditemukan, tepi slot dibiarkan apa adanya (tidak menebak).
"""

import cv2
import numpy as np

from .config import Params
from .roi import slot_points


def white_mask(bgr, v_thresh=195, s_thresh=70):
    """Masker marka putih: kecerahan tinggi dan saturasi rendah."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    return (((v >= v_thresh) & (s <= s_thresh)).astype(np.uint8)) * 255


def fit_boundary(mask, x_expect, y_top, y_bot, search=45):
    """Fit garis putih ``x = a*y + b`` dekat ``x_expect``.

    Mengembalikan ``(a, b)`` atau ``None`` bila garis tidak cukup terlihat.
    """
    h, w = mask.shape[:2]
    y0 = max(0, int(min(y_top, y_bot)))
    y1 = min(h, int(max(y_top, y_bot)))
    x0 = max(0, int(x_expect - search))
    x1 = min(w, int(x_expect + search))
    if y1 - y0 < 8 or x1 - x0 < 4:
        return None

    ys, xs = [], []
    for y in range(y0, y1):
        idx = np.where(mask[y, x0:x1] > 0)[0]
        if len(idx) >= 2:
            xs.append(x0 + float(np.median(idx)))
            ys.append(float(y))
    if len(ys) < max(8, int((y1 - y0) * 0.15)):
        return None

    ys = np.asarray(ys)
    xs = np.asarray(xs)
    A = np.vstack([ys, np.ones_like(ys)]).T
    coef, *_ = np.linalg.lstsq(A, xs, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    # tolak kemiringan ekstrem (bukan marka)
    if abs(a) > 2.0:
        return None
    return a, b


def snap_slots(bgr, slots, p: Params):
    """Geser tepi kiri/kanan slot ke garis putih terdekat."""
    mask = white_mask(bgr, p.snap_v_thresh, p.snap_s_thresh)
    out = []
    for slot in slots:
        pts = slot_points(slot).astype(float)  # TL, TR, BR, BL
        y_top = float(pts[:, 1].min())
        y_bot = float(pts[:, 1].max())
        left_x = float((pts[0, 0] + pts[3, 0]) / 2.0)
        right_x = float((pts[1, 0] + pts[2, 0]) / 2.0)

        new = pts.copy()
        left = fit_boundary(mask, left_x, y_top, y_bot, p.snap_search)
        right = fit_boundary(mask, right_x, y_top, y_bot, p.snap_search)
        if left is not None:
            a, b = left
            new[0, 0] = a * y_top + b
            new[3, 0] = a * y_bot + b
        if right is not None:
            a, b = right
            new[1, 0] = a * y_top + b
            new[2, 0] = a * y_bot + b

        # jaga urutan kiri < kanan dan lebar wajar
        width = float(new[:, 0].max() - new[:, 0].min())
        if width < 20:
            new = pts
        out.append({
            "name": slot["name"],
            "points": np.clip(new, [0, 0], [bgr.shape[1] - 1, bgr.shape[0] - 1])
                            .astype(int).tolist(),
            "snapped_left": left is not None,
            "snapped_right": right is not None,
        })
    return out
