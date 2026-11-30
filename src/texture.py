"""Klasifikasi slot TANPA latar: tekstur, tepi, dan warna di dalam ROI.

Cocok untuk foto handheld yang sudut pandangnya tidak identik dan tidak selalu
punya foto kosong yang sejajar. Prinsipnya:

- Slot kosong (paving/aspal) = tekstur kecil berulang: std lokal moderat,
  banyak tepi nat, warna cenderung netral.
- Slot terisi mobil = permukaan halus besar (std lokal rendah), area terang
  (bodi) atau gelap (kaca/bayangan) besar, dan sering berwarna.

Fitur utama:
- ``flatness`` = 1 - normalisasi(std blok), tinggi untuk bodi mobil halus.
- ``bright_ratio`` / ``dark_ratio`` = proporsi piksel sangat terang/gelap.
- ``color_ratio`` = proporsi piksel bersaturasi tinggi.
- ``edge_density`` = kerapatan tepi Canny (paving tinggi, bodi rendah).

Registrasi SIFT tetap dipakai HANYA untuk memindahkan ROI dari bingkai kanonik
ke foto uji; jalur ini tidak memakai background subtraction.
"""

import cv2
import numpy as np

from .config import Params
from .preprocess import enhance
from .roi import slot_bbox, slot_points

EMPTY_FEATURES = {
    "area": 0, "flatness": 0.0, "block_std": 0.0, "edge_density": 0.0,
    "sat_mean": 0.0, "color_ratio": 0.0, "dark_ratio": 0.0,
    "bright_ratio": 0.0, "val_std": 0.0,
}


def clip_slot(slot, shape):
    """Batasi polygon slot ke dalam batas citra (hindari koordinat negatif)."""
    H, W = shape[:2]
    pts = slot_points(slot).astype(np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
    out = {"name": slot["name"], "points": pts.astype(int).tolist()}
    if slot.get("points") is None:
        x, y, w, h = slot_bbox(slot)
        out = {"name": slot["name"], "x": int(max(0, x)), "y": int(max(0, y)),
               "w": int(min(w, W - max(0, x))), "h": int(min(h, H - max(0, y)))}
    return out


def _region(bgr, slot):
    """Potong ROI slot + masker bentuknya (kotak/poligon).

    Mengembalikan ``(roi, mask, box)`` dengan ``box = (x0, y0, x1, y1)``.
    """
    slot = clip_slot(slot, bgr.shape)
    x, y, w, h = slot_bbox(slot)
    H, W = bgr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return None, None, None
    roi = bgr[y0:y1, x0:x1]
    mask = np.zeros(roi.shape[:2], np.uint8)
    pts = slot_points(slot) - np.array([x0, y0], np.int32)
    cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 255)
    return roi, mask, (x0, y0, x1, y1)


def _block_std(gray, mask, block=16):
    """Median std lokal per blok di dalam ROI (paving > bodi mobil)."""
    h, w = gray.shape
    stds = []
    for yy in range(0, max(1, h - block + 1), block):
        for xx in range(0, max(1, w - block + 1), block):
            m = mask[yy:yy + block, xx:xx + block]
            if np.count_nonzero(m) < 0.5 * m.size:
                continue
            block_px = gray[yy:yy + block, xx:xx + block]
            stds.append(float(block_px.std()))
    return float(np.median(stds)) if stds else 0.0


def slot_features(bgr, slot, p: Params, gray_full=None):
    """Hitung fitur tekstur/warna di dalam ROI slot.

    ``gray_full`` opsional: grayscale yang SUDAH dipra-proses (blur/CLAHE)
    seukuran ``bgr``. Bila diberikan, fitur intensitas (std, tepi, flatness)
    dihitung dari citra yang dipra-proses itu, sedangkan fitur warna tetap
    dari ``bgr`` asli. Ini membuat ``use_blur``/``use_clahe`` benar-benar
    berpengaruh pada metode usulan (sebelumnya diabaikan).
    """
    roi, mask, box = _region(bgr, slot)
    if roi is None or mask is None:
        return dict(EMPTY_FEATURES)

    if gray_full is not None:
        x0, y0, x1, y1 = box
        gray = gray_full[y0:y1, x0:x1]
    else:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    inside = mask > 0
    area = int(np.count_nonzero(inside))
    if area == 0:
        return dict(EMPTY_FEATURES)

    block_std = _block_std(gray, mask, int(p.texture_block))
    # flatness: std 0 -> 1, std >= 40 -> 0 (skala piksel 0..255)
    flatness = float(np.clip(1.0 - block_std / 40.0, 0.0, 1.0))

    if p.use_edge:
        edges = cv2.Canny(gray, int(p.edge_low), int(p.edge_high))
        edge_density = float(np.count_nonzero((edges > 0) & inside)) / area
    else:
        edge_density = 0.0

    sat = hsv[..., 1].astype(np.float32) / 255.0
    val = hsv[..., 2]
    sat_mean = float(sat[inside].mean())
    color_ratio = float(np.count_nonzero((sat > p.sat_thresh / 255.0) & inside)) / area
    dark_ratio = float(np.count_nonzero((val < p.dark_thresh) & inside)) / area
    bright_ratio = float(np.count_nonzero((val > p.bright_thresh) & inside)) / area

    vals = gray[inside].astype(np.float32)
    val_std = float(vals.std()) / 255.0

    return {
        "area": area,
        "flatness": round(flatness, 4),
        "block_std": round(block_std, 2),
        "edge_density": round(edge_density, 4),
        "sat_mean": round(sat_mean, 4),
        "color_ratio": round(color_ratio, 4),
        "dark_ratio": round(dark_ratio, 4),
        "bright_ratio": round(bright_ratio, 4),
        "val_std": round(val_std, 4),
    }


def contrast_score(feats, p: Params):
    """Skor utama: variasi intensitas dalam slot, dinormalisasi ke 0..1.

    Slot kosong (paving seragam) punya std intensitas rendah; slot terisi
    (bodi + kaca + bayangan) punya std tinggi. ``contrast_low`` dan
    ``contrast_high`` adalah batas std (0..1) yang dipetakan ke 0..1.
    """
    std = feats.get("val_std", 0.0)
    low, high = p.contrast_low, p.contrast_high
    if high <= low:
        return 0.0
    return float(np.clip((std - low) / (high - low), 0.0, 1.0))


def occupied_score(feats, p: Params):
    """Skor 0..1; makin tinggi makin mungkin ada kendaraan.

    Skor utama = ``contrast_score`` (paling diskriminatif pada data asli).
    Fitur tepi/warna/kecerahan ditambahkan sebagai pendukung bila diaktifkan.
    """
    parts = [(p.contrast_weight, contrast_score(feats, p))]
    if p.use_edge:
        edge = feats.get("edge_density", 0.0)
        parts.append((p.edge_weight, float(np.clip(1.0 - edge / 0.35, 0.0, 1.0))))
    if p.use_color:
        parts.append((p.color_weight, feats.get("color_ratio", 0.0)))
    if p.use_flatness:
        parts.append((p.flat_weight, feats.get("flatness", 0.0)))
    total_w = sum(w for w, _ in parts)
    if total_w <= 0:
        return 0.0
    return float(sum(w * v for w, v in parts) / total_w)


def classify_texture_slot(bgr, slot, p: Params, gray_full=None):
    """Klasifikasikan satu slot dari fitur tekstur/warna (tanpa latar).

    ``gray_full`` opsional: grayscale pra-proses (blur/CLAHE) seukuran ``bgr``.
    """
    slot = clip_slot(slot, bgr.shape)
    feats = slot_features(bgr, slot, p, gray_full=gray_full)
    score = occupied_score(feats, p)
    x, y, w, h = slot_bbox(slot)
    state = {
        "name": slot["name"],
        "x": x, "y": y, "w": w, "h": h,
        "ratio": round(score, 4),
        "score": round(score, 4),
        "status": "terisi" if score >= p.texture_threshold else "kosong",
        "features": feats,
    }
    if slot.get("points"):
        state["points"] = slot_points(slot).tolist()
    return state


def occupied_mask(shape, states):
    """Masker tampilan: area slot yang diprediksi terisi."""
    mask = np.zeros(shape[:2], np.uint8)
    for s in states:
        if s["status"] != "terisi":
            continue
        pts = s.get("points")
        if pts:
            poly = np.array(pts, np.int32).reshape(-1, 1, 2)
        else:
            poly = np.array([[s["x"], s["y"]], [s["x"] + s["w"], s["y"]],
                             [s["x"] + s["w"], s["y"] + s["h"]],
                             [s["x"], s["y"] + s["h"]]], np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [poly], 255)
    return mask
