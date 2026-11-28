"""ROI cepat: tarik SATU kotak area parkir, sistem membagi jadi N slot.

Cocok kalau kamu tidak mau menandai tiap slot satu per satu. Alat ini tidak
mendeteksi marka (di foto handheld marka sering tipis dan paving terang, jadi
deteksi otomatis tidak andal). Kamu cukup menentukan area + jumlah slot.

Contoh interaktif (jendela OpenCV terbuka)::

    python tools/roi_quick.py data/database/gku1_gedung_a/canonical.jpg \
        --out data/database/gku1_gedung_a/roi.json --cols 5 --rows 1

Contoh tanpa GUI (area dalam piksel 1280x960)::

    python tools/roi_quick.py data/database/gku1_gedung_a/canonical.jpg \
        --area 80,470,1080,240 --cols 5 --rows 1 \
        --out data/database/gku1_gedung_a/roi.json

Setelah ROI tersimpan, uji foto dengan::

    python -m src.main --image data/raw/IMG_3043.jpg --database data/database \
        --out data/outputs/uji.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TARGET_SIZE  # noqa: E402
from src.roi import save_slots  # noqa: E402


def grid_slots(area, cols, rows, inset=0.06, prefix="slot"):
    """Bagi ``area`` (x,y,w,h) menjadi cols x rows slot dengan inset."""
    x, y, w, h = area
    cw, ch = w / cols, h / rows
    slots = []
    i = 1
    for r in range(rows):
        for c in range(cols):
            x0 = x + c * cw
            y0 = y + r * ch
            ix, iy = cw * inset, ch * inset
            slots.append({
                "name": f"{prefix}_{i}",
                "x": int(round(x0 + ix)),
                "y": int(round(y0 + iy)),
                "w": int(round(cw - 2 * ix)),
                "h": int(round(ch - 2 * iy)),
            })
            i += 1
    return slots


def _parse_area(text):
    vals = [int(v) for v in str(text).replace(" ", "").split(",")]
    if len(vals) != 4:
        raise ValueError("--area harus x,y,w,h")
    return tuple(vals)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ROI cepat: 1 kotak -> N slot")
    ap.add_argument("image", help="foto kanonik adegan")
    ap.add_argument("--out", default="data/roi/roi.json")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--inset", type=float, default=0.06,
                    help="margin dalam tiap slot (fraksi lebar/tinggi sel)")
    ap.add_argument("--area", default=None,
                    help="x,y,w,h area parkir (tanpa GUI)")
    ap.add_argument("--size", default=f"{TARGET_SIZE[0]}x{TARGET_SIZE[1]}")
    ap.add_argument("--preview", default=None,
                    help="simpan gambar pratinjau (opsional)")
    args = ap.parse_args(argv)

    w, h = (int(v) for v in args.size.lower().split("x"))
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Citra tidak ditemukan: {args.image}")
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    if args.area:
        area = _parse_area(args.area)
    else:
        print("Tarik SATU kotak mengelilingi area parkir, lalu tekan ENTER/SPACE.")
        area = tuple(int(v) for v in cv2.selectROI(
            "ROI cepat: tarik area parkir", img, showCrosshair=True,
            fromCenter=False))
        cv2.destroyAllWindows()
        if area[2] <= 0 or area[3] <= 0:
            raise SystemExit("Area kosong; dibatalkan.")

    slots = grid_slots(area, args.cols, args.rows, args.inset)
    note = (f"ROI cepat: area={area}, {args.cols}x{args.rows} slot "
            f"(periksa dengan tools/preview_roi.py)")
    save_slots(args.out, slots, size=(w, h), note=note)
    print(f"Tersimpan {len(slots)} slot -> {args.out}")

    if args.preview:
        disp = img.copy()
        cv2.rectangle(disp, (area[0], area[1]),
                      (area[0] + area[2], area[1] + area[3]), (0, 180, 255), 2)
        for s in slots:
            cv2.rectangle(disp, (s["x"], s["y"]),
                          (s["x"] + s["w"], s["y"] + s["h"]), (0, 200, 0), 2)
            cv2.putText(disp, s["name"], (s["x"] + 4, s["y"] + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)
        Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.preview, disp)
        print("Pratinjau ->", args.preview)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
