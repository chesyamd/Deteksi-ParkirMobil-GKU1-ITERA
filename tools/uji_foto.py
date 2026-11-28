"""Uji cepat: masukkan satu folder foto, keluar overlay slot kosong/terisi.

Alat ini yang kamu pakai untuk "nanti tinggal input foto dari database kita,
lalu dilihat/ditandai ROI kotak posisi yang kosong".

Contoh::

    python tools/uji_foto.py --input data/raw --database data/database \
        --out data/outputs/uji

Hasil per foto: ``<nama>_overlay.jpg`` (hijau = kosong, merah = terisi),
``<nama>_mask.png``, dan ``ringkasan.csv`` berisi jumlah slot kosong.
Foto yang tidak cocok ke adegan mana pun ditandai ``ditolak``.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import VERSIONS  # noqa: E402
from src.database import SceneDatabase  # noqa: E402
from src.pipeline import detect_photo  # noqa: E402
from src.preprocess import load_image  # noqa: E402
from src.roi import draw_overlay  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _images(path: Path):
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXT)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Uji folder foto -> overlay slot")
    ap.add_argument("--input", required=True, help="folder/berkas foto uji")
    ap.add_argument("--database", default="data/database")
    ap.add_argument("--out", default="data/outputs/uji")
    ap.add_argument("--version", default="usulan", choices=list(VERSIONS))
    ap.add_argument("--size", default="1280x960")
    args = ap.parse_args(argv)

    w, h = (int(v) for v in args.size.lower().split("x"))
    size = (w, h)
    from dataclasses import replace
    p = replace(VERSIONS[args.version], resize=size)
    db = SceneDatabase(args.database, size=size)
    if not db.scenes:
        raise SystemExit(
            f"Database kosong di {args.database}. Jalankan "
            "`python -m src.database build` setelah mengisi refs/."
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in _images(Path(args.input)):
        img = load_image(path)
        res = detect_photo(img, db, p)
        row = {
            "image": path.name,
            "scene": res.get("scene_id") or "",
            "dikenali": "ya" if res["recognized"] else "tidak",
            "slot_kosong": res["free"],
            "slot_total": res["total"],
            "pesan": res.get("reason", ""),
        }
        if res["recognized"]:
            overlay = draw_overlay(img, res["states"])
            cv2.imwrite(str(out_dir / f"{path.stem}_overlay.jpg"), overlay)
            cv2.imwrite(str(out_dir / f"{path.stem}_mask.png"), res["mask"])
        else:
            canvas = img.copy()
            cv2.putText(canvas, "TIDAK DIKENALI - perlu foto latar baru",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(out_dir / f"{path.stem}_overlay.jpg"), canvas)
        rows.append(row)
        status = (f"kosong {res['free']}/{res['total']}"
                  if res["recognized"] else "DITOLAK")
        print(f"{path.name}: {status} ({res.get('scene_id') or '-'})")

    with open(out_dir / "ringkasan.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                                ["image", "scene", "dikenali", "slot_kosong",
                                 "slot_total", "pesan"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nHasil -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
