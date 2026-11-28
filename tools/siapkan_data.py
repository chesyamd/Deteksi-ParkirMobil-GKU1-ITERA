"""Siapkan data dari folder ramah-pengguna ``data/MULAI_DI_SINI``.

Kamu hanya perlu menaruh foto ke subfolder:

    data/MULAI_DI_SINI/<nama_adegan>_kosong/   -> foto parkiran KOSONG
    data/MULAI_DI_SINI/foto_uji/               -> foto parkiran ADA MOBIL

Lalu jalankan::

    python tools/siapkan_data.py

Skrip ini akan:
1. mengubah HEIC/JPG/PNG menjadi JPG 1280x960,
2. menyalin foto kosong ke ``data/database/<nama_adegan>/refs/``,
3. membuat ``scene.json`` sederhana bila belum ada,
4. menyalin foto uji ke ``data/raw/``,
5. menjalankan ``python -m src.database build`` otomatis.

Gunakan ``--clean`` untuk menghapus salinan lama (berdasarkan manifest) sebelum
menyalin ulang. Foto asli di ``data/MULAI_DI_SINI`` tidak pernah dihapus.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from convert_heic import IMAGE_EXT, convert_one  # noqa: E402

INPUT_DIR = ROOT / "data" / "MULAI_DI_SINI"
DB_DIR = ROOT / "data" / "database"
RAW_DIR = ROOT / "data" / "raw"
MANIFEST = INPUT_DIR / ".manifest.json"
TARGET = (1280, 960)


def _images(folder: Path):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXT)


def _load_manifest():
    if not MANIFEST.exists():
        return []
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_manifest(items):
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(items, indent=2, ensure_ascii=False),
                        encoding="utf-8")


def _clean_previous():
    items = _load_manifest()
    removed = 0
    for item in items:
        target = ROOT / item["target"]
        if target.exists():
            target.unlink()
            removed += 1
    if removed:
        print(f"  menghapus {removed} salinan lama.")
    _save_manifest([])


def _unique_target(folder: Path, stem: str):
    target = folder / f"{stem}.jpg"
    if not target.exists():
        return target
    i = 2
    while (folder / f"{stem}_{i}.jpg").exists():
        i += 1
    return folder / f"{stem}_{i}.jpg"


def _copy_images(sources, target_dir: Path, manifest, label: str):
    target_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in sources:
        dst = _unique_target(target_dir, src.stem)
        try:
            via = convert_one(src, dst, size=TARGET, quality=92)
        except Exception as exc:  # noqa: BLE001
            print(f"  [GAGAL] {src.name}: {exc}")
            continue
        manifest.append({
            "source": str(src.relative_to(ROOT)).replace("\\", "/"),
            "target": str(dst.relative_to(ROOT)).replace("\\", "/"),
        })
        copied += 1
        print(f"  [{via}] {src.name} -> {dst.relative_to(ROOT)}")
    print(f"  {label}: {copied} foto disalin.")
    return copied


def _scene_id_from_folder(folder_name: str):
    """``gku1_gedung_kosong`` -> ``gku1_gedung``."""
    name = folder_name.strip()
    if name.lower().endswith("_kosong"):
        name = name[:-len("_kosong")]
    return name or folder_name


def _write_scene_json(scene_dir: Path, scene_id: str):
    path = scene_dir / "scene.json"
    if path.exists():
        return
    scene_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "id": scene_id,
        "name": scene_id,
        "note": "TODO: isi deskripsi adegan, waktu, cuaca, dan kamera.",
        "captured_at": "",
        "camera": "",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  membuat {path.relative_to(ROOT)} (silakan diedit nanti)")


def _run_build():
    print("\nMembangun latar median tiap adegan...")
    cmd = [sys.executable, "-m", "src.database", "build"]
    result = subprocess.run(cmd, cwd=ROOT)
    return result.returncode == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Siapkan data dari MULAI_DI_SINI")
    ap.add_argument("--clean", action="store_true",
                    help="hapus salinan lama (dari manifest) sebelum menyalin")
    ap.add_argument("--no-build", action="store_true",
                    help="jangan otomatis menjalankan src.database build")
    args = ap.parse_args(argv)

    if not INPUT_DIR.is_dir():
        print(f"Folder tidak ditemukan: {INPUT_DIR}")
        return 1

    if args.clean:
        print("Membersihkan salinan lama...")
        _clean_previous()

    manifest = []
    scene_folders = []
    test_folders = []

    for folder in sorted(p for p in INPUT_DIR.iterdir() if p.is_dir()):
        name = folder.name.lower()
        if "uji" in name:
            test_folders.append(folder)
        elif "kosong" in name or _images(folder):
            scene_folders.append(folder)

    print("=== FOTO KOSONG (latar adegan) ===")
    total_refs = 0
    if not scene_folders:
        print("  (belum ada folder foto kosong)")
    for folder in scene_folders:
        imgs = _images(folder)
        if not imgs:
            print(f"  lewati {folder.name}: tidak ada foto")
            continue
        scene_id = _scene_id_from_folder(folder.name)
        scene_dir = DB_DIR / scene_id
        refs_dir = scene_dir / "refs"
        print(f"\nAdegan '{scene_id}' ({len(imgs)} foto):")
        total_refs += _copy_images(imgs, refs_dir, manifest, "refs")
        _write_scene_json(scene_dir, scene_id)

    print("\n=== FOTO UJI (ada mobil) ===")
    total_tests = 0
    if not test_folders:
        print("  (belum ada folder foto_uji)")
    for folder in test_folders:
        imgs = _images(folder)
        if not imgs:
            print(f"  lewati {folder.name}: tidak ada foto")
            continue
        print(f"\nFolder '{folder.name}' ({len(imgs)} foto):")
        total_tests += _copy_images(imgs, RAW_DIR, manifest, "foto uji")

    _save_manifest(manifest)

    print("\n=== RINGKASAN ===")
    print(f"Foto kosong disalin : {total_refs}")
    print(f"Foto uji disalin    : {total_tests}")

    built = True
    if total_refs and not args.no_build:
        built = _run_build()
    elif not total_refs:
        print("\nBelum ada foto kosong, jadi database belum bisa di-build.")
        print("Tambahkan 7-20 foto parkiran KOSONG ke "
              "data/MULAI_DI_SINI/adegan_1_kosong/ lalu jalankan lagi.")

    print("\n=== LANGKAH BERIKUTNYA ===")
    if total_refs and built:
        scenes = sorted(p.name for p in DB_DIR.iterdir()
                        if p.is_dir() and (p / "canonical.jpg").exists())
        print("Adegan siap dipakai:")
        for s in scenes:
            print(f"  - {s}")
        first_scene = scenes[0] if scenes else "gku1_gedung_a"
        print("\n1. Tandai slot parkir pada foto kanonik (jendela OpenCV akan terbuka):")
        print(f"   python tools/roi_editor.py data/database/{first_scene}/canonical.jpg "
              f"--shape polygon --out data/database/{first_scene}/roi.json")
        print("   (klik kiri = titik sudut, klik kanan = tutup slot, ESC = selesai)")
        print("   Ulangi untuk setiap adegan di atas.")
        print("\n2. Cek hasil ROI:")
        print(f"   python tools/preview_roi.py --image data/database/{first_scene}/canonical.jpg "
              f"--roi data/database/{first_scene}/roi.json --out data/outputs/roi_preview.jpg")
        print("\n3. Isi data/ground_truth/ground_truth.csv untuk foto uji,")
        print("   lalu jalankan evaluasi:")
        print("   python -m src.evaluate --database data/database --images data/raw "
              "--gt data/ground_truth/ground_truth.csv --out data/outputs --save-overlays")
    else:
        print("Lengkapi foto kosong lalu jalankan lagi: python tools/siapkan_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
