# TODO yang Butuh Manusia

Daftar ini sengaja dipisahkan dari kode. Kerjakan setelah foto tersedia.

## Data

- [ ] Ambil foto primer di GKU 1 ITERA (beberapa adegan/sudut pandang).
- [ ] Konversi HEIC -> JPG 1280x960 (`tools/convert_heic.py`).
- [ ] Isi `data/database/<adegan>/refs/` (7-20 foto kosong per adegan).
- [ ] Isi `scene.json` tiap adegan (waktu, cuaca, kamera, catatan).
- [ ] Build database (`python -m src.database build`).
- [ ] Kalibrasi ROI manual per adegan (`tools/roi_editor.py`).
      ROI `gedung_a/b/c` & `pohon_a` sudah terukur dan dicek cocok marka;
      `gku1_pohon_c` masih draf (belum ada foto uji ber-GT).
- [x] Tentukan ambang `texture_threshold` final (0.35; plateau 0.25-0.40 = 100%,
      contrast_low=0.20, high=0.26).
- [x] Cek ROI (`tools/preview_roi.py`).
- [ ] Labeli `data/ground_truth/ground_truth.csv` (5 foto sudah; butuh pelabel
      kedua untuk validasi antar-pelabel).
- [ ] Catat kondisi pengambilan (protokol di `docs/protokol_pengambilan_foto.md`).

## Eksperimen

- [x] Jalankan evaluasi pada data asli (`src.evaluate`).
- [x] Periksa `results.md`, `sensitivity.csv`, `failures.csv`.
- [x] Tuning parameter di `src/config.py` (jika perlu), catat alasannya.
- [x] Pastikan angka laporan berasal dari data asli, bukan `sandbox/`.

## Dokumen & luaran

- [ ] Isi proposal (`docs/proposal.md`).
- [ ] Isi laporan 5 bab (`docs/laporan_outline.md`, `docs/template_hasil.md`).
- [ ] Lengkapi daftar pustaka (`docs/bacaan.md`).
- [ ] Buat slide presentasi.
- [ ] Rekam video demo (`docs/naskah_video.md`).
- [ ] Uji aplikasi Streamlit dengan data asli.
- [ ] Isi catatan progres mingguan (`docs/progres_mingguan.md`).
- [ ] Bersihkan data sensitif (wajah/plat) sebelum berbagi.

## Verifikasi akhir

- [x] `python -m pytest -q` lulus.
- [ ] `python -m src.database build` berhasil untuk semua adegan.
- [x] `python -m src.evaluate ...` menghasilkan semua berkas.
- [x] Tidak ada foto mentah besar yang ter-commit.
- [ ] README dan perintah reproduksi sudah dicoba dari awal.
