# HANDOVER - Deteksi Slot Parkir GKU 1 ITERA

Dokumen ini untuk engineer/agent berikutnya yang akan memperbaiki **presisi ROI
dan akurasi deteksi**. Baca dulu bagian "Status jujur" sebelum mengubah apa pun.

- Repo: `C:\Kuliah\Deteksi-ParkirMobil-GKU1-ITERA`
- Branch aktif: `main`
- Commit terakhir saat handover: `9188e77`
- Python: 3.12 (diuji), OpenCV 5.1, numpy 2.5, pytest
- Bahasa kode/dokumen: Python + komentar Bahasa Indonesia

---

## 1. Status jujur (WAJIB dibaca)

**Yang sudah bekerja:**
- Pipeline end-to-end berjalan: pilih adegan -> registrasi -> snap ke garis
  putih -> pra-pemrosesan (blur+CLAHE) -> klasifikasi slot -> overlay.
- 5 foto berlabel (23 slot) mencapai akurasi 100% pada konfigurasi usulan.
- Baseline (bgsub tanpa registrasi/median/pra-proses/morfologi/snap) = 86.96%.
- Ablasi kini bermakna: tanpa registrasi = 91.30%, tanpa blur = 78.26%,
  pembanding bgsub = 60.87%, bgsub tanpa median = 65.22%; tanpa tepi/warna/CLAHE
  = 100% (di data ini).
- Tes otomatis: 51 passed.

**Yang BELUM presisi (ini alasan handover):**
1. **Registrasi SIFT pada paving berulang bisa salah skala** (~16% terlalu
   besar), sehingga ROI mentah bergeser ke kanan. Mitigasi saat ini adalah
   `src/snap.py` (geser tepi ke garis putih). Ini menambal, bukan memperbaiki
   akar masalah registrasi.
2. **Snap bisa gagal/ambigu** bila marka tertutup mobil, bayangan, atau garis
   tipis. Bila garis tidak ditemukan, tepi dibiarkan apa adanya.
3. **Batas vertikal slot (atas/bawah) masih kasar** (dari ROI kanonik +
   homografi). Snap hanya memperbaiki tepi kiri/kanan.
4. **Sampel kecil**: hanya 5 foto berlabel. 100% tidak boleh diklaim sebagai
   generalisasi.
5. **2 foto belum punya adegan cocok**: `IMG_3043`, `IMG_3023` (ditolak).
   `IMG_3007` sudah masuk ground truth (5 slot, benar semua).
6. **Mobil warna terang (silver/olive) kontrasnya paling rendah**. Ambang 0.35
   dipilih di tengah plateau sensitivitas 0.25-0.40 (100% di data berlabel);
   mulai 0.45 muncul false negative (olive ~0.42). Mobil lebih terang berisiko
   false negative.
7. **Ground truth pernah salah** dan sudah diperbaiki lewat verifikasi crop
   per slot. Selalu verifikasi ulang sebelum mengevaluasi.

**Jangan mengarang angka.** Semua klaim harus dari `results.csv` hasil data asli.

---

## 2. Lokasi semua berkas

### Algoritma inti (folder `src/`)
| Berkas | Fungsi |
|---|---|
| `src/config.py` | SEMUA parameter + preset baseline/usulan/ablasi |
| `src/preprocess.py` | resize 1280x960, grayscale, Gaussian blur, CLAHE |
| `src/registration.py` | SIFT, ratio test, RANSAC homografi, warp, filter area tanah |
| `src/database.py` | database adegan, build latar median, match adegan |
| `src/snap.py` | **snap tepi slot ke garis marka putih** (perbaikan presisi) |
| `src/texture.py` | fitur tekstur/warna + skor kontras (`val_std`) |
| `src/pipeline.py` | rangkaian: registrasi -> snap -> klasifikasi |
| `src/classify.py` | rasio piksel kendaraan (jalur bgsub/pembanding) |
| `src/segment.py` | background subtraction, Otsu, morfologi |
| `src/roi.py` | ROI kotak/poligon, overlay hijau/merah |
| `src/evaluate.py` | evaluasi baseline vs usulan vs ablasi + sensitivitas |
| `src/main.py` | CLI deteksi satu foto |

### Alat bantu (folder `tools/`)
| Berkas | Fungsi |
|---|---|
| `tools/siapkan_data.py` | salin/konversi foto dari `data/MULAI_DI_SINI` ke database |
| `tools/convert_heic.py` | HEIC -> JPG 1280x960 |
| `tools/roi_quick.py` | ROI cepat: 1 kotak -> N slot |
| `tools/roi_editor.py` | editor ROI manual (kotak/poligon) |
| `tools/preview_roi.py` | gambar ROI di atas foto |
| `tools/uji_foto.py` | input folder foto -> overlay + ringkasan CSV |
| `tools/make_synthetic_demo.py` | data sintetis untuk smoke test |
| `tools/align_pair.py` | alat lama penyelaras dua citra |

### Data
| Path | Isi | Di-commit? |
|---|---|---|
| `data/database/<adegan>/refs/*.jpg` | foto kosong per adegan | TIDAK |
| `data/database/<adegan>/scene.json` | metadata adegan | YA |
| `data/database/<adegan>/roi.json` | ROI slot (bingkai kanonik) | YA |
| `data/database/<adegan>/canonical.jpg` | ref pertama (hasil build) | TIDAK |
| `data/database/<adegan>/background.jpg` | median refs (hasil build) | TIDAK |
| `data/database/<adegan>/valid_mask.png` | area valid (hasil build) | TIDAK |
| `data/raw/*.jpg` | foto uji 1280x960 | TIDAK |
| `data/source/*.HEIC` | foto mentah | TIDAK |
| `data/ground_truth/ground_truth.csv` | label manual per slot | YA |
| `data/outputs/` | hasil evaluasi + overlay | TIDAK |

### Hasil terakhir
| Path | Isi |
|---|---|
| `data/outputs/evaluasi_resmi/results.csv` | tabel metrik per versi |
| `data/outputs/evaluasi_resmi/results.md` | tabel + confusion + sensitivitas + gagal |
| `data/outputs/evaluasi_resmi/sensitivity.csv` | sensitivitas ambang |
| `data/outputs/evaluasi_resmi/failures.csv` | daftar salah/ditolak |
| `data/outputs/evaluasi_resmi/per_image.json` | prediksi per citra |
| `data/outputs/evaluasi_resmi/overlays/*.jpg` | **overlay hijau/merah** |
| `data/outputs/uji_snap/*.jpg` | overlay percobaan snap |

---

## 3. Daftar adegan & foto

### Adegan (database)
| Adegan | Slot di ROI | Jumlah refs | Catatan |
|---|---|---|---|
| `gku1_gedung_a` | 5 | 2 | ref: IMG_3242, IMG_3246 |
| `gku1_gedung_b` | 5 | 1 | ref: IMG_3104 |
| `gku1_gedung_c` | 5 | 1 | ref: IMG_3124 (ROI 5 bay sesuai marka; slot hantu ke-6 dibuang) |
| `gku1_pohon_a` | 4 | 1 | ref: IMG_3248 |
| `gku1_pohon_b` | 5 | 1 | ref: IMG_3250 |
| `gku1_pohon_c` | 4 | 1 | ref: IMG_3249 (ROI masih draf) |

### Foto uji (`data/raw/`)
| Foto | Adegan cocok | Di GT? | Hasil terakhir |
|---|---|---|---|
| IMG_3050.jpg | gku1_gedung_a | ya | 3/4 kosong (benar) - 1 mobil |
| IMG_3062.jpg | gku1_gedung_b | ya | 3/5 kosong (benar) |
| IMG_3247.jpg | gku1_gedung_c | ya | 3/5 kosong (benar) |
| IMG_3004.jpg | gku1_pohon_a | ya | 0/4 kosong (benar) |
| IMG_3007.jpg | gku1_pohon_b | ya | 1/5 kosong (benar) - 4 mobil + 1 kosong |
| IMG_3043.jpg | (ditolak) | belum | perlu adegan/foto baru |
| IMG_3023.jpg | (ditolak) | belum | perlu adegan/foto baru |

### Ground truth saat ini (`data/ground_truth/ground_truth.csv`)
```
image,scene,slot_1,slot_2,slot_3,slot_4,slot_5,slot_6
IMG_3050.jpg,gku1_gedung_a,terisi,kosong,kosong,kosong
IMG_3062.jpg,gku1_gedung_b,kosong,kosong,terisi,kosong,terisi,
IMG_3247.jpg,gku1_gedung_c,kosong,kosong,kosong,terisi,terisi
IMG_3004.jpg,gku1_pohon_a,terisi,terisi,terisi,terisi,,
IMG_3007.jpg,gku1_pohon_b,terisi,terisi,terisi,kosong,terisi
```

---

## 4. Cara menjalankan

```powershell
# venv + dependensi
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# tes
python -m pytest -q

# deteksi satu foto
python -m src.main --image data/raw/IMG_3050.jpg --database data/database `
    --out data/outputs/satu.jpg

# semua foto -> overlay
python tools/uji_foto.py --input data/raw --database data/database `
    --out data/outputs/uji_snap

# evaluasi resmi
python -m src.evaluate --database data/database --images data/raw `
    --gt data/ground_truth/ground_truth.csv `
    --out data/outputs/evaluasi_resmi --save-overlays

# build ulang database (setelah ubah refs/ROI)
python -m src.database build --database data/database
```

---

## 5. Alur algoritma (untuk diperbaiki)

1. **Konversi** HEIC -> JPG 1280x960 (`tools/convert_heic.py`).
2. **Build adegan**: refs diselaraskan ke ref pertama (SIFT+homografi),
   lalu median -> `background.jpg`, `valid_mask.png`.
3. **Pilih adegan**: foto uji dicocokkan ke tiap `canonical.jpg`
   (SIFT + ratio test + RANSAC). Adegan dengan inlier terbanyak dipilih.
   Gagal -> ditolak.
4. **Registrasi**: homografi `canonical -> foto uji`. Hanya memakai fitur
   **area tanah** (`ground_feature_frac=0.45`) karena homografi mengasumsikan
   satu bidang datar.
5. **Snap** (`src/snap.py`): tepi kiri/kanan tiap slot digeser ke garis putih
   terdekat (HSV putih + regresi `x=a*y+b`, pencarian lokal 45 px).
6. **Pra-pemrosesan** (`src/preprocess.py`): Gaussian blur + CLAHE diterapkan
   pada intensitas. Pada metode usulan, grayscale hasil pra-proses inilah yang
   dipakai untuk fitur intensitas/tepi; warna tetap dari citra BGR asli.
7. **Klasifikasi** (`src/texture.py`): hitung `val_std` (std intensitas dalam
   slot) + fitur pendukung. Skor kontras dinormalisasi:
   `score = clip((val_std - 0.20) / (0.26 - 0.20), 0, 1)`.
   `score >= texture_threshold (0.35)` -> terisi.
8. **Overlay**: hijau = kosong, merah = terisi.

### Parameter kunci (`src/config.py`)
- `ground_feature_frac = 0.45` (registrasi area tanah)
- `use_snap = True`, `snap_search = 45`, `snap_v_thresh = 195`
- `contrast_low = 0.20`, `contrast_high = 0.26`, `contrast_weight = 1.6`
- `texture_threshold = 0.35` (plateau sensitivitas 0.25-0.40 = 100%)
- Baseline (`BASELINE`) mematikan registrasi, median, blur, CLAHE, morfologi,
  **dan snap** agar benar-benar paling sederhana.

---

## 6. Fokus perbaikan yang disarankan

### A. Presisi ROI (prioritas utama)
1. **Perbaiki akar registrasi**: jangan andalkan SIFT pada paving berulang.
   Opsi:
   - estimasi homografi dari **garis marka** (deteksi garis + vanishing point),
   - atau gunakan `cv2.findHomography` dengan `USAC_MAGSAC`/`RHO` dan validasi
     skala (tolak H yang determinannya menyimpang jauh),
   - atau batasi pencocokan pada ROI tanah + validasi transformasi 4 sudut
     harus berada dalam rentang wajar.
2. **Snap 2D penuh**: snap juga batas atas/bawah slot ke garis horizontal,
   bukan hanya kiri/kanan.
3. **Snap dengan konsistensi**: semua slot berbagi garis pembatas yang sama
   (slot bersebelahan harus memakai garis yang sama), hindari snap per-slot
   yang saling bertentangan.
4. **Validasi**: tolak snap bila garis yang ditemukan membentuk lebar slot
   tidak wajar (<60 px atau >450 px) atau melompat >40 px.

### B. Akurasi klasifikasi
1. Tambah fitur: gradien, edge density di area bawah slot, tekstur LBP.
2. Pertimbangkan klasifikasi per-band (atas/tengah/bawah) lalu agregasi.
3. Kalibrasi ambang dengan lebih banyak foto berlabel.
4. Tangani mobil gelap (val_std rendah) dan paving terang (val_std tinggi).

### C. Data
1. `IMG_3007` sudah dilabeli (5 slot, benar semua). Tambah foto berlabel lain
   agar metrik lebih bermakna (minimal 20-30 foto).
2. Buat adegan untuk `IMG_3043` dan `IMG_3023` (butuh 1-2 foto kosong dari
   sudut itu) atau nyatakan sebagai di luar cakupan.

---

## 7. Jebakan yang pernah terjadi (jangan diulang)

1. **Registrasi memakai gedung** -> ROI bergeser. Perbaikannya filter area
   tanah. Jangan hapus `ground_feature_frac`.
2. **GT salah** -> akurasi turun padahal classifier benar. Selalu verifikasi
   crop per slot sebelum menyalahkan algoritma.
3. **ROI kanonik tidak pas marka** -> semua turunan ikut salah. Cek dulu
   `tools/preview_roi.py` pada `canonical.jpg`.
4. **Ambang tekstur terlalu tinggi/rendah** -> semua kosong atau semua terisi.
   Lihat `sensitivity.csv`.
5. **ROI dibagi grid rata tanpa ikut marka** -> muncul "slot hantu" di celah
   antar mobil (kasus `gku1_gedung_c` yang dulu 6 slot padahal 5 bay). Selalu
   cocokkan jumlah & tepi slot dengan marka asli di `canonical.jpg`.
6. **Jangan meng-commit foto mentah/HEIC** (sudah di-.gitignore).

---

## 8. Hasil evaluasi terakhir (data asli, 5 foto / 23 slot)

| Versi | Akurasi | F1 makro | TP | FP | FN | TN |
|---|---|---|---|---|---|---|
| baseline | 86.96% | 86.00% | 13 | 3 | 0 | 7 |
| usulan | 100.00% | 100.00% | 13 | 0 | 0 | 10 |
| pembanding_bgsub | 60.87% | 58.01% | 4 | 0 | 9 | 10 |
| pembanding_bgsub_tanpa_median | 65.22% | 63.49% | 5 | 0 | 8 | 10 |
| ablasi_tanpa_registrasi | 91.30% | 90.87% | 13 | 2 | 0 | 8 |
| ablasi_tanpa_tepi | 100.00% | 100.00% | 13 | 0 | 0 | 10 |
| ablasi_tanpa_warna | 100.00% | 100.00% | 13 | 0 | 0 | 10 |
| ablasi_tanpa_clahe | 100.00% | 100.00% | 13 | 0 | 0 | 10 |
| ablasi_tanpa_blur | 78.26% | 75.27% | 13 | 5 | 0 | 5 |

Catatan: kini **5 foto / 23 slot**. `IMG_3050` (gku1_gedung_a) = 4 bay (mobil
putih + 3 kosong); sebelumnya 5 slot karena bay mobil kepecah jadi 2.
`IMG_3007` (gku1_pohon_b) = 5 bay sesuai marka: Xpander, Daihatsu, silver,
**kosong**, olive (mobil olive di ujung kanan ikut dihitung walau terpotong;
4 mobil + 1 kosong). Ambang `texture_threshold = 0.35` (plateau 0.25-0.40 =
100%; mulai 0.45 FN pada slot skor ~0.42). Angka 100% ini pada sampel kecil dan
**belum** mencerminkan generalisasi. Overlay tetap perlu diaudit visual per
foto. Baseline mematikan snap; ablasi kini bermakna (tanpa registrasi 91.30%,
tanpa blur 78.26%). Baris `pembanding_bgsub_tanpa_median` adalah **pembanding**
(bgsub tanpa median), bukan ablasi metode usulan -- metode tekstur tidak
memakai median.

---

## 9. Checklist verifikasi untuk agent berikutnya

- [ ] `python -m pytest -q` lulus.
- [ ] `python -m src.database list` menampilkan 6 adegan.
- [ ] `python tools/preview_roi.py` untuk tiap adegan: ROI pas marka.
- [ ] `python tools/uji_foto.py` menghasilkan overlay untuk 5 foto.
- [ ] Bandingkan overlay dengan foto asli: kotak harus di antara garis putih.
- [ ] `python -m src.evaluate ...` menghasilkan `results.csv/md`.
- [ ] Jangan mengubah GT tanpa verifikasi crop.
