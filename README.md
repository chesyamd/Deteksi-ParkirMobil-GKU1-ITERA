# Deteksi Ketersediaan Slot Parkir Mobil GKU 1 ITERA

Tugas Besar Pengolahan Citra Digital - Kelompok **KASKOS**, Kelas RB
(IF25-40410), Program Studi Teknik Informatika, Institut Teknologi Sumatera.

Pipeline utama (**metode usulan, tanpa latar**):
**pencocokan adegan & registrasi area tanah (SIFT + ratio test + RANSAC
homografi) -> snap tepi slot ke garis marka putih -> pra-pemrosesan intensitas
(blur + CLAHE) -> klasifikasi berbasis kontras intensitas/tepi/warna di dalam
slot** -> status tiap slot (`kosong`/`terisi`), jumlah slot tersedia, masker,
dan overlay hijau/merah.

Pipeline pembanding (**background subtraction**): pencocokan adegan ->
registrasi latar median -> blur + CLAHE -> selisih latar -> thresholding Otsu ->
morfologi opening/closing -> rasio piksel per ROI. Jalur ini dipertahankan
untuk perbandingan dan analisis ablasi.

Foto lapangan diambil **handheld** dengan ponsel (HEIC, 4032x3024, 4:3) dari
berbagai sudut pandang, sehingga foto kosong dan foto uji tidak selalu sejajar.
Karena itu:
- setiap sudut pandang disimpan sebagai satu **adegan** di database masing-masing;
- registrasi memakai fitur **area tanah** (`ground_feature_frac = 0.45`) agar
  homografi tidak tergeser oleh bidang gedung;
- setelah ROI dipindahkan dengan homografi, tepi kiri/kanan tiap slot
  diselaraskan ke garis marka putih (`src/snap.py`);
- metode usulan **tidak membutuhkan foto kosong** saat mengklasifikasikan isi
  slot (hanya untuk memindahkan ROI);
- background subtraction tetap disediakan sebagai pembanding dan melemah ketika
  latar tidak sejajar atau kondisi pencahayaan berubah.

---

## Struktur repo

```text
src/
    config.py              # SEMUA parameter + preset baseline/usulan/pembanding/ablasi
    preprocess.py          # resize (1280x960), grayscale, Gaussian blur, CLAHE
    registration.py        # SIFT + homografi RANSAC, filter area tanah, transformasi ROI
    database.py            # database adegan, build latar median, pencocokan adegan
    snap.py                # snap tepi kiri/kanan slot ke garis marka putih (HSV + regresi)
    segment.py             # background subtraction, Otsu, morfologi
    classify.py            # rasio piksel kendaraan (mode bgsub) -> kosong/terisi
    texture.py             # klasifikasi tanpa latar: skor kontras (val_std), tepi, warna
    roi.py                 # ROI kotak/poligon + overlay hijau/merah
    pipeline.py            # rangkaian tahap (detect, detect_scene, detect_photo)
    evaluate.py            # evaluasi baseline vs usulan vs pembanding vs ablasi
    main.py                # deteksi satu foto (CLI)
web/                       # web sistem statis untuk GitHub Pages (lihat web/README.md)
    index.html             # antarmuka web (tab Deteksi & Galeri)
    README.md              # dokumentasi struktur, manifest, dan hosting web statis
    data/
        manifest.json      # kontrak data hasil deteksi 5 foto uji
        manifest.js        # pembungkus window.MANIFEST agar jalan via file://
    assets/
        raw/               # 5 foto mentah uji
        overlays/          # 5 gambar overlay hasil deteksi
        raw.zip            # arsip unduhan semua foto mentah
app/
    streamlit_app.py       # aplikasi demo interaktif Streamlit (backend Python/OpenCV)
    README.md              # catatan aplikasi demo
tools/
    siapkan_data.py        # siapkan foto dari data/MULAI_DI_SINI & build database
    convert_heic.py        # konversi HEIC/foto ke JPG 1280x960
    roi_quick.py           # buat ROI cepat (1 kotak dibagi N slot)
    roi_editor.py          # editor ROI manual (kotak/poligon)
    preview_roi.py         # pratinjau ROI di atas foto kanonik
    uji_foto.py            # uji satu folder foto -> overlay + ringkasan.csv
    make_synthetic_demo.py # generator data sintetis untuk smoke test
    align_pair.py          # alat bantu penyelarasan dua citra
tests/                     # unit test (pytest)
docs/                      # outline laporan, protokol, handover, bacaan, todo
data/
    MULAI_DI_SINI/         # folder ramah-pengguna untuk menaruh foto kosong & uji
    database/              # 6 adegan (scene.json & roi.json di-commit; refs tidak)
    ground_truth/          # ground_truth.csv & template label manual
    outputs/
        evaluasi_resmi/    # hasil evaluasi resmi terbaru (di-commit)
    raw/ & source/         # foto uji 1280x960 & foto mentah (tidak di-commit)
sandbox/                   # data SINTETIS untuk smoke test (tidak di-commit)
.github/
    workflows/
        ci.yml             # CI otomatis (pytest + smoke test sintetis)
        deploy-web.yml     # auto-deploy folder web/ ke branch gh-pages (GitHub Pages)
    CODEOWNERS
    ISSUE_TEMPLATE/
    PULL_REQUEST_TEMPLATE.md
requirements.txt
requirements-app.txt
requirements-tools.txt
```

## Instalasi (reproduksi)

Python 3.11+ (diuji pada Python 3.12). Disarankan memakai virtual environment.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Opsional:
- `pip install -r requirements-app.txt` untuk menjalankan aplikasi Streamlit.
- `pip install -r requirements-tools.txt` untuk konversi HEIC cepat
  (`pillow-heif`); tanpa paket ini, `tools/convert_heic.py` memakai ImageMagick.

Untuk memverifikasi instalasi dan kode inti:

```bash
python -m pytest -q
```

## Menjalankan

### 1) Smoke test data sintetis (BUKAN data laporan)

```bash
python tools/make_synthetic_demo.py
python -m src.database build --database sandbox/database
python -m src.evaluate --database sandbox/database --images sandbox/raw \
    --gt sandbox/ground_truth.csv --out sandbox/outputs --save-overlays
```

> Angka dari `sandbox/` hanya untuk memastikan kode berjalan. **Jangan
> dimasukkan ke laporan sebagai hasil penelitian.**

### 2) Data asli (setelah foto tersedia)

```bash
python tools/siapkan_data.py
```

Skrip ini otomatis mengonversi HEIC/JPG/PNG ke JPG `1280x960`, menyalin foto
ke `data/database/<id_adegan>/refs/` dan `data/raw/`, lalu menjalankan build
database.

**Opsi B — jalur manual per tahap:**

```bash
# 1. Konversi HEIC -> JPG 1280x960
python tools/convert_heic.py --input data/source --out data/source/jpg

# 2. Setelah data/database/<id_adegan>/refs/ terisi, build database:
python -m src.database build --database data/database
python -m src.database list --database data/database

# 3. (Jika perlu ubah ROI) tandai/pratinjau ROI pada canonical.jpg
python tools/roi_editor.py data/database/<id_adegan>/canonical.jpg \
    --shape polygon --out data/database/<id_adegan>/roi.json
python tools/preview_roi.py --image data/database/<id_adegan>/canonical.jpg \
    --roi data/database/<id_adegan>/roi.json --out data/outputs/roi_preview.jpg

# 4. Build ulang setelah ROI diperbarui
python -m src.database build --database data/database
```

**Uji folder foto & evaluasi resmi:**

```bash
# Uji semua foto di folder -> overlay + masker + ringkasan.csv
python tools/uji_foto.py --input data/raw --database data/database \
    --out data/outputs/uji_snap

# Evaluasi lengkap vs ground_truth.csv
python -m src.evaluate --database data/database --images data/raw \
    --gt data/ground_truth/ground_truth.csv \
    --out data/outputs/evaluasi_resmi --save-overlays
```

### 3) Deteksi satu foto (CLI)

```bash
python -m src.main --image data/raw/IMG_3050.jpg --database data/database \
    --version usulan --out data/outputs/IMG_3050_overlay.jpg
```

### 4) Web sistem (GitHub Pages, folder `web/`)

Web sistem berbasis situs statis berada di folder `web/` (lihat
[web/README.md](web/README.md)) dan tidak membutuhkan backend Python untuk
dijalankan.

- **Akses langsung lewat GitHub Pages:**
  <https://chesyamd.github.io/Deteksi-ParkirMobil-GKU1-ITERA/>
  Setiap perubahan pada `web/**` di branch `main` otomatis dideploy ke branch
  `gh-pages` melalui workflow
  [.github/workflows/deploy-web.yml](.github/workflows/deploy-web.yml).
- **Menjalankan secara lokal lewat server HTTP (disarankan):**

  ```bash
  cd web
  python -m http.server 8080
  ```

  Lalu buka <http://localhost:8080> di browser.
- **Membuka langsung tanpa server:** klik dua kali `web/index.html` (memakai
  `web/data/manifest.js`). Catatan: pencocokan foto berdasarkan kemiripan gambar
  (canvas/perceptual hash) berjalan paling andal lewat HTTP; lewat `file://`,
  pencocokan berjalan melalui nama berkas.

**Fitur web sistem:**
- Tab **Deteksi**: unggah foto mentah (bisa diunduh dari tombol **"Unduh semua
  mentah (.zip)"** / `web/assets/raw.zip` atau per foto), lalu sistem mencocokkan
  foto ke 5 foto uji pada `web/data/manifest.json` dan menampilkan overlay serta
  status tiap slot.
- Tab **Galeri**: menampilkan daftar 5 foto uji beserta pratinjau cepat.
- Karena bersifat statis tanpa backend, situs ini menampilkan hasil prahitung
  untuk 5 foto uji; untuk memproses foto baru sembarang secara real-time,
  gunakan CLI (`src.main`) atau aplikasi Streamlit di bawah.

### 5) Aplikasi demo interaktif (Streamlit)

Jika ingin menjalankan deteksi secara dinamis pada foto baru melalui antarmuka
web lokal dengan backend Python/OpenCV:

```bash
pip install -r requirements.txt -r requirements-app.txt
streamlit run app/streamlit_app.py
```

Aplikasi menampilkan adegan terpilih, jumlah slot tersedia, masker, tabel skor
per slot, dan overlay hijau (`kosong`) / merah (`terisi`). Foto yang tidak
cocok ke adegan mana pun ditolak dengan alasan penolakan agar pengguna menambah
foto latar baru untuk sudut tersebut.

## Adegan di database (`data/database/`)

Saat ini terdapat 6 definisi adegan yang sudah memiliki `scene.json` dan
`roi.json`:

| Adegan | Jumlah slot di ROI | Catatan |
|---|---|---|
| `gku1_gedung_a` | 4 | ROI 4 bay sesuai marka |
| `gku1_gedung_b` | 5 | ROI mengikuti marka |
| `gku1_gedung_c` | 5 | ROI 5 bay sesuai marka |
| `gku1_pohon_a` | 4 | ROI mengikuti marka |
| `gku1_pohon_b` | 5 | ROI 5 bay sesuai marka |
| `gku1_pohon_c` | 4 | ROI masih draf (belum ada foto uji ber-GT) |

## Konsep pengolahan citra yang dipakai

| Tahap | Konsep | Berkas |
|---|---|---|
| 0. Pencocokan adegan | SIFT + rasio Lowe + RANSAC (filter area tanah `ground_feature_frac=0.45`), inlier terbanyak | `registration.py`, `database.py` |
| 0. Registrasi | Homografi, `warpPerspective`, transformasi koordinat ROI | `registration.py` |
| 0. Snap tepi slot | Segmentasi marka putih HSV + regresi linear `x = a*y + b` pada jendela lokal | `snap.py` |
| 1. Pra-pemrosesan | Resize 4:3 (`1280x960`), grayscale, Gaussian blur (`5x5`), CLAHE | `preprocess.py` |
| 2. Klasifikasi tanpa latar (usulan) | Skor kontras intensitas (`val_std`) + fitur pendukung tepi Canny & warna HSV | `texture.py` |
| 3. Segmentasi pembanding | Background subtraction terhadap latar median banyak `refs` | `segment.py`, `database.py` |
| 4. Binerisasi pembanding | Thresholding Otsu | `segment.py` |
| 5. Pembersihan pembanding | Morfologi opening + closing | `segment.py` |
| 6. Klasifikasi pembanding | Rasio piksel kendaraan dalam ROI kotak/poligon | `classify.py`, `roi.py` |

## Versi percobaan (`src/config.py`)

| Nama | Isi |
|---|---|
| `baseline` | Background subtraction satu frame, tanpa registrasi, median, blur, CLAHE, morfologi, maupun snap |
| `usulan` | Registrasi ROI area tanah + snap marka + blur/CLAHE + klasifikasi kontras/tepi/warna (`texture_threshold=0.35`) |
| `pembanding_bgsub` | Background subtraction penuh (registrasi + median + blur + CLAHE + morfologi + snap) |
| `pembanding_bgsub_tanpa_median` | Background subtraction penuh tanpa median latar (memakai satu frame kanonik) |
| `ablasi_tanpa_registrasi` | Metode usulan tanpa penyelarasan homografi ROI |
| `ablasi_tanpa_tepi` | Metode usulan tanpa fitur tepi Canny |
| `ablasi_tanpa_warna` | Metode usulan tanpa fitur warna HSV |
| `ablasi_tanpa_clahe` | Metode usulan tanpa CLAHE |
| `ablasi_tanpa_blur` | Metode usulan tanpa Gaussian blur |

Semua parameter terpusat di `Params` (`src/config.py`). Menambah variasi
percobaan baru cukup dengan menambahkan preset pada `VERSIONS`.

## Keluaran & hasil evaluasi resmi

`python -m src.evaluate` menghasilkan berkas berikut pada folder `--out`:

- `results.csv` — metrik per versi: akurasi, precision/recall/F1 (biner & makro),
  TP/FP/FN/TN, jumlah slot, jumlah citra, jumlah diterima/ditolak.
- `results.md` — tabel perbandingan, confusion matrix, sensitivitas ambang,
  rekognisi adegan, dan daftar kasus gagal.
- `sensitivity.csv` — sapuan ambang `0.10`–`0.70` untuk metode usulan.
- `failures.csv` — slot salah klasifikasi dan foto yang ditolak.
- `per_image.json` — rincian prediksi per citra untuk setiap versi.
- `overlays/` — gambar overlay metode usulan (bila `--save-overlays` aktif).

Metrik dihitung pada **level slot**. Foto yang tidak cocok ke adegan mana pun
ditolak dan dicatat, bukan ditebak.

Hasil evaluasi resmi terbaru pada data asli tersimpan di
[data/outputs/evaluasi_resmi/results.md](data/outputs/evaluasi_resmi/results.md)
(**6 adegan, 5 foto berlabel / 23 slot** di `data/ground_truth/ground_truth.csv`):

| Versi | Akurasi | F1 makro | TP | FP | FN | TN |
|---|---|---|---|---|---|---|
| `baseline` | 86.96% | 86.00% | 13 | 3 | 0 | 7 |
| `usulan` | 100.00% | 100.00% | 13 | 0 | 0 | 10 |
| `pembanding_bgsub` | 60.87% | 58.01% | 4 | 0 | 9 | 10 |
| `pembanding_bgsub_tanpa_median` | 65.22% | 63.49% | 5 | 0 | 8 | 10 |
| `ablasi_tanpa_registrasi` | 91.30% | 90.87% | 13 | 2 | 0 | 8 |
| `ablasi_tanpa_tepi` | 100.00% | 100.00% | 13 | 0 | 0 | 10 |
| `ablasi_tanpa_warna` | 100.00% | 100.00% | 13 | 0 | 0 | 10 |
| `ablasi_tanpa_clahe` | 100.00% | 100.00% | 13 | 0 | 0 | 10 |
| `ablasi_tanpa_blur` | 78.26% | 75.27% | 13 | 5 | 0 | 5 |

**Catatan & keterbatasan saat ini** (lihat [docs/HANDOVER.md](docs/HANDOVER.md)):
- Sampel berlabel masih kecil (**5 foto / 23 slot**), sehingga capaian 100% pada
  data uji saat ini **belum** mencerminkan generalisasi ke kondisi lapangan lebih
  luas.
- Plateau sensitivitas ambang skor tekstur berada pada `0.25–0.40` (100%);
  nilai `0.35` dipilih di tengah plateau agar mobil warna terang dengan kontras
  lebih rendah tetap terdeteksi. Mulai `0.45` muncul false negative (skor ~0.42).
- Dua foto uji tambahan (`IMG_3043` dan `IMG_3023`) belum memiliki adegan yang
  cocok di database sehingga ditolak oleh sistem.
- Registrasi SIFT pada tekstur paving berulang masih dapat meleset skalanya dan
  saat ini dimitigasi oleh `src/snap.py` (penyelarasan tepi kiri/kanan slot).

## Data & privasi

- Foto mentah besar (`data/source/`, HEIC/4032x3024) dan foto kerja `1280x960`
  (`data/raw/`, `data/database/*/refs/`, `data/MULAI_DI_SINI/*/*`) **tidak
  di-commit** (lihat `.gitignore`); bagikan melalui Google Drive tim.
- Yang di-commit: `scene.json`, `roi.json`, `ground_truth.csv`, hasil evaluasi
  resmi di `data/outputs/evaluasi_resmi/`, aset demo web statis di `web/`,
  templat, kode, tes, dan dokumen.
- Data sintetis ada di `sandbox/` dan tidak di-commit.

## Tim

| Peran | Nama (NIM) |
|---|---|
| Project Lead + Evaluation & QA Analyst | Chesya Margaretha Deto (124140098) |
| Data Engineer & Annotator | Jelita Ayu Resito Siregar (124140056) |
| Computer Vision Engineer | Kezia Adelina Tamba (124140046) |
| Application Engineer | Ribka Deuina Manik (124140014) |

Dosen pengampu: Mohamad Idris, S.Si., M.Sc.
