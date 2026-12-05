# Web Hasil Deteksi (Statis)

Situs statis untuk menampilkan **5 foto uji** beserta **overlay hasil deteksi**.
Ada input upload: pengunjung mengunggah foto mentah, lalu situs mencocokkannya
ke salah satu dari 5 foto uji dan menampilkan overlay yang sudah dihitung.
Tidak butuh backend/server: semua berupa file statis, jadi bisa diakses siapa
saja lewat hosting gratis.

## Isi folder

```
web/
  index.html              # halaman starter (boleh diganti total oleh teman UI/UX)
  data/manifest.json      # kontrak data (sumber kebenaran)
  data/manifest.js        # manifest.json dibungkus window.MANIFEST (agar bisa dibuka via file://)
  assets/raw/             # 5 foto mentah (input)
  assets/overlays/        # 5 overlay hasil deteksi (output)
  assets/raw.zip          # arsip 5 foto mentah untuk diunduh
```

## Tampilan

Ada dua tab:

- **Deteksi** (default): berisi input upload. Hasil baru muncul setelah ada foto
  yang di-upload atau dipilih. Sebelum itu tampil status kosong.
- **Galeri**: daftar 5 foto uji dalam grid terpisah. Klik salah satu untuk
  melihat hasilnya di tab Deteksi.

## Lihat langsung

- Buka `web/index.html` (klik dua kali) — langsung jalan.
- Atau dari folder `web/`: `python -m http.server 8080` lalu buka
  <http://localhost:8080>.

## Kontrak data (`data/manifest.json`)

```json
{
  "photos": [
    {
      "id": "IMG_3050",
      "raw": "assets/raw/IMG_3050.jpg",
      "overlay": "assets/overlays/IMG_3050_overlay.jpg",
      "scene": "gku1_gedung_a",
      "total": 4,
      "free": 3,
      "occupied": 1,
      "slots": [{ "name": "slot_1", "status": "terisi", "score": 0.7988 }]
    }
  ]
}
```

Teman UI/UX cukup membaca `manifest.json` ini, lalu membuat tampilan sendiri
(boleh pakai React/Vue/HTML apa pun). `index.html` hanya contoh baseline yang
memakai `manifest.js`.

## Unduh foto mentah

- Tombol **"Unduh semua mentah (.zip)"** di bagian atas untuk mengunduh kelima
  foto mentah sekaligus (`assets/raw.zip`).
- Tautan **"Unduh <id>.jpg"** di panel hasil untuk mengunduh foto mentah yang
  sedang ditampilkan.

Pengunjung bisa mengunduh foto mentah, lalu meng-upload-nya lagi untuk mencoba
alur input → output.

## Cara kerja input upload

1. Pengunjung klik **Upload foto mentah** lalu memilih foto.
2. Situs mencocokkan foto itu ke 5 foto uji:
   - berdasarkan **nama file** (`IMG_3050.jpg` dst.), atau
   - berdasarkan **kemiripan gambar** (perceptual hash di browser), untuk file
     yang sudah di-rename/re-encode.
3. Kalau cocok, tampil overlay + ringkasan slot foto tersebut.
4. Kalau bukan salah satu dari 5 foto uji, muncul pesan "Foto tidak dikenali".

Karena tanpa backend, situs **tidak** melakukan deteksi baru; ia hanya
menampilkan hasil yang sudah dihitung untuk 5 foto uji. Untuk deteksi foto baru
sembarang, diperlukan backend.

Catatan: pencocokan via kemiripan gambar paling andal saat situs diakses lewat
HTTP (bukan `file://`), karena canvas bisa membaca gambar. Lewat `file://`,
pencocokan tetap jalan lewat nama file.

## Hosting agar bisa diakses siapa saja

1. **Netlify Drop** (paling simpel, tanpa setup repo): buka
   <https://app.netlify.com/drop>, seret folder `web/` ke halaman itu, dapat URL
   publik.
2. **Vercel**: import repo, set Output Directory = `web`.
3. **GitHub Pages** (sudah disiapkan): di
   `Settings > Pages > Build and deployment > Source`, pilih
   **Deploy from a branch**, Branch **gh-pages**, folder **/ (root)**, lalu
   **Save**. Tiap push ke `web/` otomatis disalin ke branch `gh-pages`.
   URL: <https://chesyamd.github.io/Deteksi-ParkirMobil-GKU1-ITERA/>.

## Kalau overlay diperbarui

Salin ulang foto mentah dan overlay terbaru dari `data/raw/` dan
`data/outputs/evaluasi_resmi/overlays/` ke `web/assets/`, lalu perbarui
`data/manifest.json` dan `data/manifest.js`. Minta bantuan bila perlu.

## Catatan privasi

Foto mentah memperlihatkan plat nomor kendaraan. Karena situs akan publik,
pastikan sudah boleh dipublikasikan atau blur platnya lebih dulu.
