# TARUH FOTO DI SINI

Folder ini dibuat supaya kamu tidak perlu mengatur folder teknis. Cukup taruh
foto ke subfolder yang sesuai, lalu jalankan **satu perintah**.

## Isi folder

```
data/MULAI_DI_SINI/
    adegan_1_kosong/     <- foto parkiran KOSONG (tanpa mobil) dari sudut 1
    adegan_2_kosong/     <- (opsional) foto kosong dari sudut 2
    foto_uji/            <- foto parkiran yang ADA MOBILNYA (boleh banyak)
```

## Arti "foto kosong" dan "foto uji"

- **Foto kosong** = foto area parkir yang **tidak ada mobil** di slot yang mau
  dideteksi. Ini dipakai sebagai latar. Ambil **7-20 foto** dari sudut yang
  sama, badan digeser sedikit-sedikit (bukan pindah jauh).
- **Foto uji** = foto parkiran yang **ada mobilnya**. Ini yang nanti dicek
  slot mana kosong/terisi.

> Satu folder `adegan_X_kosong` = satu sudut pandang kamera. Kalau foto kosong
> diambil dari sudut berbeda, buat folder baru, misal `adegan_2_kosong`.

## Cara pakai (3 langkah)

1. **Taruh foto** ke folder yang sesuai. Boleh format HEIC, JPG, atau PNG.
   - Foto kosong -> `adegan_1_kosong/`
   - Foto ada mobil -> `foto_uji/`
2. Buka terminal di folder repo, lalu jalankan:

   ```powershell
   python tools/siapkan_data.py
   ```

   Perintah ini otomatis:
   - mengubah HEIC -> JPG 1280x960,
   - menyalin foto kosong ke database adegan,
   - menyalin foto uji ke `data/raw/`,
   - membuat `scene.json` sederhana.

3. Ikuti petunjuk yang muncul di terminal. Biasanya lanjut dengan:

   ```powershell
   python -m src.database build
   ```

   lalu menandai slot parkir dengan editor ROI (perintahnya akan ditampilkan).

## Kalau mau mengganti foto

- Ganti isi folder `adegan_1_kosong/` atau `foto_uji/`, lalu jalankan lagi
  `python tools/siapkan_data.py --clean`.
- `--clean` menghapus hasil salinan lama dulu supaya tidak dobel.

## Nama folder = nama adegan

Nama folder `adegan_1_kosong` akan menjadi id adegan. Kamu boleh mengganti
namanya menjadi lebih jelas, misalnya `gku1_timur_kosong` atau
`gku1_pagi_timur`. Huruf kecil dan tanpa spasi lebih aman.
