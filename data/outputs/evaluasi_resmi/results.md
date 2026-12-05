# Hasil Evaluasi (level slot)

## Data

- Database adegan: `data/database` (6 adegan)
- Citra uji: `data/raw` (5 citra ber-GT)
- Ground truth: `data/ground_truth/ground_truth.csv`

## Tabel baseline vs usulan vs ablasi

| Versi | Akurasi | Precision (makro) | Recall (makro) | F1 (makro) | TP | FP | FN | TN | Ditolak |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 86.96% | 90.62% | 85.00% | 86.00% | 13 | 3 | 0 | 7 | 0 |
| usulan | 100.00% | 100.00% | 100.00% | 100.00% | 13 | 0 | 0 | 10 | 0 |
| pembanding_bgsub | 60.87% | 76.32% | 65.38% | 58.01% | 4 | 0 | 9 | 10 | 0 |
| pembanding_bgsub_tanpa_median | 65.22% | 77.78% | 69.23% | 63.49% | 5 | 0 | 8 | 10 | 0 |
| ablasi_tanpa_registrasi | 91.30% | 93.33% | 90.00% | 90.87% | 13 | 2 | 0 | 8 | 0 |
| ablasi_tanpa_tepi | 100.00% | 100.00% | 100.00% | 100.00% | 13 | 0 | 0 | 10 | 0 |
| ablasi_tanpa_warna | 100.00% | 100.00% | 100.00% | 100.00% | 13 | 0 | 0 | 10 | 0 |
| ablasi_tanpa_clahe | 100.00% | 100.00% | 100.00% | 100.00% | 13 | 0 | 0 | 10 | 0 |
| ablasi_tanpa_blur | 78.26% | 86.11% | 75.00% | 75.27% | 13 | 5 | 0 | 5 | 0 |

Confusion matrix (positif = terisi):

- **baseline**: TP=13, FP=3, FN=0, TN=7, ditolak=0
- **usulan**: TP=13, FP=0, FN=0, TN=10, ditolak=0
- **pembanding_bgsub**: TP=4, FP=0, FN=9, TN=10, ditolak=0
- **pembanding_bgsub_tanpa_median**: TP=5, FP=0, FN=8, TN=10, ditolak=0
- **ablasi_tanpa_registrasi**: TP=13, FP=2, FN=0, TN=8, ditolak=0
- **ablasi_tanpa_tepi**: TP=13, FP=0, FN=0, TN=10, ditolak=0
- **ablasi_tanpa_warna**: TP=13, FP=0, FN=0, TN=10, ditolak=0
- **ablasi_tanpa_clahe**: TP=13, FP=0, FN=0, TN=10, ditolak=0
- **ablasi_tanpa_blur**: TP=13, FP=5, FN=0, TN=5, ditolak=0

## Sensitivitas ambang (metode usulan)

| Ambang skor/rasio | Akurasi | Precision (makro) | Recall (makro) | F1 (makro) |
|---|---|---|---|---|
| 0.10 | 95.65% | 96.43% | 95.00% | 95.52% |
| 0.15 | 95.65% | 96.43% | 95.00% | 95.52% |
| 0.20 | 95.65% | 96.43% | 95.00% | 95.52% |
| 0.25 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.30 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.35 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.40 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.45 | 95.65% | 95.45% | 96.15% | 95.62% |
| 0.50 | 95.65% | 95.45% | 96.15% | 95.62% |
| 0.55 | 91.30% | 91.67% | 92.31% | 91.29% |
| 0.60 | 91.30% | 91.67% | 92.31% | 91.29% |
| 0.65 | 91.30% | 91.67% | 92.31% | 91.29% |
| 0.70 | 91.30% | 91.67% | 92.31% | 91.29% |

## Rekognisi adegan

- Citra ber-GT adegan: 5
- Cocok benar: 5 (100.00%)
- Ditolak: 0
- Salah adegan: 0


## Kasus gagal (metode usulan)

Tidak ada kasus gagal pada data ini.
