# Hasil Evaluasi (level slot)

## Data

- Database adegan: `data/database` (6 adegan)
- Citra uji: `data/raw` (5 citra ber-GT)
- Ground truth: `data/ground_truth/ground_truth.csv`

## Tabel baseline vs usulan vs ablasi

| Versi | Akurasi | Precision (makro) | Recall (makro) | F1 (makro) | TP | FP | FN | TN | Ditolak |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 87.50% | 91.18% | 85.00% | 86.34% | 14 | 3 | 0 | 7 | 0 |
| usulan | 100.00% | 100.00% | 100.00% | 100.00% | 14 | 0 | 0 | 10 | 0 |
| pembanding_bgsub | 58.33% | 75.00% | 64.29% | 55.56% | 4 | 0 | 10 | 10 | 0 |
| pembanding_bgsub_tanpa_median | 62.50% | 76.32% | 67.86% | 60.80% | 5 | 0 | 9 | 10 | 0 |
| ablasi_tanpa_registrasi | 91.67% | 93.75% | 90.00% | 91.11% | 14 | 2 | 0 | 8 | 0 |
| ablasi_tanpa_tepi | 100.00% | 100.00% | 100.00% | 100.00% | 14 | 0 | 0 | 10 | 0 |
| ablasi_tanpa_warna | 100.00% | 100.00% | 100.00% | 100.00% | 14 | 0 | 0 | 10 | 0 |
| ablasi_tanpa_clahe | 100.00% | 100.00% | 100.00% | 100.00% | 14 | 0 | 0 | 10 | 0 |
| ablasi_tanpa_blur | 79.17% | 86.84% | 75.00% | 75.76% | 14 | 5 | 0 | 5 | 0 |

Confusion matrix (positif = terisi):

- **baseline**: TP=14, FP=3, FN=0, TN=7, ditolak=0
- **usulan**: TP=14, FP=0, FN=0, TN=10, ditolak=0
- **pembanding_bgsub**: TP=4, FP=0, FN=10, TN=10, ditolak=0
- **pembanding_bgsub_tanpa_median**: TP=5, FP=0, FN=9, TN=10, ditolak=0
- **ablasi_tanpa_registrasi**: TP=14, FP=2, FN=0, TN=8, ditolak=0
- **ablasi_tanpa_tepi**: TP=14, FP=0, FN=0, TN=10, ditolak=0
- **ablasi_tanpa_warna**: TP=14, FP=0, FN=0, TN=10, ditolak=0
- **ablasi_tanpa_clahe**: TP=14, FP=0, FN=0, TN=10, ditolak=0
- **ablasi_tanpa_blur**: TP=14, FP=5, FN=0, TN=5, ditolak=0

## Sensitivitas ambang (metode usulan)

| Ambang skor/rasio | Akurasi | Precision (makro) | Recall (makro) | F1 (makro) |
|---|---|---|---|---|
| 0.10 | 95.83% | 96.67% | 95.00% | 95.64% |
| 0.15 | 95.83% | 96.67% | 95.00% | 95.64% |
| 0.20 | 95.83% | 96.67% | 95.00% | 95.64% |
| 0.25 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.30 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.35 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.40 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.45 | 95.83% | 95.45% | 96.43% | 95.77% |
| 0.50 | 95.83% | 95.45% | 96.43% | 95.77% |
| 0.55 | 91.67% | 91.67% | 92.86% | 91.61% |
| 0.60 | 91.67% | 91.67% | 92.86% | 91.61% |
| 0.65 | 91.67% | 91.67% | 92.86% | 91.61% |
| 0.70 | 91.67% | 91.67% | 92.86% | 91.61% |

## Rekognisi adegan

- Citra ber-GT adegan: 5
- Cocok benar: 5 (100.00%)
- Ditolak: 0
- Salah adegan: 0


## Kasus gagal (metode usulan)

Tidak ada kasus gagal pada data ini.
