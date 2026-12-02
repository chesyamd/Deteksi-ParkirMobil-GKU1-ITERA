# Hasil Evaluasi (level slot)

## Data

- Database adegan: `data/database` (6 adegan)
- Citra uji: `data/raw` (5 citra ber-GT)
- Ground truth: `data/ground_truth/ground_truth.csv`

## Tabel baseline vs usulan vs ablasi

| Versi | Akurasi | Precision (makro) | Recall (makro) | F1 (makro) | TP | FP | FN | TN | Ditolak |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 83.33% | 84.44% | 82.52% | 82.86% | 12 | 3 | 1 | 8 | 0 |
| usulan | 100.00% | 100.00% | 100.00% | 100.00% | 13 | 0 | 0 | 11 | 0 |
| pembanding_bgsub | 62.50% | 77.50% | 65.38% | 59.01% | 4 | 0 | 9 | 11 | 0 |
| pembanding_bgsub_tanpa_median | 66.67% | 78.95% | 69.23% | 64.44% | 5 | 0 | 8 | 11 | 0 |
| ablasi_tanpa_registrasi | 83.33% | 88.24% | 81.82% | 82.22% | 13 | 4 | 0 | 7 | 0 |
| ablasi_tanpa_tepi | 100.00% | 100.00% | 100.00% | 100.00% | 13 | 0 | 0 | 11 | 0 |
| ablasi_tanpa_warna | 100.00% | 100.00% | 100.00% | 100.00% | 13 | 0 | 0 | 11 | 0 |
| ablasi_tanpa_clahe | 100.00% | 100.00% | 100.00% | 100.00% | 13 | 0 | 0 | 11 | 0 |
| ablasi_tanpa_blur | 79.17% | 86.11% | 77.27% | 77.23% | 13 | 5 | 0 | 6 | 0 |

Confusion matrix (positif = terisi):

- **baseline**: TP=12, FP=3, FN=1, TN=8, ditolak=0
- **usulan**: TP=13, FP=0, FN=0, TN=11, ditolak=0
- **pembanding_bgsub**: TP=4, FP=0, FN=9, TN=11, ditolak=0
- **pembanding_bgsub_tanpa_median**: TP=5, FP=0, FN=8, TN=11, ditolak=0
- **ablasi_tanpa_registrasi**: TP=13, FP=4, FN=0, TN=7, ditolak=0
- **ablasi_tanpa_tepi**: TP=13, FP=0, FN=0, TN=11, ditolak=0
- **ablasi_tanpa_warna**: TP=13, FP=0, FN=0, TN=11, ditolak=0
- **ablasi_tanpa_clahe**: TP=13, FP=0, FN=0, TN=11, ditolak=0
- **ablasi_tanpa_blur**: TP=13, FP=5, FN=0, TN=6, ditolak=0

## Sensitivitas ambang (metode usulan)

| Ambang skor/rasio | Akurasi | Precision (makro) | Recall (makro) | F1 (makro) |
|---|---|---|---|---|
| 0.10 | 95.83% | 96.43% | 95.45% | 95.77% |
| 0.15 | 95.83% | 96.43% | 95.45% | 95.77% |
| 0.20 | 95.83% | 96.43% | 95.45% | 95.77% |
| 0.25 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.30 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.35 | 100.00% | 100.00% | 100.00% | 100.00% |
| 0.40 | 95.83% | 95.83% | 96.15% | 95.83% |
| 0.45 | 95.83% | 95.83% | 96.15% | 95.83% |
| 0.50 | 95.83% | 95.83% | 96.15% | 95.83% |
| 0.55 | 95.83% | 95.83% | 96.15% | 95.83% |
| 0.60 | 95.83% | 95.83% | 96.15% | 95.83% |
| 0.65 | 95.83% | 95.83% | 96.15% | 95.83% |
| 0.70 | 95.83% | 95.83% | 96.15% | 95.83% |

## Rekognisi adegan

- Citra ber-GT adegan: 5
- Cocok benar: 5 (100.00%)
- Ditolak: 0
- Salah adegan: 0


## Kasus gagal (metode usulan)

Tidak ada kasus gagal pada data ini.
