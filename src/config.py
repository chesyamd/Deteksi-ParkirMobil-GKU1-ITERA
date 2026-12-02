"""Konfigurasi & preset parameter pipeline deteksi slot parkir.

Semua parameter yang dituning (dan dilaporkan di Bab 3/4) terpusat di sini
supaya eksperimen baseline vs usulan vs ablasi memakai definisi yang sama persis.

Desain data:
- Kamera ponsel TIDAK tetap (handheld). Karena itu tidak ada asumsi "satu
  kamera + satu roi.json". Setiap adegan (satu sudut pandang) punya database
  sendiri di ``data/database/<id_adegan>/`` berisi foto kosong di ``refs/``,
  ``scene.json``, dan ``roi.json`` pada bingkai kanonik.
- Foto uji dicocokkan ke adegan (SIFT + RANSAC), lalu latar diselaraskan ke
  foto uji dengan homografi sebelum diselisihkan.
"""

from dataclasses import dataclass

# Ukuran kerja seragam untuk semua citra (lebar, tinggi).
# 1280x960 = rasio 4:3, sama dengan rasio kamera/lensa ponsel (tidak memelintir).
TARGET_SIZE = (1280, 960)

# Ambang skor yang disapu pada analisis sensitivitas (level slot).
# Berlaku untuk ambang rasio (bgsub) maupun skor tekstur.
SENSITIVITY_THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
                          0.50, 0.55, 0.60, 0.65, 0.70)


@dataclass(frozen=True)
class Params:
    """Parameter pipeline. Satu objek = satu "versi" percobaan.

    Semua field punya nilai bawaan = metode usulan penuh. Preset di bawah
    mengubah field tertentu untuk baseline/ablasi.
    """

    # --- Tahap 0: geometri & registrasi (kamera handheld) ---
    resize: tuple | None = TARGET_SIZE
    use_registration: bool = True       # selaraskan latar ke foto uji (SIFT+homografi)
    use_median: bool = True             # latar = median banyak refs (bukan satu frame)
    sift_features: int = 4000           # batas jumlah keypoint SIFT
    sift_ratio: float = 0.75            # Lowe ratio test
    ransac_thresh: float = 3.0          # ambang reproyeksi RANSAC (piksel)
    min_good_matches: int = 10          # minimal pasangan fitur lolos ratio test
    min_inliers: int = 30               # minimal inlier agar adegan dianggap cocok
    min_inlier_ratio: float = 0.15      # minimal inlier/good matches
    # Registrasi hanya memakai fitur di area tanah (bawah gambar). Homografi
    # mengasumsikan satu bidang datar; mencampur gedung + tanah menggeser ROI.
    ground_feature_frac: float = 0.45   # 0 = pakai seluruh citra
    # Snap tepi slot ke garis marka putih setelah registrasi.
    use_snap: bool = True
    snap_v_thresh: int = 195            # HSV V minimal marka putih
    snap_s_thresh: int = 70             # HSV S maksimal marka putih
    snap_search: int = 45               # jendela pencarian garis (piksel)

    # --- Tahap 1: pra-pemrosesan ---
    use_blur: bool = True
    blur_kernel: int = 5                # Gaussian blur 5x5
    use_clahe: bool = True
    clahe_clip: float = 2.0             # clipLimit CLAHE
    clahe_tile: int = 8                 # tileGridSize 8x8

    # --- Tahap 3: binerisasi ---
    use_otsu: bool = True
    fixed_threshold: int = 40           # dipakai hanya bila use_otsu = False

    # --- Tahap 4: morfologi ---
    use_morph: bool = True
    morph_kernel: int = 5               # kernel elips 5x5

    # --- Tahap 5: klasifikasi per ROI ---
    #   "bgsub"   = selisih dengan latar (butuh ref kosong sejajar)
    #   "texture" = tekstur/tepi/warna di dalam ROI (tanpa latar)
    classifier: str = "texture"
    ratio_threshold: float = 0.30       # ambang rasio piksel (mode bgsub)

    # --- Klasifikasi tekstur/warna (mode "texture") ---
    use_edge: bool = True
    edge_low: int = 60
    edge_high: int = 160
    use_color: bool = True
    sat_thresh: int = 90                # HSV S (0..255) > ambang = berwarna
    dark_thresh: int = 55               # HSV V < ambang = gelap
    bright_thresh: int = 205            # HSV V > ambang = sangat terang
    texture_block: int = 16             # ukuran blok untuk std lokal
    contrast_low: float = 0.20          # std intensitas -> skor 0 (khas kosong)
    contrast_high: float = 0.26         # std intensitas -> skor 1 (khas terisi)
    contrast_weight: float = 1.6        # bobot fitur kontras (utama)
    use_flatness: bool = False          # fitur pendukung (default nonaktif)
    flat_weight: float = 0.3
    edge_weight: float = 0.3            # bobot "sedikit tepi"
    color_weight: float = 0.3
    texture_threshold: float = 0.35     # skor >= ambang -> "terisi". Sensitivitas
                                        # 0.25-0.70 sama-sama 100% di data berlabel;
                                        # 0.35 dipilih sisi recall agar mobil terang
                                        # (kontras rendah, mis. silver) tetap terdeteksi.


# --------------------------------------------------------------------------- #
# Preset versi percobaan
# --------------------------------------------------------------------------- #
# Usulan: registrasi ROI + klasifikasi tekstur/warna (tanpa latar).
PROPOSED = Params(classifier="texture")

# Baseline klasik: background subtraction satu frame, tanpa registrasi,
# tanpa pra-pemrosesan, tanpa morfologi, dan tanpa snap marka.
BASELINE = Params(
    classifier="bgsub",
    use_registration=False,
    use_median=False,
    use_blur=False,
    use_clahe=False,
    use_morph=False,
    use_snap=False,
)

# Pembanding: background subtraction penuh (registrasi + median + blur + CLAHE
# + morfologi). Berguna untuk menunjukkan keterbatasan bila ref tidak sejajar.
BGSUB = Params(classifier="bgsub")

# Ablasi metode usulan (texture): hilangkan registrasi / fitur tertentu.
ABL_NO_REGISTRATION = Params(classifier="texture", use_registration=False)
ABL_NO_EDGE = Params(classifier="texture", use_edge=False)
ABL_NO_COLOR = Params(classifier="texture", use_color=False)
ABL_NO_CLAHE = Params(classifier="texture", use_clahe=False)
ABL_NO_BLUR = Params(classifier="texture", use_blur=False)

# Pembanding tambahan (BUKAN ablasi metode usulan): background subtraction
# penuh TANPA median latar. Metode usulan (tekstur) tidak memakai median sama
# sekali, sehingga "ablasi median" pada metode usulan tidak bermakna; versi ini
# dipakai untuk menunjukkan kontribusi median pada pembanding bgsub.
BGSUB_NO_MEDIAN = Params(classifier="bgsub", use_median=False)

VERSIONS = {
    "baseline": BASELINE,
    "usulan": PROPOSED,
    "pembanding_bgsub": BGSUB,
    "pembanding_bgsub_tanpa_median": BGSUB_NO_MEDIAN,
    "ablasi_tanpa_registrasi": ABL_NO_REGISTRATION,
    "ablasi_tanpa_tepi": ABL_NO_EDGE,
    "ablasi_tanpa_warna": ABL_NO_COLOR,
    "ablasi_tanpa_clahe": ABL_NO_CLAHE,
    "ablasi_tanpa_blur": ABL_NO_BLUR,
}

# Urutan tampilan tabel evaluasi (baseline dan usulan di depan).
VERSION_ORDER = list(VERSIONS)
