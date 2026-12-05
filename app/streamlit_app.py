"""Antarmuka web Smart Parking GKU 1 ITERA.

Jalankan dari root repository:
    python -m streamlit run app/streamlit_app.py

UI ini menggunakan pipeline proyek yang sudah ada:
    src.config, src.database, src.pipeline, src.roi
"""

from __future__ import annotations

import io
import os
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import VERSIONS
from src.database import SceneDatabase
from src.pipeline import detect_photo
from src.roi import draw_overlay

DEFAULT_DB = os.environ.get("PARKIR_DATABASE", str(ROOT / "data" / "database"))
SANDBOX_DB = ROOT / "sandbox" / "database"
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "heic", "heif"]

st.set_page_config(
    page_title="Smart Parking | GKU 1 ITERA",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------- STYLE ------------------------------------ #
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
      --navy: #142B4A;
      --navy-2: #1D3B61;
      --blue: #2563EB;
      --blue-soft: #EAF1FF;
      --green: #138A5B;
      --green-soft: #E7F6EF;
      --orange: #C77716;
      --orange-soft: #FFF3DF;
      --red: #C24141;
      --red-soft: #FDECEC;
      --ink: #172B45;
      --muted: #61738B;
      --line: #E1E8F0;
      --surface: #FFFFFF;
      --page: #F4F7FB;
    }

    html, body, [class*="css"] {
      font-family: 'DM Sans', sans-serif;
      color: var(--ink);
    }
    .stApp { background: var(--page); }
    header[data-testid="stHeader"],
    [data-testid="stHeader"],
    [data-testid="stDecoration"] {
      display: none !important;
      height: 0 !important;
      visibility: hidden !important;
    }
    .stMainBlockContainer,
    .block-container,
    [data-testid="stAppViewBlockContainer"] {
      max-width: 1020px !important;
      padding-top: 1.5rem !important;
      padding-bottom: 3rem !important;
    }

    /* Brand bar */
    .brand-wrap {
      display:flex; align-items:center; gap:12px;
      padding: 4px 0 15px 0;
    }
    .brand-mark {
      width:42px; height:42px; border-radius:12px;
      display:flex; align-items:center; justify-content:center;
      background:var(--navy); color:#fff; font-weight:800;
      font-family:Manrope,sans-serif; font-size:17px;
      box-shadow:0 5px 14px rgba(20,43,74,.15);
    }
    .brand-name {
      color:var(--navy); font-family:Manrope,sans-serif;
      font-weight:800; font-size:17px; line-height:1.15;
      letter-spacing:-.3px;
    }
    .brand-sub { color:var(--muted); font-size:11px; margin-top:3px; }

    /* Top navigation: horizontal, right aligned */
    div[data-testid="stRadio"] > label { display:none; }
    div[data-testid="stRadio"] div[role="radiogroup"] {
      display:flex; justify-content:flex-end; align-items:center;
      gap:7px; flex-wrap:wrap; padding-top:5px;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label {
      background:transparent; border:1px solid transparent;
      border-radius:9px; padding:8px 13px; margin:0;
      color:#52657D; font-weight:600; font-size:13px;
      transition:all .15s ease;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
      background:#EAF0F8; color:var(--navy);
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
      background:var(--navy); color:#fff; border-color:var(--navy);
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label p {
      color:inherit !important; font-weight:inherit;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {
      display:none;
    }

    .top-rule { border-bottom:1px solid var(--line); margin:0 0 24px 0; }
    .eyebrow {
      color:var(--blue); font-size:11px; font-weight:800;
      letter-spacing:1.5px; text-transform:uppercase; margin-bottom:6px;
    }
    .page-title {
      color:var(--navy); font-family:Manrope,sans-serif;
      font-size:27px; line-height:1.2; font-weight:800;
      letter-spacing:-.8px; margin:0 0 6px 0;
    }
    .page-desc { color:var(--muted); font-size:13.5px; margin-bottom:20px; }

    .metric-card {
      background:#fff; border:1px solid var(--line); border-radius:14px;
      padding:16px 18px; min-height:108px;
      box-shadow:0 3px 12px rgba(21,43,69,.035);
    }
    .metric-label { color:#667991; font-size:11.5px; font-weight:700; }
    .metric-value {
      color:var(--navy); font-family:Manrope,sans-serif;
      font-size:26px; line-height:1.2; font-weight:800; margin-top:6px;
    }
    .metric-note { color:#8493A6; font-size:11px; margin-top:4px; }

    .surface {
      background:#fff; border:1px solid var(--line);
      border-radius:14px; padding:18px 20px;
      box-shadow:0 3px 12px rgba(21,43,69,.025);
    }
    .surface-title {
      color:var(--navy); font-family:Manrope,sans-serif;
      font-weight:800; font-size:16px; margin-bottom:4px;
    }
    .surface-desc { color:var(--muted); font-size:13px; }
    .tag {
      display:inline-block; padding:5px 9px; border-radius:20px;
      font-size:11px; font-weight:700;
    }
    .tag-blue { color:#1D4ED8; background:var(--blue-soft); }
    .tag-green { color:#126B49; background:var(--green-soft); }
    .tag-orange { color:#975A0C; background:var(--orange-soft); }
    .tag-red { color:#A52E2E; background:var(--red-soft); }

    div.stButton > button, div.stDownloadButton > button {
      border-radius:9px; font-weight:700; min-height:40px;
      border:1px solid #D5DFEA;
    }
    div.stButton > button[kind="primary"] {
      background:var(--blue); border-color:var(--blue); color:#fff;
    }
    div.stButton > button[kind="primary"]:hover {
      background:#1D4ED8; border-color:#1D4ED8; color:#fff;
    }
    [data-testid="stFileUploader"] {
      background:#fff; border:1.5px dashed #AFC0D4;
      border-radius:13px; padding:12px;
    }
    [data-testid="stFileUploader"] section {
      background:#F8FAFD; border-radius:9px;
    }
    div[data-testid="stExpander"] {
      background:#fff; border:1px solid var(--line); border-radius:12px;
    }
    div[data-testid="stTabs"] button { font-weight:700; }
    div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; }
    .small-muted { color:var(--muted); font-size:12px; }
    hr { border-color:var(--line); }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------- HELPERS ---------------------------------- #
def page_header(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{kicker}</div>'
        f'<div class="page-title">{title}</div>'
        f'<div class="page-desc">{description}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_uploaded(uploaded) -> np.ndarray:
    raw = uploaded.getvalue()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is not None:
        return image
    try:
        from PIL import Image, ImageOps
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except Exception:
            pass
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ValueError(f"File {uploaded.name} tidak dapat dibaca: {exc}") from exc


@st.cache_resource(show_spinner=False)
def load_database(database_path: str):
    return SceneDatabase(database_path)


def get_database_path() -> str:
    path = Path(DEFAULT_DB)
    if not path.is_dir() and SANDBOX_DB.is_dir():
        return str(SANDBOX_DB)
    return str(path)


# ------------------------------- NAVBAR ----------------------------------- #
def render_navbar() -> str:
    left, right = st.columns([1.05, 2.4], vertical_alignment="center")
    with left:
        st.markdown(
            '<div class="brand-wrap">'
            '<div class="brand-mark">SP</div>'
            '<div><div class="brand-name">SMART PARKING</div>'
            '<div class="brand-sub">GKU 1 · ITERA</div></div></div>',
            unsafe_allow_html=True,
        )
    with right:
        if "active_page" not in st.session_state:
            st.session_state.active_page = "Beranda"
        page = st.radio(
            "Navigasi utama",
            ["Beranda", "Deteksi Parkir", "Database", "Evaluasi"],
            horizontal=True,
            label_visibility="collapsed",
            key="active_page",
        )
    st.markdown('<div class="top-rule"></div>', unsafe_allow_html=True)
    return page


# ------------------------------- PAGES ------------------------------------ #
def render_home(db, db_path: str) -> None:
    page_header(
        "PUSAT KONTROL PARKIR",
        "Monitoring Ketersediaan Parkir",
        "Pantau data area parkir dan mulai pemeriksaan slot kendaraan melalui satu halaman.",
    )
    scene_count = len(db.scenes)
    total_slots = sum(len(scene.slots) for scene in db.scenes)
    a, b, c = st.columns(3)
    with a:
        metric_card("ADEGAN TERDAFTAR", str(scene_count), "Sudut pandang yang tersimpan di database")
    with b:
        metric_card("TOTAL SLOT", str(total_slots), "Jumlah area parkir yang terdaftar")
    with c:
        metric_card("STATUS DATABASE", "Siap" if scene_count else "Belum siap",
                    "Database dapat digunakan" if scene_count else "Belum ada adegan yang dimuat")

    st.write("")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown(
            '<div class="surface"><div class="surface-title">Alur kerja sistem</div>'
            '<div class="surface-desc">Proses pemeriksaan foto parkiran dilakukan melalui tahapan berikut.</div>'
            '<br><b>01 · Unggah foto</b><br><span class="small-muted">Pilih foto area parkir dari perangkat.</span>'
            '<br><br><b>02 · Pengenalan adegan</b><br><span class="small-muted">Sistem mencocokkan foto dengan database sudut parkir.</span>'
            '<br><br><b>03 · Analisis slot</b><br><span class="small-muted">Pipeline memproses citra dan mengklasifikasikan setiap ROI.</span>'
            '<br><br><b>04 · Hasil pemeriksaan</b><br><span class="small-muted">Status slot, overlay, dan tabel hasil ditampilkan.</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="surface"><div class="surface-title">Mulai deteksi</div>'
            '<div class="surface-desc">Unggah foto untuk mengetahui slot yang tersedia dan terisi.</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        def _go_to_detection():
            st.session_state.active_page = "Deteksi Parkir"

        st.button(
            "Buka halaman deteksi",
            type="primary",
            use_container_width=True,
            on_click=_go_to_detection,
        )
        st.caption("Hasil hanya ditampilkan setelah foto berhasil diproses oleh pipeline.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Database adegan")
    st.caption(f"Lokasi database: {db_path}")
    if not db.scenes:
        st.warning("Database belum berisi adegan. Bangun database sebelum menjalankan deteksi.")
        st.code("python -m src.database build --database data/database", language="bash")
    else:
        rows = [
            {
                "ID adegan": scene.id,
                "Nama adegan": scene.meta.get("name", scene.id),
                "Jumlah slot": len(scene.slots),
                "Catatan": scene.meta.get("note", "-"),
            }
            for scene in db.scenes
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)


def render_detection(db, db_path: str) -> None:
    page_header(
        "ANALISIS CITRA",
        "Deteksi Ketersediaan Slot",
        "Unggah foto parkiran. Sistem akan mengenali sudut area dan menghitung status setiap slot.",
    )

    with st.expander("Pengaturan deteksi", expanded=False):
        col1, col2, col3 = st.columns(3)
        version_names = list(VERSIONS.keys())
        default_index = version_names.index("usulan") if "usulan" in version_names else 0
        with col1:
            version = st.selectbox("Metode", version_names, index=default_index)
        with col2:
            ratio = st.slider("Ambang rasio kendaraan", 0.05, 0.90, 0.30, 0.05)
        with col3:
            clip = st.slider("CLAHE clipLimit", 0.0, 6.0, 2.0, 0.5)

    st.markdown(
        '<div class="surface"><div class="surface-title">Unggah foto area parkir</div>'
        '<div class="surface-desc">Pilih satu atau beberapa gambar berformat JPG, JPEG, PNG, BMP, atau HEIC.</div><br>',
        unsafe_allow_html=True,
    )
    uploads = st.file_uploader(
        "Pilih gambar dari perangkat",
        type=IMAGE_TYPES,
        accept_multiple_files=True,
        key="parking_image_upload",
        help="Kamu dapat memilih lebih dari satu gambar sekaligus.",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploads:
        st.markdown("#### Foto yang dipilih")
        # Selalu gunakan minimal 3 kolom agar preview 1 foto tidak memenuhi lebar layar
        num_cols = max(3, min(4, len(uploads)))
        preview_cols = st.columns(num_cols)
        for index, uploaded in enumerate(uploads):
            with preview_cols[index % num_cols]:
                try:
                    preview = decode_uploaded(uploaded)
                    st.image(
                        bgr_to_rgb(preview),
                        caption=uploaded.name,
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(str(exc))

        if not db.scenes:
            st.warning(
                "Foto berhasil dipilih, tetapi database adegan masih kosong. "
                "Sistem belum dapat menghitung status slot sampai database dibangun."
            )
            st.code("python -m src.database build --database data/database", language="bash")
            return

        params = replace(
            VERSIONS[version],
            ratio_threshold=ratio,
            clahe_clip=clip,
        )
        if st.button("Jalankan deteksi", type="primary", use_container_width=True):
            st.session_state.detection_results = []
            progress = st.progress(0, text="Menyiapkan proses deteksi...")
            for index, uploaded in enumerate(uploads):
                try:
                    image = decode_uploaded(uploaded)
                    result = detect_photo(image, db, params)
                    st.session_state.detection_results.append(
                        {"filename": uploaded.name, "image": image, "result": result}
                    )
                except Exception as exc:
                    st.session_state.detection_results.append(
                        {"filename": uploaded.name, "error": str(exc)}
                    )
                progress.progress(
                    (index + 1) / len(uploads),
                    text=f"Memproses gambar {index + 1} dari {len(uploads)}...",
                )
            progress.empty()

    results = st.session_state.get("detection_results", [])
    if results:
        st.markdown("---")
        st.markdown("## Hasil deteksi")
        for item in results:
            st.markdown(f"### {item['filename']}")
            if "error" in item:
                st.error(item["error"])
                continue

            image = item["image"]
            result = item["result"]
            if not result.get("recognized"):
                st.error("Adegan tidak dikenali oleh database.")
                st.caption(result.get("reason", "Tambahkan foto referensi untuk sudut parkir ini."))
                col_unrec, _ = st.columns([1, 1.5])
                with col_unrec:
                    st.image(bgr_to_rgb(image), caption="Foto yang diunggah", use_container_width=True)
                continue

            states = result.get("states", [])
            occupied = sum(1 for slot in states if slot.get("status") == "terisi")
            free = int(result.get("free", 0))
            total = int(result.get("total", len(states)))
            occupancy = occupied / total * 100 if total else 0
            scene_name = result.get("scene_name") or result.get("scene_id") or "Tidak diketahui"

            st.success(f"Adegan berhasil dikenali: {scene_name}")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                metric_card("SLOT TERSEDIA", str(free), "Status kosong")
            with m2:
                metric_card("SLOT TERISI", str(occupied), "Digunakan kendaraan")
            with m3:
                metric_card("TOTAL SLOT", str(total), "Area yang dianalisis")
            with m4:
                metric_card("KETERISIAN", f"{occupancy:.1f}%", "Persentase slot terisi")

            overlay = draw_overlay(image, states)
            tab1, tab2, tab3 = st.tabs(["Hasil overlay", "Masker biner", "Foto asli"])
            with tab1:
                st.image(
                    bgr_to_rgb(overlay),
                    caption="Overlay hasil: hijau menunjukkan slot kosong, merah menunjukkan slot terisi.",
                    width=620,
                )
            with tab2:
                mask = result.get("mask")
                if mask is not None:
                    st.image(mask, caption="Masker biner hasil segmentasi", width=620, clamp=True)
                else:
                    st.info("Masker tidak tersedia untuk hasil ini.")
            with tab3:
                st.image(bgr_to_rgb(image), caption="Foto yang diunggah", width=620)

            registration = result.get("registration") or {}
            if registration:
                st.caption(
                    f"Informasi registrasi: {registration.get('inliers', '-')} inlier "
                    f"dari {registration.get('good_matches', '-')} good matches."
                )

            slot_rows = [
                {
                    "Nama slot": slot.get("name", "-"),
                    "Rasio piksel": round(float(slot.get("ratio", 0)), 4),
                    "Status": slot.get("status", "-"),
                }
                for slot in states
            ]
            st.markdown("#### Rincian status setiap slot")
            st.dataframe(slot_rows, use_container_width=True, hide_index=True)
            csv_text = "Nama slot,Rasio piksel,Status\n" + "\n".join(
                f"{row['Nama slot']},{row['Rasio piksel']},{row['Status']}"
                for row in slot_rows
            )
            st.download_button(
                "Unduh hasil dalam CSV",
                data=csv_text,
                file_name=f"hasil_{Path(item['filename']).stem}.csv",
                mime="text/csv",
                key=f"download_{Path(item['filename']).stem}",
            )


def render_database(db, db_path: str) -> None:
    page_header(
        "DATA REFERENSI",
        "Database Adegan Parkir",
        "Daftar sudut pandang parkir dan area slot yang digunakan sebagai referensi deteksi.",
    )
    st.caption(f"Folder database aktif: {db_path}")
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("#### Adegan tersimpan")
    with col2:
        if st.button("Muat ulang database", use_container_width=True):
            load_database.clear()
            st.rerun()

    if not db.scenes:
        st.warning("Belum ada adegan yang dapat dimuat dari database.")
        st.code("python -m src.database build --database data/database", language="bash")
        return

    for scene in db.scenes:
        with st.container(border=True):
            left, right = st.columns([1, 1.3], gap="large")
            with left:
                st.markdown(f"### {scene.meta.get('name', scene.id)}")
                st.caption(f"ID adegan: {scene.id}")
                metric_card("JUMLAH SLOT", str(len(scene.slots)), "ROI yang terdaftar")
                note = scene.meta.get("note", "")
                if note:
                    st.write(note)
            with right:
                st.image(
                    bgr_to_rgb(scene.canonical_bgr),
                    caption="Gambar referensi kanonik",
                    width=460,
                )
                with st.expander("Lihat daftar area slot"):
                    st.dataframe(
                        [
                            {
                                "Nama slot": slot.get("name", "-"),
                                "Bentuk ROI": "Poligon" if "points" in slot else "Persegi",
                            }
                            for slot in scene.slots
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )


def render_evaluation() -> None:
    page_header(
        "INFORMASI SISTEM",
        "Evaluasi dan Metodologi",
        "Ringkasan tahapan pemrosesan dan preset metode yang tersedia di proyek.",
    )
    st.info(
        "Halaman ini belum menampilkan angka accuracy, precision, recall, atau F1 secara otomatis. "
        "Metrik evaluasi harus dihitung menggunakan data ground truth dan modul evaluasi proyek."
    )
    st.markdown('<div class="surface"><div class="surface-title">Tahapan pemrosesan</div>', unsafe_allow_html=True)
    stages = [
        ("01", "Pengenalan adegan", "SIFT dan RANSAC digunakan untuk mencocokkan foto uji dengan referensi."),
        ("02", "Registrasi citra", "Homografi menyelaraskan latar referensi terhadap foto yang diunggah."),
        ("03", "Pra-pemrosesan", "Blur dan CLAHE diterapkan sesuai konfigurasi metode."),
        ("04", "Segmentasi", "Difference image, threshold Otsu, dan operasi morfologi digunakan sesuai preset."),
        ("05", "Klasifikasi slot", "Rasio piksel pada setiap ROI digunakan untuk menentukan status slot."),
    ]
    for number, title, description in stages:
        st.markdown(
            f'<div style="padding:11px 0;border-bottom:1px solid #E8EDF3;">'
            f'<span style="color:#2563EB;font-weight:800;margin-right:12px;">{number}</span>'
            f'<b style="color:#172B45;">{title}</b><br>'
            f'<span style="color:#61738B;font-size:13px;margin-left:34px;">{description}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Preset metode")
    st.dataframe(
        [
            {
                "Preset": name,
                "Registrasi": "Aktif" if params.use_registration else "Nonaktif",
                "Latar median": "Aktif" if params.use_median else "Nonaktif",
                "Blur": "Aktif" if params.use_blur else "Nonaktif",
                "CLAHE": "Aktif" if params.use_clahe else "Nonaktif",
                "Morfologi": "Aktif" if params.use_morph else "Nonaktif",
            }
            for name, params in VERSIONS.items()
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("#### Perintah pengembangan")
    st.code(
        "python -m src.database build --database data/database\n"
        "python -m streamlit run app/streamlit_app.py\n"
        "pytest",
        language="bash",
    )


# -------------------------------- MAIN ------------------------------------- #
def main() -> None:
    page = render_navbar()
    db_path = get_database_path()

    try:
        db = load_database(db_path)
    except Exception as exc:
        st.error(f"Database gagal dimuat: {exc}")
        st.caption("Periksa kembali folder database dan struktur file adegan.")
        db = None

    if page == "Beranda":
        if db is not None:
            render_home(db, db_path)
    elif page == "Deteksi Parkir":
        if db is not None:
            render_detection(db, db_path)
    elif page == "Database":
        if db is not None:
            render_database(db, db_path)
    elif page == "Evaluasi":
        render_evaluation()

    st.markdown(
        '<div style="margin-top:45px;padding-top:16px;border-top:1px solid #E1E8F0;'
        'color:#8795A7;font-size:11px;text-align:center;">'
        'SMART PARKING · GKU 1 ITERA · TUGAS BESAR PENGOLAHAN CITRA DIGITAL'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()