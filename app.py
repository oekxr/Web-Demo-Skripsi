import json
import logging
import os
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from demo_core import (
    FEATURES, FEATURE_DATE, MODEL_FILE, SNAPSHOT_DATE, DemoError, channel_link,
    feature_frame, fetch_video, historical_label, load_verified_model, predict_probabilities,
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / MODEL_FILE
REPOSITORY = "https://github.com/oekxr/lampiran-klasifikasi-viralitas-youtube"
PAGE_SIZE = 10
CLASS_NAMES = {0: "Tidak viral", 1: "Viral"}
ALGORITHMS = {"RandomForest": "Random Forest", "XGBoost": "XGBoost", "LinearSVM": "Linear SVM"}
LOG = logging.getLogger(__name__)

st.set_page_config(page_title="Klasifikasi Viralitas Video YouTube", page_icon="🎬", layout="centered")
st.html("""
<style>
    .stMainBlockContainer { max-width: 61rem; padding-top: 2.6rem; }
    .demo-heading { margin-bottom: 1.1rem; }
    .demo-kicker { color: #174fb1; font-size: .85rem; font-weight: 650; margin: 0 0 .4rem; }
    .demo-heading h1 { margin: 0; padding: 0; letter-spacing: -.035em; line-height: 1.14; }
    .demo-heading p:last-child { color: #435774; margin: .6rem 0 0; }
    .demo-channel-name { overflow-wrap: anywhere; min-width: 0; }
</style>
<header class="demo-heading">
    <p class="demo-kicker">Demo Skripsi · Informatika</p>
    <h1>Klasifikasi Viralitas Video YouTube</h1>
    <p>Penelitian pada genre <em>brainrot</em> dan horor anak</p>
</header>
""")


@st.cache_data(show_spinner=False)
def read_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    videos = pd.read_csv(DATA / "test_videos.csv", keep_default_na=False, dtype={"title": str, "channel_title": str})
    # Nama judul yang kebetulan berupa "NA" tetap ditampilkan. Kolom fitur kosong dibaca sebagai NaN.
    videos[FEATURES] = videos[FEATURES].apply(pd.to_numeric, errors="coerce")
    videos = videos.set_index("video_id", drop=False)
    channels = pd.read_csv(DATA / "channel_baselines.csv", keep_default_na=False, dtype={"channel_title": str})
    channels = channels.set_index("channel_id", drop=False)
    metrics = pd.read_csv(DATA / "test_results.csv")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    return videos, channels, metrics, manifest


@st.cache_resource(show_spinner=False)
def get_model(stamp: int, manifest: dict, _videos: pd.DataFrame):
    try:
        return load_verified_model(MODEL_PATH, manifest, _videos)
    except Exception as exc:
        LOG.error("Model tidak lolos pemeriksaan (%s).", type(exc).__name__)
        return None


def youtube_key() -> str:
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("YOUTUBE_API_KEY", "")).strip()
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return ""


def id_number(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def decimal(value: float, precision: int = 4) -> str:
    return f"{value:.{precision}f}".replace(".", ",")


def date_text(published_at: str) -> str:
    months = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    published = pd.Timestamp(published_at)
    return f"{published.day} {months[published.month - 1]} {published.year}"


def video_header(record: dict | pd.Series) -> None:
    seconds = int(record["duration_seconds"])
    time_text = f"{seconds // 60} menit {seconds % 60} detik"
    title = escape(str(record["title"]))
    details = escape(f"{record['channel_title']} · {date_text(record['published_at'])} · {time_text}")
    st.html(f'<div class="demo-channel-name"><h3>{title}</h3><p>{details}</p></div>')


def prediction_cards(
    probability: float | None, prediction: int | None, label: int | None,
    threshold: float, label_title: str, prediction_source: str,
) -> None:
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Prediksi Model**")
            st.subheader(CLASS_NAMES[prediction] if prediction is not None else "Belum tersedia")
            st.caption(prediction_source)
            if probability is not None:
                with st.expander("Lihat skor dan ambang"):
                    st.write(f"Probabilitas viral {decimal(probability * 100)}%")
                    st.write(f"Ambang keputusan {decimal(threshold * 100)}%")
    with right:
        with st.container(border=True):
            st.markdown("**" + label_title + "**")
            st.subheader(CLASS_NAMES[label] if label is not None else "Belum tersedia")
            st.caption("Rekaman penelitian · " + SNAPSHOT_DATE)
    if prediction is not None and label is not None:
        if prediction == label:
            st.success("Prediksi sesuai dengan label pembanding.")
        else:
            st.warning("Prediksi berbeda dari label pembanding.")


def show_test_tab(videos: pd.DataFrame, model, threshold: float) -> None:
    st.subheader("Pilih Video Uji")
    st.caption(f"Cari berdasarkan judul atau nama kanal dari {id_number(len(videos))} video uji.")
    options = {key: f"{row.title} · {row.channel_title} · {key}" for key, row in videos.iterrows()}
    with st.form("test_form", border=True):
        selected = st.selectbox("Video dari dataset", options=options, format_func=options.__getitem__, index=None,
                                placeholder="Cari judul atau nama kanal")
        submit = st.form_submit_button("Lihat Hasil", type="primary")
    if submit:
        if selected is None:
            st.warning("Pilih video uji terlebih dahulu.")
        else:
            st.session_state["test_video_id"] = selected

    selected_id = st.session_state.get("test_video_id")
    if selected_id not in videos.index:
        return
    row = videos.loc[selected_id]
    if model is None:
        probability, prediction = float(row["probability"]), int(row["prediction"])
        source = "Random Forest tanpa resampling · hasil eksperimen tersimpan"
    else:
        probability = float(predict_probabilities(model, videos.loc[[selected_id]])[0])
        prediction = int(probability >= threshold)
        source = "Random Forest tanpa resampling · dihitung oleh model"
    video_header(row)
    prediction_cards(probability, prediction, int(row["label"]), threshold, "Label Penelitian", source)
    with st.expander("Lihat cara label dihitung"):
        st.write(f"z-score penayangan {decimal(row['z_views'], 3)}")
        st.write(f"z-score interaksi {decimal(row['z_interactions'], 3)}")
        st.caption("Kedua nilai harus lebih dari 2,0 agar labelnya viral.")


def move_page(amount: int, pages: int) -> None:
    current = st.session_state.get("channel_page", 0)
    st.session_state["channel_page"] = min(max(current + amount, 0), pages - 1)


def show_channel_table(channels: pd.DataFrame) -> None:
    total = len(channels)
    pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
    page = st.session_state.get("channel_page", 0)
    start = page * PAGE_SIZE
    visible = channels.iloc[start:start + PAGE_SIZE]
    st.subheader("Kanal Penelitian")
    st.caption(f"{id_number(total)} kanal dalam data analisis · {PAGE_SIZE} kanal per halaman")
    widths = [0.65, 4.4, 1.6, 2.35]
    for col, label in zip(st.columns(widths), ["No.", "Nama Kanal", "Video", "Tautan"]):
        col.markdown("**" + label + "**")
    for number, row in enumerate(visible.itertuples(), start=start + 1):
        no, name, count, link = st.columns(widths, vertical_alignment="center")
        no.write(number)
        name.html('<div class="demo-channel-name">' + escape(row.channel_title) + "</div>")
        count.write(id_number(row.video_count))
        link.link_button("Buka Kanal", channel_link(row.channel_id), width="stretch")
    previous, page_label, following = st.columns([2.1, 3.4, 2.1], vertical_alignment="center")
    previous.button("Sebelumnya", disabled=page == 0, on_click=move_page, args=(-1, pages), width="stretch")
    page_label.caption(f"Kanal {start + 1}–{start + len(visible)} dari {total} · Halaman {page + 1} dari {pages}")
    following.button("Berikutnya", disabled=page == pages - 1, on_click=move_page, args=(1, pages), width="stretch")


def show_live_tab(channels: pd.DataFrame, model, manifest: dict) -> None:
    st.subheader("Periksa Video dari YouTube")
    st.caption("Tempel tautan satu video dari daftar kanal penelitian di bawah.")
    key = youtube_key()
    if not key:
        st.info("Klasifikasi melalui tautan tersedia setelah YouTube API diaktifkan pada aplikasi.")
    if model is None:
        st.info("Model untuk prediksi langsung belum tersedia. Tab Video Uji tetap memuat hasil eksperimen.")

    st.markdown("**Catatan**")
    st.caption(
        f"Statistik diambil saat video diperiksa dan dibandingkan dengan patokan kanal pada {SNAPSHOT_DATE}. "
        "Status ini dapat berubah seiring bertambahnya penayangan dan interaksi. "
        "Hasil untuk video terbaru bersifat eksploratif."
    )
    with st.form("live_form", border=True):
        link = st.text_input("Link YouTube", placeholder="https://www.youtube.com/watch?v=…", max_chars=500)
        submit = st.form_submit_button("Klasifikasikan Video", type="primary", disabled=not key)
    if submit:
        st.session_state.pop("live_video", None)
        try:
            with st.spinner("Mengambil metadata video dan kanal…"):
                result = fetch_video(link, key, set(channels.index))
            st.session_state["live_video"] = result
        except DemoError as exc:
            st.error(str(exc))
    video = st.session_state.get("live_video")
    if video is not None:
        threshold = float(manifest["decision_threshold"])
        benchmark = historical_label(video, channels.loc[video["channel_id"]], manifest["label_threshold"])
        probability = None
        if model is not None:
            probability = float(predict_probabilities(model, feature_frame(pd.DataFrame([video])))[0])
        prediction = int(probability >= threshold) if probability is not None else None
        label = benchmark["label"] if benchmark is not None else None
        video_header(video)
        prediction_cards(probability, prediction, label, threshold, "Status terhadap Patokan Historis Kanal",
                         "Random Forest tanpa resampling · metadata YouTube saat diperiksa")
        if benchmark is None:
            st.info("Status historis memerlukan jumlah penayangan, suka, dan komentar dari YouTube.")
        else:
            with st.expander("Lihat nilai terhadap patokan kanal"):
                st.write(f"z-score penayangan {decimal(benchmark['views'], 3)}")
                st.write(f"z-score interaksi {decimal(benchmark['interactions'], 3)}")
                st.caption("Kedua nilai harus lebih dari 2,0 agar statusnya viral.")
        if video["missing_channel_stats"]:
            st.caption("Statistik kanal yang tidak diberikan YouTube diisi nol mengikuti prosedur pengumpulan.")
        if pd.Timestamp(video["published_at"]) >= FEATURE_DATE:
            st.caption("Untuk video terbit sejak 1 Januari 2026, fitur umur model bernilai minimum 1 hari.")
    show_channel_table(channels)


def show_experiment(metrics: pd.DataFrame, manifest: dict) -> None:
    with st.expander("Hasil Eksperimen"):
        prevalence = manifest["test_positives"] / manifest["test_videos"]
        st.write(f"**AP pembanding skor konstan {decimal(prevalence)}**")
        rows = []
        for row in metrics.itertuples():
            algorithm, feature_set, sampling = row.name.split("__")
            scenario = "Tanpa statistik kanal" if feature_set == "no_channel_stats" else (
                "Dengan SMOTENC" if sampling == "SMOTENC" else "Tanpa resampling"
            )
            rows.append({
                "Model": ALGORITHMS[algorithm], "Skenario": scenario,
                "AP": decimal(row.average_precision), "Presisi": decimal(row.precision),
                "Recall": decimal(row.recall), "F1": decimal(row.f1),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Random Forest tanpa resampling dipilih berdasarkan AP validasi silang. "
                   "AP tertinggi pada data uji diperoleh XGBoost tanpa resampling.")
    with st.expander("Ringkasan Metode"):
        st.write("Model memakai 12 fitur yang diturunkan dari metadata video dan kanal.")
        st.write(f"Label penelitian dihitung dari penayangan dan interaksi video relatif terhadap kanalnya pada {SNAPSHOT_DATE}.")
        st.write("Evaluasi membandingkan XGBoost, Random Forest, dan Linear SVM pada bagian uji yang sama.")
        st.link_button("Buka Repositori Penelitian", REPOSITORY)


try:
    videos, channels, metrics, manifest = read_data()
except (FileNotFoundError, ValueError):
    st.error("Data demo belum lengkap atau belum bisa dibaca.")
    st.stop()

model = get_model(MODEL_PATH.stat().st_mtime_ns, manifest, videos) if MODEL_PATH.is_file() else None
if MODEL_PATH.is_file() and model is None:
    st.warning("Model tersimpan belum cocok dengan hasil eksperimen. Hasil data uji tetap bisa diperiksa.")

test_tab, live_tab = st.tabs(["Video Uji", "Link YouTube"])
with test_tab:
    show_test_tab(videos, model, float(manifest["decision_threshold"]))
with live_tab:
    show_live_tab(channels, model, manifest)
show_experiment(metrics, manifest)
