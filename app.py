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
    video_id_from_link,
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / MODEL_FILE
REPOSITORY = "https://github.com/oekxr/lampiran-klasifikasi-viralitas-youtube"
PAGE_SIZE = 10
CLASS_NAMES = {0: "Tidak viral", 1: "Viral"}
ALGORITHMS = {"RandomForest": "Random Forest", "XGBoost": "XGBoost", "LinearSVM": "Linear SVM"}
MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
WEEKDAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
LOG = logging.getLogger(__name__)

st.set_page_config(page_title="Klasifikasi Viralitas Video YouTube", page_icon="🎬", layout="centered")
st.html("""
<style>
    .stMainBlockContainer { max-width: 61rem; padding-top: 2rem; }
    .demo-heading { margin-bottom: .45rem; }
    .demo-kicker { color: #174fb1; font-size: .85rem; font-weight: 650; margin: 0 0 .4rem; }
    .demo-heading h1 { margin: 0; padding: 0; letter-spacing: -.035em; line-height: 1.14; }
    .demo-heading p:last-child { color: #435774; margin: .6rem 0 0; }
    .demo-video h3 { font-size: 1.05rem; padding: 0; margin: 0 0 .2rem; overflow-wrap: anywhere; }
    .demo-video p { color: #435774; font-size: .875rem; margin: 0; }
    .demo-feature-grid { display: grid; grid-template-columns: 1.2fr 1fr 1.05fr; gap: 1rem; }
    .demo-feature-group { min-width: 0; }
    .demo-feature-group h4 { color: #174fb1; font-size: .94rem; padding: 0; margin: 0 0 .25rem; }
    .demo-feature-group dl { margin: 0; }
    .demo-feature-row { display: flex; justify-content: space-between; align-items: baseline; gap: .5rem; padding: .15rem 0; font-size: .88rem; }
    .demo-feature-row dt { color: #435774; min-width: 0; }
    .demo-feature-row dd { margin: 0; text-align: right; font-weight: 650; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
    .demo-history { width: 100%; border-collapse: collapse; font-size: .88rem; font-variant-numeric: tabular-nums; }
    .demo-history th, .demo-history td { padding: .38rem .45rem; border-bottom: 1px solid #d9e3f1; text-align: right; }
    .demo-history th:first-child, .demo-history td:first-child { padding-left: 0; text-align: left; }
    .demo-directory th:nth-child(2), .demo-directory td:nth-child(2) { text-align: left; overflow-wrap: anywhere; }
    .demo-directory a { display: inline-block; background: #fff; color: #174fb1; text-decoration: none;
        border: 1px solid #b5caeb; padding: .25rem .55rem; border-radius: .4rem; white-space: nowrap; }
    .demo-directory a:hover { background: #eaf2ff; }
    @media(max-width: 650px) {
        .stMainBlockContainer { padding-top: 1.15rem; }
        .demo-feature-grid { grid-template-columns: 1fr; gap: .6rem; }
        .demo-feature-group + .demo-feature-group { border-top: 1px solid #d9e3f1; padding-top: .5rem; }
    }
</style>
<header class="demo-heading">
    <p class="demo-kicker">Demo Skripsi · Informatika</p>
    <h1>Klasifikasi Viralitas Video YouTube</h1>
    <p>Penelitian pada genre <em>brainrot</em> dan horor anak</p>
</header>
""")


@st.cache_data(show_spinner=False)
def read_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    videos = pd.read_csv(DATA / "test_videos.csv", keep_default_na=False, dtype={"title": str, "channel_title": str})
    # Nama judul yang kebetulan berupa "NA" tetap ditampilkan. Kolom fitur kosong dibaca sebagai NaN.
    videos[FEATURES] = videos[FEATURES].apply(pd.to_numeric, errors="coerce")
    videos = videos.set_index("video_id", drop=False)
    videos["picker_label"] = videos["title"] + " · " + videos["channel_title"] + " · " + videos["video_id"]
    channels = pd.read_csv(DATA / "channel_baselines.csv", keep_default_na=False, dtype={"channel_title": str})
    channels = channels.set_index("channel_id", drop=False)
    membership = pd.read_csv(DATA / "video_membership.csv").set_index("video_id", verify_integrity=True)
    metrics = pd.read_csv(DATA / "test_results.csv")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if len(membership) != manifest["source_videos"] or int(membership["in_analysis"].sum()) != manifest["analysis_videos"]:
        raise ValueError("Indeks dataset berbeda dari manifest.")
    return videos, channels, membership, metrics, manifest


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
    st.html(f'<div class="demo-video"><h3>{title}</h3><p>{details}</p></div>')


def feature_value(value, unit: str = "") -> str:
    if pd.isna(value):
        return "Tidak tersedia"
    formatted = id_number(int(value)) if float(value).is_integer() else decimal(float(value), 2)
    return f"{formatted} {unit}".strip()


def show_metadata(record: dict | pd.Series, features: pd.Series, source: str) -> None:
    groups = [
        ("Video", [
            ("Durasi", feature_value(features["duration_seconds"], "detik")),
            ("Panjang judul", feature_value(features["title_length"], "karakter")),
            ("Panjang deskripsi", feature_value(features["description_length"], "karakter")),
            ("Jumlah tag", feature_value(features["tag_count"])),
            ("Ada deskripsi", "Ya" if features["has_description"] else "Tidak"),
            ("Ada tag", "Ya" if features["has_tags"] else "Tidak"),
        ]),
        ("Waktu Publikasi", [
            ("Umur video", feature_value(features["video_age_days"], "hari")),
            ("Bulan unggah", MONTHS[int(features["publish_month"]) - 1]),
            ("Hari unggah", WEEKDAYS[int(features["publish_dayofweek"])]),
        ]),
        ("Kanal", [
            ("Pelanggan", feature_value(features["channel_subscriber_count"])),
            ("Penayangan kanal", feature_value(features["channel_total_views"])),
            ("Jumlah video kanal", feature_value(features["channel_video_count"])),
        ]),
    ]
    group_markup = []
    for title, entries in groups:
        rows = "".join(
            f'<div class="demo-feature-row"><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>'
            for label, value in entries
        )
        group_markup.append(f'<section class="demo-feature-group"><h4>{escape(title)}</h4><dl>{rows}</dl></section>')
    with st.container(border=True):
        video_header(record)
        st.markdown("**Metadata yang masuk model**")
        st.caption(f"12 fitur · {source}")
        st.html('<div class="demo-feature-grid">' + "".join(group_markup) + "</div>")
        st.caption("Umur video dihitung dengan acuan 1 Januari 2026. Panjang judul dan deskripsi dihitung dalam karakter.")


def show_channel_history(baseline: pd.Series) -> None:
    with st.container(border=True):
        st.markdown("**Data Historis Kanal**")
        st.text(str(baseline["channel_title"]))
        st.caption(
            f"{SNAPSHOT_DATE} · {id_number(int(baseline['video_count']))} video sampel · "
            f"{id_number(int(baseline['viral_count']))} berlabel viral"
        )
        rows = "".join(
            f"<tr><td>{label}</td><td>{decimal(float(baseline['mean_log_' + name]))}</td>"
            f"<td>{decimal(float(baseline['sd_log_' + name]))}</td></tr>"
            for name, label in (("views", "Penayangan"), ("interactions", "Interaksi"))
        )
        st.html(
            '<table class="demo-history"><thead><tr><th scope="col">Ukuran pada skala log</th>'
            '<th scope="col">Rata-rata</th><th scope="col">Simpangan baku</th></tr></thead><tbody>'
            + rows + "</tbody></table>"
        )
        st.caption("Patokan memakai ln(1 + penayangan) dan ln(1 + suka + komentar) dari sampel video kanal.")


def prediction_cards(
    probability: float | None, prediction: int | None, label: int | None,
    threshold: float, label_title: str, prediction_source: str, reference_source: str,
) -> None:
    st.markdown("**Hasil Klasifikasi**")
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
            st.caption(reference_source)
    if prediction is not None and label is not None:
        if prediction == label:
            st.success("Prediksi sesuai dengan label pembanding.")
        else:
            st.warning("Prediksi berbeda dari label pembanding.")


def reset_test_selection() -> None:
    st.session_state.pop("test_picker", None)
    st.session_state.pop("test_result", None)


def open_test_video(video_id: str) -> None:
    st.session_state["demo_tab"] = "Video Uji"
    st.session_state["test_filter"] = "Semua"
    st.session_state["test_picker"] = video_id
    st.session_state.pop("test_result", None)


def show_test_tab(videos: pd.DataFrame, model, threshold: float) -> None:
    positives = int(videos["label"].sum())
    counts = {"Semua": len(videos), "Viral": positives, "Tidak viral": len(videos) - positives}
    with st.container(border=True):
        st.subheader("Pilih Video Uji")
        st.caption(f"{id_number(len(videos))} video dari {videos['channel_id'].nunique()} kanal uji")
        selected_filter = st.radio("Label penelitian", list(counts),
                                   format_func=lambda value: f"{value} ({id_number(counts[value])})",
                                   horizontal=True, key="test_filter", on_change=reset_test_selection)
        filtered = videos if selected_filter == "Semua" else videos.loc[videos["label"].eq(int(selected_filter == "Viral"))]
        selected_id = st.selectbox("Video dari dataset", options=filtered.index,
                                   format_func=filtered["picker_label"].__getitem__, index=None,
                                   placeholder="Cari judul atau nama kanal", key="test_picker")
    if selected_id is None:
        return
    row = videos.loc[selected_id]
    show_metadata(row, row, "rekaman penelitian " + SNAPSHOT_DATE)
    if st.button("Lihat Prediksi", key="test_predict", type="primary"):
        if model is None:
            probability, prediction = float(row["probability"]), int(row["prediction"])
            source = "Random Forest tanpa resampling · hasil eksperimen tersimpan"
        else:
            probability = float(predict_probabilities(model, videos.loc[[selected_id]])[0])
            prediction = int(probability >= threshold)
            source = "Random Forest tanpa resampling · dihitung oleh model"
        st.session_state["test_result"] = (selected_id, probability, prediction, source)
    saved = st.session_state.get("test_result")
    if not saved or saved[0] != selected_id:
        return
    _, probability, prediction, source = saved
    prediction_cards(probability, prediction, int(row["label"]), threshold, "Label Penelitian", source,
                     "Rekaman penelitian · " + SNAPSHOT_DATE)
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
    rows = []
    for number, row in enumerate(visible.itertuples(), start=start + 1):
        name = escape(row.channel_title)
        url = escape(channel_link(row.channel_id))
        rows.append(
            f"<tr><td>{number}</td><td>{name}</td><td>{id_number(row.video_count)}</td>"
            f'<td><a href="{url}" target="_blank" rel="noopener noreferrer" '
            f'aria-label="Buka kanal {name} di YouTube">Buka Kanal</a></td></tr>'
        )
    st.html(
        '<table class="demo-history demo-directory"><thead><tr><th scope="col">No.</th>'
        '<th scope="col">Nama Kanal</th><th scope="col">Video</th><th scope="col">Tautan</th>'
        '</tr></thead><tbody>' + "".join(rows) + "</tbody></table>"
    )
    previous, page_label, following = st.columns([2.1, 3.4, 2.1], vertical_alignment="center")
    previous.button("Sebelumnya", disabled=page == 0, on_click=move_page, args=(-1, pages), width="stretch")
    page_label.caption(f"Kanal {start + 1}–{start + len(visible)} dari {total} · Halaman {page + 1} dari {pages}")
    following.button("Berikutnya", disabled=page == pages - 1, on_click=move_page, args=(1, pages), width="stretch")


def use_example_link(video_id: str) -> None:
    st.session_state["live_link"] = "https://www.youtube.com/watch?v=" + video_id
    st.session_state["review_example"] = True


def review_live_link(link: str, key: str, research_channels: set[str]) -> dict:
    review = {}
    try:
        review["video_id"] = video_id_from_link(link)
        if key:
            with st.spinner("Mengambil metadata video dan kanal…"):
                review["video"] = fetch_video(link, key, research_channels)
    except DemoError as exc:
        review["error"] = str(exc)
    return review


def show_membership(video_id: str, videos: pd.DataFrame, membership: pd.DataFrame) -> str | None:
    if video_id not in membership.index:
        st.caption("Video belum tercatat di dataset penelitian.")
        return None
    record = membership.loc[video_id]
    if not record["in_analysis"]:
        st.warning("Video tercatat di data awal, tetapi tidak masuk data analisis setelah pembersihan.")
    elif video_id in videos.index:
        st.info("Video ini sudah tercatat pada bagian uji. Tab Link YouTube memakai metadata terbaru saat diperiksa.")
        st.button("Buka di Video Uji", on_click=open_test_video, args=(video_id,))
    else:
        st.info("Video ini sudah tercatat di dataset penelitian, di luar bagian uji. Tab ini memakai metadata terbaru dari API.")
    return record["channel_id"]


def show_live_result(video: dict, features: pd.DataFrame, baseline: pd.Series, model, manifest: dict) -> None:
    threshold = float(manifest["decision_threshold"])
    if st.button("Lihat Prediksi", key="live_predict", type="primary"):
        probability = float(predict_probabilities(model, features)[0]) if model is not None else None
        benchmark = historical_label(video, baseline, manifest["label_threshold"])
        st.session_state["live_result"] = (probability, benchmark)
    saved = st.session_state.get("live_result")
    if saved is None:
        return
    probability, benchmark = saved
    prediction = int(probability >= threshold) if probability is not None else None
    label = benchmark["label"] if benchmark is not None else None
    prediction_cards(
        probability, prediction, label, threshold, "Status terhadap Patokan Historis Kanal",
        "Random Forest tanpa resampling · metadata YouTube saat diperiksa",
        "Statistik saat diperiksa · patokan kanal " + SNAPSHOT_DATE,
    )
    if benchmark is None:
        st.info("Status historis memerlukan jumlah penayangan, suka, dan komentar dari YouTube.")
    else:
        with st.expander("Lihat nilai terhadap patokan kanal"):
            st.write(f"z-score penayangan {decimal(benchmark['views'], 3)}")
            st.write(f"z-score interaksi {decimal(benchmark['interactions'], 3)}")
            st.caption("Kedua nilai harus lebih dari 2,0 agar statusnya viral.")


def show_live_tab(videos: pd.DataFrame, channels: pd.DataFrame, membership: pd.DataFrame, model, manifest: dict) -> None:
    key = youtube_key()
    with st.container(border=True):
        st.subheader("Periksa Tautan Video")
        st.caption("Tempel tautan satu video dari daftar kanal penelitian di bawah.")
        with st.form("live_form", border=False):
            input_column, action_column = st.columns([4, 1.65], vertical_alignment="bottom")
            link = input_column.text_input("Link YouTube", key="live_link",
                                           placeholder="https://www.youtube.com/watch?v=…", max_chars=500)
            with action_column:
                submit = st.form_submit_button("Tinjau Metadata", type="primary", width="stretch")
        st.button("Pakai tautan dari data uji", on_click=use_example_link, args=(videos.index[len(videos) // 3],))
        st.caption(
            f"Statistik terbaru dibandingkan dengan patokan kanal pada {SNAPSHOT_DATE}. "
            "Status relatif dapat berubah seiring bertambahnya penayangan dan interaksi."
        )
    if not key:
        st.info("Metadata terbaru tersedia setelah YouTube API diaktifkan pada aplikasi.")
    if model is None:
        st.info("Model untuk prediksi langsung belum tersedia.")

    review_example = st.session_state.pop("review_example", False)
    if submit or review_example:
        st.session_state.pop("live_result", None)
        st.session_state["live_review"] = review_live_link(link, key, set(channels.index))

    review = st.session_state.get("live_review", {})
    video = review.get("video")
    video_id = review.get("video_id")
    archived_channel = show_membership(video_id, videos, membership) if video_id else None
    if "error" in review:
        st.error(review["error"])
    channel_id = video["channel_id"] if video else archived_channel
    features = None
    if video:
        features = feature_frame(pd.DataFrame([video]))
        checked = pd.Timestamp(video["checked_at"]).tz_convert("Asia/Jakarta")
        show_metadata(video, features.iloc[0], f"YouTube API · {date_text(checked)} {checked:%H:%M} WIB")
        if video["missing_channel_stats"]:
            st.caption("Statistik kanal yang tidak diberikan YouTube diisi nol mengikuti prosedur pengumpulan.")
        if pd.Timestamp(video["published_at"]) >= FEATURE_DATE:
            st.caption("Fitur umur bernilai minimum 1 hari untuk video terbit sejak 1 Januari 2026. Prediksi ini bersifat eksploratif.")
    if channel_id in channels.index:
        baseline = channels.loc[channel_id]
        show_channel_history(baseline)
        if video is not None:
            show_live_result(video, features, baseline, model, manifest)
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
    videos, channels, membership, metrics, manifest = read_data()
except (FileNotFoundError, ValueError):
    st.error("Data demo belum lengkap atau belum bisa dibaca.")
    st.stop()

model = get_model(MODEL_PATH.stat().st_mtime_ns, manifest, videos) if MODEL_PATH.is_file() else None
if MODEL_PATH.is_file() and model is None:
    st.warning("Model tersimpan belum cocok dengan hasil eksperimen. Hasil data uji tetap bisa diperiksa.")

test_tab, live_tab = st.tabs(["Video Uji", "Link YouTube"], key="demo_tab", on_change="rerun")
with test_tab:
    show_test_tab(videos, model, float(manifest["decision_threshold"]))
with live_tab:
    show_live_tab(videos, channels, membership, model, manifest)
show_experiment(metrics, manifest)
