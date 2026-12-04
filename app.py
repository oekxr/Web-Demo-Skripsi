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

from research_views import decimal, id_number, show_evaluation, show_methodology


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / MODEL_FILE
PAGE_SIZE = 10
TRUE_POSITIVE_ID = "GCQi1KaQxUY"
FALSE_POSITIVE_ID = "lU3-JSNvbLE"
LINK_EXAMPLE_ID = "k3I7IL0m1Yw"
CLASS_NAMES = {0: "Tidak viral", 1: "Viral"}
MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
WEEKDAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
LOG = logging.getLogger(__name__)

st.set_page_config(page_title="YtViral Lab", page_icon="▶️", layout="wide")
st.html(ROOT / "styles.css")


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


def date_text(published_at: str) -> str:
    months = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    published = pd.Timestamp(published_at)
    return f"{published.day} {months[published.month - 1]} {published.year}"


def age_at_check(published_at: str, checked_at: str) -> str:
    published = pd.to_datetime(published_at, utc=True, errors="coerce")
    checked = pd.to_datetime(checked_at, utc=True, errors="coerce")
    if pd.isna(published) or pd.isna(checked):
        return "Tidak tersedia"
    elapsed = checked - published
    if elapsed < pd.Timedelta(0):
        return "Belum terbit saat diperiksa"
    total_minutes = int(elapsed.total_seconds() // 60)
    days, remainder = divmod(total_minutes, 24 * 60)
    hours, minutes = divmod(remainder, 60)
    if days:
        return f"{id_number(days)} hari" + (f" {hours} jam" if hours else "")
    if hours:
        return f"{hours} jam" + (f" {minutes} menit" if minutes else "")
    return f"{minutes} menit" if minutes else "Kurang dari 1 menit"


def video_header(record: dict | pd.Series) -> None:
    seconds = int(record["duration_seconds"])
    time_text = f"{seconds // 60} menit {seconds % 60} detik"
    title = escape(str(record["title"]))
    details = escape(f"{record['channel_title']} · {date_text(record['published_at'])} · {time_text}")
    age_line = ""
    if "checked_at" in record:
        age = escape(age_at_check(record["published_at"], record["checked_at"]))
        age_line = f"<p><strong>Umur saat diperiksa</strong> · {age}</p>"
    st.html(f'<div class="lab-video"><h3>{title}</h3><p>{details}</p>{age_line}</div>')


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
            ("Umur untuk model", feature_value(features["video_age_days"], "hari")),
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
            f'<div class="lab-feature-row"><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>'
            for label, value in entries
        )
        group_markup.append(f'<section class="lab-feature-group"><h4>{escape(title)}</h4><dl>{rows}</dl></section>')
    video_header(record)
    with st.expander("Tinjau 12 Fitur yang Masuk Model"):
        st.caption(source)
        st.html('<div class="lab-feature-grid">' + "".join(group_markup) + "</div>")
        st.caption("Umur untuk model memakai acuan 1 Januari 2026 UTC dengan nilai minimum satu hari.")


def show_channel_history(baseline: pd.Series) -> None:
    with st.container(border=True, gap="xsmall", key="lab_panel_history"):
        st.subheader("Patokan Historis Kanal")
        st.text(str(baseline["channel_title"]).strip())
        st.caption(
            f"{SNAPSHOT_DATE} · {id_number(int(baseline['video_count']))} video sampel · "
            f"{id_number(int(baseline['viral_count']))} berlabel viral"
        )
        rows = "".join(
            f"<tr><td>{label}</td><td>{decimal(float(baseline['mean_log_' + name]))}</td>"
            f"<td>{decimal(float(baseline['sd_log_' + name]))}</td></tr>"
            for name, label in (("views", "ln(1 + penayangan)"), ("interactions", "ln(1 + suka + komentar)"))
        )
        st.html(
            '<div class="lab-table"><table><thead><tr><th scope="col">Ukuran pada skala log</th>'
            '<th scope="col">Rata-rata</th><th scope="col">Simpangan baku</th></tr></thead><tbody>'
            + rows + "</tbody></table></div>"
        )
        st.caption("Statistik terkini dibandingkan dengan sampel historis dari kanal yang sama.")


def status_badge(label: int | None) -> str:
    name = CLASS_NAMES.get(label, "Tidak tersedia")
    style = " viral" if label == 1 else ""
    return f'<strong class="lab-status{style}">{name}</strong>'


def prediction_panel(
    probability: float | None = None, prediction: int | None = None, label: int | None = None,
    threshold: float = 0, label_title: str = "", prediction_source: str = "", reference_source: str = "",
) -> None:
    heading = (
        '<div class="lab-line"><h2>Hasil Klasifikasi</h2>'
        '<p class="lab-note">Random Forest · tanpa resampling</p></div>'
    )
    if not label_title:
        st.html(
            f'<section class="lab-scorecard" aria-label="Hasil klasifikasi">{heading}'
            '<div class="lab-message lab-idle"><strong>Siap menampilkan hasil</strong>'
            '<p>Tinjau metadata video, lalu pilih Lihat Prediksi.</p></div></section>'
        )
        return
    gauge = ""
    if probability is not None:
        scale = next(limit for limit in (0.10, 0.20, 0.50, 1.0) if max(probability, threshold) <= limit)
        gauge = f"""
        <div class="lab-bar" aria-hidden="true">
            <span class="lab-fill" style="width:{probability / scale:.2%}"></span>
            <span class="lab-mark" style="left:{threshold / scale:.2%}"></span>
        </div>
        <div class="lab-line lab-scale"><span>0%</span>
            <strong>Ambang keputusan {decimal(threshold * 100)}%</strong>
            <span>{scale:.0%}</span></div>
        """
    score = f"{decimal(probability * 100, 3)}%" if probability is not None else "Tidak tersedia"
    warning = label is not None and prediction is not None and prediction != label
    if probability is None:
        feedback = "Model untuk prediksi langsung belum tersedia."
    elif label is None:
        feedback = "Status historis memerlukan penayangan, suka, dan komentar dari YouTube."
    elif not warning:
        feedback = "Prediksi sesuai dengan label pembanding."
    elif label_title == "Label Penelitian" and prediction == 1:
        feedback = "Positif keliru · Prediksi viral untuk video berlabel tidak viral."
    elif label_title == "Label Penelitian":
        feedback = "Negatif keliru · Prediksi tidak viral untuk video berlabel viral."
    else:
        feedback = "Prediksi berbeda dari status terhadap patokan kanal saat diperiksa."
    st.html(f"""
        <section class="lab-scorecard" aria-label="Hasil klasifikasi" aria-live="polite">
            {heading}
            <div class="lab-line lab-score-line">
                <div><p class="lab-note">Probabilitas kelas viral</p><p class="lab-score">{score}</p></div>
                <div class="lab-prediction"><p class="lab-note">Prediksi model</p>{status_badge(prediction)}</div>
            </div>
            {gauge}
            <div class="lab-line lab-reference">
                <div><strong>{escape(label_title)}</strong><p class="lab-note">{escape(reference_source)}</p></div>
                {status_badge(label)}
            </div>
            <p class="lab-message{' warning' if warning else ''}">{feedback}</p>
            <p class="lab-note">{escape(prediction_source)}</p>
        </section>
    """)


def reset_test_selection() -> None:
    st.session_state["test_label"] = st.session_state["test_filter"]
    st.session_state.pop("test_picker", None)
    st.session_state.pop("selected_test", None)
    st.session_state.pop("test_result", None)


def open_test_video(video_id: str) -> None:
    st.session_state["demo_mode"] = "Video Uji"
    st.session_state["test_filter"] = "Semua"
    st.session_state["test_label"] = "Semua"
    st.session_state["test_picker"] = video_id
    st.session_state["selected_test"] = video_id
    st.session_state.pop("test_result", None)


def show_test_input(videos: pd.DataFrame, model, threshold: float) -> pd.Series | None:
    st.session_state.setdefault("test_filter", st.session_state.get("test_label", "Semua"))
    selected_filter = st.segmented_control(
        "Label penelitian", ["Semua", "Viral", "Tidak viral"], key="test_filter",
        required=True, on_change=reset_test_selection,
    )
    filtered = videos if selected_filter == "Semua" else videos.loc[videos["label"].eq(int(selected_filter == "Viral"))]
    previous = st.session_state.get("selected_test")
    st.session_state.setdefault("test_picker", previous if previous in filtered.index else None)
    selected = st.selectbox(
        "Video dari dataset", filtered.index, index=None,
        format_func=filtered["picker_label"].__getitem__,
        placeholder="Cari judul atau kanal", key="test_picker",
    )
    st.caption(f"{id_number(len(filtered))} video cocok · Ketik judul atau kanal untuk mencari.")
    if selected != previous:
        st.session_state["selected_test"] = selected
        st.session_state.pop("test_result", None)
    if selected is None:
        return None
    row = videos.loc[selected]
    show_metadata(row, row, "Rekaman penelitian · " + SNAPSHOT_DATE)
    if st.button("Lihat Prediksi", key="test_predict", type="primary", width="stretch"):
        if model is not None:
            probability = float(predict_probabilities(model, videos.loc[[selected]])[0])
            prediction = int(probability >= threshold)
            source = "Dihitung dengan model penelitian."
        else:
            probability, prediction = float(row["probability"]), int(row["prediction"])
            source = "Hasil eksperimen tersimpan."
        st.session_state["test_result"] = (selected, probability, prediction, source)
    return row


def show_test_result(row: pd.Series | None, threshold: float) -> None:
    saved = st.session_state.get("test_result")
    if row is None or not saved or saved[0] != row["video_id"]:
        prediction_panel()
        return
    _, probability, prediction, source = saved
    prediction_panel(probability, prediction, int(row["label"]), threshold, "Label Penelitian", source,
                     "Hasil pelabelan dalam dataset uji")
    with st.expander("Lihat Cara Label Dihitung"):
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
        '<div class="lab-table lab-directory"><table><thead><tr><th scope="col">No.</th>'
        '<th scope="col">Nama Kanal</th><th scope="col">Video</th><th scope="col">Tautan</th>'
        '</tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
    )
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.caption(f"Kanal {start + 1}–{start + len(visible)} dari {total} · Halaman {page + 1} dari {pages}")
        st.button("Sebelumnya", disabled=page == 0, on_click=move_page, args=(-1, pages))
        st.button("Berikutnya", disabled=page == pages - 1, on_click=move_page, args=(1, pages))


def use_example_link(video_id: str) -> None:
    st.session_state["live_link"] = "https://www.youtube.com/watch?v=" + video_id
    st.session_state["demo_mode"] = "Link YouTube"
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


def clear_live_review() -> None:
    st.session_state.pop("live_review", None)
    st.session_state.pop("live_result", None)


def show_live_input(
    videos: pd.DataFrame, channels: pd.DataFrame, membership: pd.DataFrame, model, manifest: dict,
) -> tuple[dict | None, pd.Series | None]:
    key = youtube_key()
    last_link = st.session_state.get("live_review", {}).get("link", "")
    st.session_state.setdefault("live_link", last_link)
    link = st.text_input(
        "Link YouTube", key="live_link", placeholder="https://youtu.be/…", max_chars=500, on_change=clear_live_review,
    )
    with st.container(horizontal=True, gap="xsmall"):
        submit = st.button("Tinjau Metadata", type="primary", key="review_link")
        st.button("Contoh dari data uji", on_click=use_example_link, args=(TRUE_POSITIVE_ID,))
    st.caption("Pilih video publik dari daftar kanal penelitian.")
    if not key:
        st.info("Metadata terkini tersedia setelah YouTube API diaktifkan pada aplikasi.")
    review_example = st.session_state.pop("review_example", False)
    if submit or review_example:
        clear_live_review()
        st.session_state["live_review"] = {**review_live_link(link, key, set(channels.index)), "link": link}

    review = st.session_state.get("live_review", {})
    video = review.get("video")
    video_id = review.get("video_id")
    archived_channel = show_membership(video_id, videos, membership) if video_id else None
    if "error" in review:
        st.error(review["error"])
    channel_id = video["channel_id"] if video else archived_channel
    baseline = channels.loc[channel_id] if channel_id in channels.index else None
    if video is not None:
        features = feature_frame(pd.DataFrame([video]))
        checked = pd.Timestamp(video["checked_at"]).tz_convert("Asia/Jakarta")
        show_metadata(video, features.iloc[0], f"YouTube API · {date_text(checked)} {checked:%H:%M} WIB")
        if video["missing_channel_stats"]:
            st.caption("Statistik kanal yang tidak diberikan YouTube diisi nol mengikuti prosedur pengumpulan.")
        if pd.Timestamp(video["published_at"]) >= FEATURE_DATE:
            st.caption("Video terbit di luar periode penelitian. Hasilnya bersifat eksploratif.")
        if baseline is not None and st.button("Lihat Prediksi", key="live_predict", type="primary", width="stretch"):
            probability = float(predict_probabilities(model, features)[0]) if model is not None else None
            benchmark = historical_label(video, baseline, manifest["label_threshold"])
            st.session_state["live_result"] = (probability, benchmark)
    return video, baseline


def show_live_result(video: dict | None, baseline: pd.Series | None, threshold: float) -> None:
    saved = st.session_state.get("live_result") if video is not None else None
    if saved is None:
        prediction_panel()
    else:
        probability, benchmark = saved
        prediction = int(probability >= threshold) if probability is not None else None
        label = benchmark["label"] if benchmark is not None else None
        prediction_panel(
            probability, prediction, label, threshold, "Status terhadap Patokan Historis",
            "Metadata YouTube saat diperiksa.", "Statistik terkini dibandingkan dengan patokan kanal",
        )
        if benchmark is not None:
            with st.expander("Lihat Nilai terhadap Patokan Kanal"):
                st.write(f"z-score penayangan {decimal(benchmark['views'], 3)}")
                st.write(f"z-score interaksi {decimal(benchmark['interactions'], 3)}")
                st.caption("Kedua nilai harus lebih dari 2,0 agar statusnya viral.")
    if baseline is not None:
        show_channel_history(baseline)
        if video is not None:
            st.caption("Status terhadap patokan historis dapat berubah seiring bertambahnya penayangan dan interaksi.")


def show_demo(videos: pd.DataFrame, channels: pd.DataFrame, membership: pd.DataFrame, manifest: dict) -> None:
    st.html("""
        <section class="lab-hero">
            <span class="lab-kicker">Demo Penelitian</span>
            <h1>Klasifikasi Viralitas Video YouTube</h1>
            <p>Video bergenre <em>brainrot</em> dan horor anak</p>
        </section>
    """)
    if not st.session_state.get("demo_started"):
        st.session_state["demo_started"] = True
        if TRUE_POSITIVE_ID in videos.index:
            open_test_video(TRUE_POSITIVE_ID)
            example = videos.loc[TRUE_POSITIVE_ID]
            st.session_state["test_result"] = (
                TRUE_POSITIVE_ID, float(example["probability"]), int(example["prediction"]), "Hasil eksperimen tersimpan.",
            )
    with st.container(border=True, horizontal=True, vertical_alignment="center", gap="small", key="lab_panel_presets"):
        st.markdown("**Contoh siap coba**")
        st.button("Prediksi viral tepat", disabled=TRUE_POSITIVE_ID not in videos.index, on_click=open_test_video, args=(TRUE_POSITIVE_ID,))
        st.button("Positif keliru", disabled=FALSE_POSITIVE_ID not in videos.index, on_click=open_test_video, args=(FALSE_POSITIVE_ID,))
        st.button("Contoh Link YouTube", on_click=use_example_link, args=(LINK_EXAMPLE_ID,))
    model = get_model(MODEL_PATH.stat().st_mtime_ns, manifest, videos) if MODEL_PATH.is_file() else None
    if MODEL_PATH.is_file() and model is None:
        st.warning("Model tersimpan belum cocok dengan hasil eksperimen. Hasil data uji tetap bisa diperiksa.")
    threshold = float(manifest["decision_threshold"])
    st.session_state.setdefault("demo_mode", st.session_state.get("last_mode", "Video Uji"))
    with st.container(key="lab_workbench"):
        input_panel, result_panel = st.columns([5, 7], gap="small")
        with input_panel, st.container(border=True, gap="small", key="lab_panel_input"):
            st.subheader("Masukan Video")
            mode = st.segmented_control(
                "Sumber video", ["Video Uji", "Link YouTube"], required=True, label_visibility="collapsed",
                width="stretch", key="demo_mode",
            )
            st.session_state["last_mode"] = mode
            if mode == "Video Uji":
                row = show_test_input(videos, model, threshold)
            else:
                record, baseline = show_live_input(videos, channels, membership, model, manifest)
        with result_panel:
            if mode == "Video Uji":
                show_test_result(row, threshold)
            else:
                show_live_result(record, baseline, threshold)
    if mode == "Link YouTube":
        with st.expander(f"Daftar {id_number(len(channels))} Kanal Penelitian"):
            show_channel_table(channels)


@st.cache_data(show_spinner=False)
def read_curves(path: Path, modified: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


with st.container(
    key="lab_topbar", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", gap="small",
):
    st.html('<div class="lab-brand"><span class="lab-logo" aria-hidden="true">▶</span> YtViral Lab</div>')
    page = st.segmented_control(
        "Halaman", ["Demo", "Evaluasi", "Metodologi"], default="Demo", required=True,
        label_visibility="collapsed", key="main_page",
    )

try:
    videos, channels, membership, metrics, manifest = read_data()
except (FileNotFoundError, ValueError):
    st.error("Data demo belum lengkap atau belum bisa dibaca.")
    st.stop()

if page == "Demo":
    show_demo(videos, channels, membership, manifest)
elif page == "Evaluasi":
    details_path = DATA / "evaluation_details.json"
    details = read_curves(details_path, details_path.stat().st_mtime_ns) if details_path.is_file() else {}
    show_evaluation(metrics.set_index("name"), details, manifest)
else:
    show_methodology()
