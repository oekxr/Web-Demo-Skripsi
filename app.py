import json
import logging
import os
from random import choice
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
from video_picker import PICKER_KEY, show_video_picker

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / MODEL_FILE
PAGE_SIZE = 10
VIDEO_PICKER_PAGE_SIZE = 96
TEST_LABEL_FILTERS = ("Viral", "Tidak viral")
TEST_LINK_EXAMPLE_ID = "GCQi1KaQxUY"
CLASS_NAMES = {0: "Tidak viral", 1: "Viral"}
MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
WEEKDAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
LOG = logging.getLogger(__name__)

st.set_page_config(page_title="Klasifikasi Viralitas Video YouTube", layout="wide")
st.html(ROOT / "styles.css")


@st.cache_data(show_spinner=False)
def read_videos() -> pd.DataFrame:
    videos = pd.read_csv(DATA / "test_videos.csv", keep_default_na=False, dtype={"title": str, "channel_title": str})
    # Nama judul yang kebetulan berupa "NA" tetap ditampilkan. Kolom fitur kosong dibaca sebagai NaN.
    videos[FEATURES] = videos[FEATURES].apply(pd.to_numeric, errors="coerce")
    videos = videos.set_index("video_id", drop=False)
    videos["picker_label"] = videos["title"] + " · " + videos["channel_title"] + " · " + videos["video_id"]
    return videos


@st.cache_data(show_spinner=False)
def read_channel_data(source_count: int, analysis_count: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    channels = pd.read_csv(DATA / "channel_baselines.csv", keep_default_na=False, dtype={"channel_title": str})
    channels = channels.set_index("channel_id", drop=False)
    membership = pd.read_csv(DATA / "video_membership.csv").set_index("video_id", verify_integrity=True)
    if len(membership) != source_count or int(membership["in_analysis"].sum()) != analysis_count:
        raise ValueError("Indeks dataset berbeda dari manifest.")
    return channels, membership


@st.cache_resource(show_spinner=False)
def get_model(stamp: int, manifest: dict, _videos: pd.DataFrame):
    try:
        return load_verified_model(MODEL_PATH, manifest, _videos)
    except Exception as exc:
        LOG.error("Model tidak lolos pemeriksaan (%s).", type(exc).__name__)
        return None


def load_demo_model(videos: pd.DataFrame, manifest: dict):
    if not MODEL_PATH.is_file():
        return None
    with st.spinner("Memuat model penelitian…"):
        model = get_model(MODEL_PATH.stat().st_mtime_ns, manifest, videos)
    if model is None:
        st.warning("Model tersimpan belum cocok dengan hasil eksperimen.")
    return model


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
    with st.container(gap="xsmall"):
        st.markdown("**12 Fitur Model**")
        st.caption(source)
        st.html('<div class="lab-feature-grid">' + "".join(group_markup) + "</div>")
        st.caption("Umur untuk model memakai acuan 1 Januari 2026 UTC dengan nilai minimum satu hari.")


def show_channel_history(baseline: pd.Series) -> None:
    with st.container(gap="xsmall", key="lab_history"):
        st.subheader("Patokan Historis Kanal")
        st.text(str(baseline["channel_title"]).strip())
        st.caption(
            f"{SNAPSHOT_DATE} · {id_number(int(baseline['video_count']))} video sampel · "
            f"{id_number(int(baseline['viral_count']))} berlabel viral"
        )
        rows = "".join(
            f'<tr><td>{label}</td><td class="lab-number">{decimal(float(baseline["mean_log_" + name]))}</td>'
            f'<td class="lab-number">{decimal(float(baseline["sd_log_" + name]))}</td></tr>'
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
    symbol = {0: "−", 1: "✓"}.get(label, "·")
    return f'<strong class="lab-status{style}"><span class="lab-symbol" aria-hidden="true">{symbol}</span>{name}</strong>'


def prediction_panel(
    probability: float | None = None, prediction: int | None = None, label: int | None = None,
    threshold: float = 0, label_title: str = "", prediction_source: str = "", reference_source: str = "",
) -> None:
    heading = (
        '<h2>Hasil Klasifikasi</h2>'
        '<p class="lab-note">Random Forest · tanpa resampling</p>'
    )
    if not label_title:
        st.html(
            f'<section class="lab-scorecard" aria-label="Hasil klasifikasi">{heading}'
            '<p class="lab-note lab-empty">Tinjau metadata video, lalu pilih Lihat Prediksi.</p></section>'
        )
        return
    gauge = ""
    if probability is not None:
        scale = next((limit for limit in (0.10, 0.20, 0.50) if max(probability, threshold) <= limit), 1.0)
        gauge = f"""
            <div class="lab-bar" aria-hidden="true">
                <span class="lab-fill" style="width:{probability / scale:.2%}"></span>
                <span class="lab-mark" style="left:{threshold / scale:.2%}"></span>
            </div>
            <div class="lab-line lab-scale">
                <span class="lab-number">0%</span>
                <span>Ambang keputusan <strong class="lab-number">{decimal(threshold * 100)}%</strong></span>
                <span class="lab-number">{scale:.0%}</span>
            </div>
        """
    score = f"{decimal(probability * 100, 3)}%" if probability is not None else "Tidak tersedia"
    warning = label is not None and prediction is not None and prediction != label
    tone = " warning" if warning else ""
    symbol = "!" if warning else "·"
    if probability is None:
        feedback = "Model untuk prediksi langsung belum tersedia."
    elif label is None:
        feedback = "Status historis memerlukan penayangan, suka, dan komentar dari YouTube."
    elif not warning:
        feedback = "Prediksi sesuai dengan label pembanding."
        tone = " match"
        symbol = "✓"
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
            <p class="lab-feedback{tone}"><span class="lab-symbol" aria-hidden="true">{symbol}</span>{feedback}</p>
            <p class="lab-note">{escape(prediction_source)}</p>
        </section>
    """)


def reset_test_selection() -> None:
    st.session_state["test_picker_page"] = 0
    st.session_state["test_picker_reset"] = st.session_state.get("test_picker_reset", 0) + 1
    st.session_state.pop("selected_test", None)
    st.session_state.pop("test_result", None)


def change_test_filter(videos: pd.DataFrame) -> None:
    value = st.session_state["test_filter"]
    previous = st.session_state.get("selected_test")
    reset_test_selection()
    if value != "Acak":
        st.session_state["test_label"] = value
        return

    st.session_state["test_filter"] = None
    st.session_state["test_label"] = None
    st.session_state["test_query"] = ""
    if videos.empty:
        return
    excluded_titles = {st.session_state.get("last_random_title")}
    if previous in videos.index:
        excluded_titles.add(videos.at[previous, "title"])
    candidates = videos.index[~videos["title"].isin(excluded_titles)]
    selected = choice(candidates if len(candidates) else videos.index)
    st.session_state["selected_test"] = selected
    st.session_state["last_random_title"] = videos.at[selected, "title"]


def handle_video_choice() -> None:
    event = (st.session_state.get(PICKER_KEY) or {}).get("choice")
    if not isinstance(event, dict):
        return
    action, value = event.get("type"), event.get("value")
    if action == "page":
        if (
            type(value) is int and value >= 0
            and event.get("query") == st.session_state.get("test_query", "")
            and event.get("reset") == st.session_state.get("test_picker_reset", 0)
        ):
            st.session_state["test_picker_page"] = value
        return
    if not isinstance(value, str):
        return
    if action == "search":
        st.session_state["test_query"] = value.strip()[:200]
        st.session_state["test_picker_page"] = 0
        st.session_state.pop("selected_test", None)
    elif action == "select":
        st.session_state["selected_test"] = value
    else:
        return
    st.session_state.pop("test_result", None)


def open_test_video(video_id: str) -> None:
    st.session_state["demo_mode"] = "Video Uji"
    st.session_state["test_filter"] = None
    st.session_state["test_label"] = None
    reset_test_selection()
    st.session_state["test_query"] = ""
    st.session_state["selected_test"] = video_id


def show_test_input(videos: pd.DataFrame, manifest: dict) -> pd.Series | None:
    saved_filter = st.session_state.get("test_filter", st.session_state.get("test_label"))
    st.session_state["test_filter"] = saved_filter if saved_filter in TEST_LABEL_FILTERS else None
    selected_filter = st.segmented_control(
        "Label penelitian", ["Acak", *TEST_LABEL_FILTERS], key="test_filter",
        on_change=change_test_filter, args=(videos,), width="stretch",
    )
    filtered = videos
    if selected_filter in TEST_LABEL_FILTERS:
        filtered = filtered.loc[filtered["label"].eq(int(selected_filter == "Viral"))]
    query = st.session_state.get("test_query", "")
    if query:
        filtered = filtered.loc[filtered["picker_label"].str.contains(query, case=False, regex=False)]
    selected = st.session_state.get("selected_test")
    if selected not in filtered.index:
        selected = None
    total = len(filtered)
    last_page = max(0, (total - 1) // VIDEO_PICKER_PAGE_SIZE)
    page = min(st.session_state.get("test_picker_page", 0), last_page)
    start = page * VIDEO_PICKER_PAGE_SIZE
    choices = filtered.iloc[start:start + VIDEO_PICKER_PAGE_SIZE]
    count = f"{id_number(total)} video cocok" if total else "Tidak ada video yang cocok."
    names = filtered["picker_label"]
    show_video_picker(
        key=PICKER_KEY, on_choice_change=handle_video_choice,
        data={
            "query": query,
            "selectedId": selected,
            "selectedLabel": names[selected] if selected is not None else None,
            "total": total,
            "page": page,
            "pageSize": VIDEO_PICKER_PAGE_SIZE,
            "options": [
                [row.video_id, row.title, row.channel_title]
                for row in choices.itertuples()
            ],
            "status": count,
            "reset": st.session_state.get("test_picker_reset", 0),
        },
    )
    if selected is None:
        return None
    row = videos.loc[selected]
    show_metadata(row, row, "Rekaman penelitian · " + SNAPSHOT_DATE)
    if st.button("Lihat Prediksi", key="test_predict", type="primary", width="stretch"):
        model = load_demo_model(videos, manifest)
        if model is not None:
            probability = float(predict_probabilities(model, videos.loc[[selected]])[0])
            prediction = int(probability >= manifest["decision_threshold"])
            source = "Dihitung dengan model penelitian."
        else:
            probability, prediction = float(row["probability"]), int(row["prediction"])
            source = "Hasil eksperimen tersimpan."
        st.session_state["test_result"] = (selected, probability, prediction, source)
    return row


def show_label_scores(title: str, views: float, interactions: float, label_threshold: float) -> None:
    st.html(f"""
        <section class="lab-label-details">
            <h3>{escape(title)}</h3>
            <p>z-score penayangan <strong class="lab-number">{decimal(views, 3)}</strong> · z-score interaksi <strong class="lab-number">{decimal(interactions, 3)}</strong></p>
            <p>Kedua nilai harus lebih dari <strong class="lab-number">{decimal(label_threshold, 1)}</strong> agar video tergolong viral.</p>
        </section>
    """)


def show_test_result(row: pd.Series | None, threshold: float, label_threshold: float) -> None:
    saved = st.session_state.get("test_result")
    if row is None or not saved or saved[0] != row["video_id"]:
        prediction_panel()
        return
    _, probability, prediction, source = saved
    prediction_panel(probability, prediction, int(row["label"]), threshold, "Label Penelitian", source,
                     "Hasil pelabelan dalam dataset uji")
    show_label_scores("Dasar Label Penelitian", row["z_views"], row["z_interactions"], label_threshold)

def move_page(amount: int, pages: int) -> None:
    current = st.session_state.get("channel_page", 0)
    st.session_state["channel_page"] = min(max(current + amount, 0), pages - 1)


def show_channel_table(channels: pd.DataFrame) -> None:
    total = len(channels)
    st.subheader(f"Daftar {id_number(total)} Kanal Penelitian")
    pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
    page = st.session_state.get("channel_page", 0)
    start = page * PAGE_SIZE
    visible = channels.iloc[start:start + PAGE_SIZE]
    rows = []
    for number, row in enumerate(visible.itertuples(), start=start + 1):
        name = escape(row.channel_title)
        url = escape(channel_link(row.channel_id))
        rows.append(
            f'<tr><td class="lab-number">{number}</td><td>{name}</td><td class="lab-number">{id_number(row.video_count)}</td>'
            f'<td><a href="{url}" target="_blank" rel="noopener noreferrer" '
            f'aria-label="Buka kanal {name} di YouTube">Buka Kanal</a></td></tr>'
        )
    st.html(
        '<div class="lab-table lab-directory"><table><thead><tr><th scope="col">No.</th>'
        '<th scope="col">Nama Kanal</th><th scope="col">Video</th><th scope="col">Tautan</th>'
        '</tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
    )
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.html(
            f'<p class="lab-page-range">Kanal <span class="lab-number">{start + 1}–{start + len(visible)}</span> '
            f'dari <span class="lab-number">{total}</span> · Halaman <span class="lab-number">{page + 1}</span> '
            f'dari <span class="lab-number">{pages}</span></p>'
        )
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
    videos: pd.DataFrame, channels: pd.DataFrame, membership: pd.DataFrame, manifest: dict,
) -> tuple[dict | None, pd.Series | None]:
    key = youtube_key()
    last_link = st.session_state.get("live_review", {}).get("link", "")
    st.session_state.setdefault("live_link", last_link)
    link = st.text_input(
        "Link YouTube", key="live_link", placeholder="https://youtu.be/…", max_chars=500, on_change=clear_live_review,
    )
    with st.container(horizontal=True, gap="xsmall"):
        submit = st.button("Tinjau Metadata", type="primary", key="review_link")
        st.button("Contoh dari data uji", on_click=use_example_link, args=(TEST_LINK_EXAMPLE_ID,))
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
            model = load_demo_model(videos, manifest)
            probability = float(predict_probabilities(model, features)[0]) if model is not None else None
            benchmark = historical_label(video, baseline, manifest["label_threshold"])
            st.session_state["live_result"] = (probability, benchmark)
    return video, baseline


def show_live_result(video: dict | None, baseline: pd.Series | None, threshold: float, label_threshold: float) -> None:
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
            show_label_scores("Nilai terhadap Patokan Kanal", benchmark["views"], benchmark["interactions"], label_threshold)
    if baseline is not None:
        show_channel_history(baseline)
        if video is not None:
            st.caption("Status terhadap patokan historis dapat berubah seiring bertambahnya penayangan dan interaksi.")


def show_demo(videos: pd.DataFrame, manifest: dict) -> None:
    st.html("""
        <section class="lab-hero">
            <h1>Klasifikasi Viralitas Video YouTube</h1>
            <p>Video bergenre <em>brainrot</em> dan horor anak</p>
        </section>
    """)
    threshold = float(manifest["decision_threshold"])
    label_threshold = float(manifest["label_threshold"])
    st.session_state.setdefault("demo_mode", st.session_state.get("last_mode", "Video Uji"))
    with st.container(key="lab_workbench"):
        input_panel, result_panel = st.columns([5, 7], gap="small")
        with input_panel:
            st.subheader("Masukan Video")
            mode = st.segmented_control(
                "Sumber video", ["Video Uji", "Link YouTube"], required=True, label_visibility="collapsed",
                width="stretch", key="demo_mode",
            )
            st.session_state["last_mode"] = mode
            if mode == "Video Uji":
                row = show_test_input(videos, manifest)
            else:
                try:
                    channels, membership = read_channel_data(manifest["source_videos"], manifest["analysis_videos"])
                except (FileNotFoundError, ValueError):
                    st.error("Data kanal belum lengkap atau belum bisa dibaca.")
                    st.stop()
                record, baseline = show_live_input(videos, channels, membership, manifest)
        with result_panel:
            if mode == "Video Uji":
                show_test_result(row, threshold, label_threshold)
            else:
                show_live_result(record, baseline, threshold, label_threshold)
    if mode == "Link YouTube":
        show_channel_table(channels)


try:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    videos = read_videos()
except (FileNotFoundError, ValueError):
    st.error("Data demo belum lengkap atau belum bisa dibaca.")
    st.stop()

show_demo(videos, manifest)
