import logging
import os
from random import choice
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from demo_core import (
    FEATURE_DATE, MODEL_FILE, SNAPSHOT_DATE, DemoError, channel_link,
    feature_frame, historical_label, load_verified_model, predict_probabilities,
    video_id_from_link,
)
from demo_data import read_channel_data, read_manifest, read_model_evaluation, read_test_videos
from demo_panels import (
    date_text, id_number, prediction_panel, show_channel_history, show_label_scores, show_metadata,
)
from live_metadata import reserve_session_review, review_video
from video_picker import PICKER_KEY, QUERY_LIMIT, show_video_picker

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / MODEL_FILE
PAGE_SIZE = 10
VIDEO_PICKER_PAGE_SIZE = 96
TEST_LABEL_FILTERS = ("Viral", "Tidak viral")
TEST_LINK_EXAMPLE_ID = "GCQi1KaQxUY"
CLASSIFICATION_EXAMPLES = (
    ("Prediksi tepat", TEST_LINK_EXAMPLE_ID),
    ("Positif palsu", "Ivufd7WnNUk"),
    ("Negatif palsu", "Ra1-jNpYxIU"),
)
LOG = logging.getLogger(__name__)

st.set_page_config(page_title="Klasifikasi Viralitas Video YouTube", layout="wide")
st.html(ROOT / "styles.css")
# Streamlit serves an English document shell. This script is a fixed literal.
st.html('<script>document.documentElement.lang = "id";</script>', unsafe_allow_javascript=True)


load_manifest = st.cache_data(show_spinner=False)(read_manifest)
load_videos = st.cache_data(show_spinner=False)(read_test_videos)
load_channels = st.cache_data(show_spinner=False)(read_channel_data)
load_evaluation = st.cache_data(show_spinner=False)(read_model_evaluation)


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
        secret = st.secrets.get("YOUTUBE_API_KEY", "")
        return secret.strip() if isinstance(secret, str) else ""
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return ""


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
        return

    st.session_state["test_filter"] = None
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
        st.session_state["test_query"] = value.strip()[:QUERY_LIMIT]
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
    reset_test_selection()
    st.session_state["test_query"] = ""
    st.session_state["selected_test"] = video_id


def select_classification_example(video_id: str) -> None:
    open_test_video(video_id)
    st.session_state["predict_example"] = video_id


def show_test_input(videos: pd.DataFrame, manifest: dict) -> pd.Series | None:
    with st.expander("Contoh klasifikasi", key="classification_examples"):
        with st.container(horizontal=True, gap="xsmall"):
            for label, video_id in CLASSIFICATION_EXAMPLES:
                st.button(label, key="example_" + video_id, disabled=video_id not in videos.index,
                          on_click=select_classification_example, args=(video_id,))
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
    count = f"{id_number(total)} video ditemukan" if total else "Tidak ada video yang cocok."
    show_video_picker(
        key=PICKER_KEY, on_choice_change=handle_video_choice,
        data={
            "query": query,
            "queryLimit": QUERY_LIMIT,
            "selectedId": selected,
            "selectedLabel": filtered.at[selected, "picker_label"] if selected is not None else None,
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
    predict = st.button("Lihat Prediksi", key="test_predict", type="primary", width="stretch")
    example = st.session_state.pop("predict_example", None)
    if predict or example == selected:
        model = load_demo_model(videos, manifest)
        if model is not None:
            probability = float(predict_probabilities(model, videos.loc[[selected]])[0])
            prediction = int(probability >= manifest["decision_threshold"])
            source = "Dihitung dengan model penelitian."
        else:
            probability, prediction = float(row["probability"]), int(row["prediction"])
            source = "Hasil prediksi dari eksperimen."
        st.session_state["test_result"] = (selected, probability, prediction, source)
    return row


def show_test_result(row: pd.Series | None, threshold: float, label_threshold: float, evaluation: dict | None) -> None:
    saved = st.session_state.get("test_result")
    if row is None or not saved or saved[0] != row["video_id"]:
        prediction_panel()
        return
    _, probability, prediction, source = saved
    prediction_panel(probability, prediction, int(row["label"]), threshold, "Label Penelitian", source,
                     "Label dari data uji", evaluation=evaluation)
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
    st.session_state["review_example"] = True


def review_live_link(link: str, key: str, research_channels: frozenset[str]) -> dict:
    review = {}
    try:
        review["video_id"] = video_id_from_link(link)
        if key:
            reserve_session_review(review["video_id"])
            with st.spinner("Mengambil metadata video dan kanal…"):
                review["video"] = review_video(review["video_id"], key, research_channels)
    except DemoError as exc:
        review["error"] = str(exc)
    return review


def show_membership(video_id: str, videos: pd.DataFrame, membership: pd.DataFrame) -> str | None:
    if video_id not in membership.index:
        st.caption("Video ini belum tercatat dalam data penelitian.")
        return None
    record = membership.loc[video_id]
    if not record["in_analysis"]:
        st.warning("Video tercatat pada data awal dan tersisih saat pembersihan data.")
    elif video_id in videos.index:
        st.info("Video ini termasuk dalam data uji. Tinjauan ini menggunakan metadata YouTube saat diperiksa.")
        st.button("Buka di Video Uji", on_click=open_test_video, args=(video_id,))
    else:
        st.info("Video ini tercatat dalam data penelitian di luar data uji. Tinjauan ini menggunakan metadata YouTube saat diperiksa.")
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
        "Tautan YouTube", key="live_link", placeholder="https://youtu.be/…", max_chars=500, on_change=clear_live_review,
    )
    with st.container(horizontal=True, gap="xsmall"):
        submit = st.button("Tinjau Metadata", type="primary", key="review_link")
        st.button("Contoh dari data uji", on_click=use_example_link, args=(TEST_LINK_EXAMPLE_ID,))
    st.caption("Masukkan tautan video publik dari salah satu kanal penelitian.")
    if not key:
        st.info("Pengambilan metadata terkini memerlukan konfigurasi YouTube Data API.")
    review_example = st.session_state.pop("review_example", False)
    if submit or review_example:
        clear_live_review()
        st.session_state["live_review"] = {**review_live_link(link, key, frozenset(channels.index)), "link": link}

    review = st.session_state.get("live_review", {})
    video = review.get("video")
    video_id = review.get("video_id")
    archived_channel = show_membership(video_id, videos, membership) if video_id else None
    if "error" in review:
        st.error(review["error"])
        st.caption("Gunakan mode Video Uji jika metadata YouTube tidak tersedia.")
    channel_id = video["channel_id"] if video else archived_channel
    baseline = channels.loc[channel_id] if channel_id in channels.index else None
    if video is not None:
        features = feature_frame(pd.DataFrame([video]))
        checked = pd.Timestamp(video["checked_at"]).tz_convert("Asia/Jakarta")
        show_metadata(video, features.iloc[0], f"YouTube API · {date_text(checked)} {checked:%H:%M} WIB")
        if video["missing_channel_stats"]:
            st.caption("Statistik kanal yang tidak disediakan YouTube diberi nilai nol sesuai prosedur penelitian.")
        if pd.Timestamp(video["published_at"]) >= FEATURE_DATE:
            st.caption("Untuk video yang terbit sejak 1 Januari 2026, model menetapkan usia video sebesar satu hari.")
        if baseline is not None and st.button("Lihat Prediksi", key="live_predict", type="primary", width="stretch"):
            model = load_demo_model(videos, manifest)
            probability = float(predict_probabilities(model, features)[0]) if model is not None else None
            benchmark = historical_label(video, baseline, manifest["label_threshold"])
            st.session_state["live_result"] = (probability, benchmark)
    return video, baseline


def show_live_result(video: dict | None, baseline: pd.Series | None, threshold: float, label_threshold: float, evaluation: dict | None) -> None:
    saved = st.session_state.get("live_result") if video is not None else None
    if saved is None:
        prediction_panel()
    else:
        probability, benchmark = saved
        prediction = int(probability >= threshold) if probability is not None else None
        label = benchmark["label"] if benchmark is not None else None
        prediction_panel(
            probability, prediction, label, threshold, "Status terhadap Acuan Kanal",
            "Prediksi menggunakan metadata YouTube saat diperiksa.", "Statistik saat ini dibandingkan dengan acuan historis kanal",
            evaluation=evaluation, exploratory=True,
        )
        if benchmark is not None:
            show_label_scores("Nilai terhadap Acuan Kanal", benchmark["views"], benchmark["interactions"], label_threshold)
    if baseline is not None:
        show_channel_history(baseline)
        if video is not None:
            st.caption("Status terhadap acuan historis dapat berubah seiring bertambahnya penayangan dan interaksi.")


def show_demo(videos: pd.DataFrame, manifest: dict) -> None:
    st.html("""
        <section class="lab-hero">
            <h1>Klasifikasi Viralitas Video YouTube</h1>
            <p>Analisis viralitas relatif pada video YouTube bergenre <em>brainrot</em> dan horor anak.</p>
        </section>
    """)
    threshold = float(manifest["decision_threshold"])
    label_threshold = float(manifest["label_threshold"])
    evaluation = load_evaluation(DATA, manifest)
    st.session_state.setdefault("demo_mode", "Video Uji")
    # Save the filter across reruns where its widget is not displayed.
    st.session_state["test_filter"] = st.session_state.get("test_filter")
    with st.container(key="lab_workbench"):
        input_panel, result_panel = st.columns([5, 7], gap="small")
        with input_panel:
            st.subheader("Analisis Video")
            mode = st.segmented_control(
                "Sumber video", ["Video Uji", "Tautan YouTube"], required=True, label_visibility="collapsed",
                width="stretch", key="demo_mode",
            )
            if mode == "Video Uji":
                row = show_test_input(videos, manifest)
            else:
                try:
                    channels, membership = load_channels(DATA, manifest, videos["channel_id"])
                except (OSError, ValueError, TypeError):
                    st.error("Data kanal penelitian belum dapat dimuat.")
                    st.stop()
                record, baseline = show_live_input(videos, channels, membership, manifest)
        with result_panel:
            if mode == "Video Uji":
                show_test_result(row, threshold, label_threshold, evaluation)
            else:
                show_live_result(record, baseline, threshold, label_threshold, evaluation)
    if mode == "Tautan YouTube":
        show_channel_table(channels)


try:
    manifest = load_manifest(DATA)
    videos = load_videos(DATA, manifest)
except (OSError, ValueError, TypeError):
    st.error("Data penelitian belum dapat dimuat.")
    st.stop()

show_demo(videos, manifest)
