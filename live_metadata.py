"""Akses YouTube dengan cache terbatas dan anggaran permintaan satu proses."""

from collections import deque
from threading import Lock
from time import monotonic

import streamlit as st

from demo_core import DemoError, fetch_video


CACHE_TTL = 60
REVIEWS_PER_MINUTE = 20
REVIEWS_PER_DAY = 3000
SESSION_VIDEOS_PER_MINUTE = 6
DAY_SECONDS = 24 * 60 * 60


class ReviewBudget:
    def __init__(self) -> None:
        self._requests: deque[float] = deque()
        self._lock = Lock()

    def reserve(self) -> None:
        with self._lock:
            now = monotonic()
            while self._requests and now - self._requests[0] >= DAY_SECONDS:
                self._requests.popleft()
            if len(self._requests) >= REVIEWS_PER_DAY:
                raise DemoError("Batas harian peninjauan metadata tercapai. Gunakan Video Uji atau coba lagi besok.")
            if len(self._requests) >= REVIEWS_PER_MINUTE:
                if now - self._requests[-REVIEWS_PER_MINUTE] < 60:
                    raise DemoError("Terlalu banyak tinjauan saat ini. Coba lagi dalam satu menit.")
            self._requests.append(now)


def reserve_session_review(video_id: str) -> None:
    now = monotonic()
    recent = {key: timestamp for key, timestamp in st.session_state.get("recent_live_videos", {}).items()
              if now - timestamp < 60}
    if video_id in recent:
        return
    if len(recent) >= SESSION_VIDEOS_PER_MINUTE:
        raise DemoError("Batas sesi tercapai. Coba lagi dalam satu menit atau gunakan Video Uji.")
    recent[video_id] = now
    st.session_state["recent_live_videos"] = recent


@st.cache_resource(show_spinner=False)
def review_budget() -> ReviewBudget:
    return ReviewBudget()


@st.cache_data(ttl=CACHE_TTL, max_entries=128, show_spinner=False)
def review_video(video_id: str, api_key: str, research_channels: frozenset[str]) -> dict:
    review_budget().reserve()
    return fetch_video(video_id, api_key, research_channels)
