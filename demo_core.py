"""Fitur penelitian, patokan kanal, inferensi, dan YouTube Data API."""

import json
import math
import re
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


FEATURE_DATE = pd.Timestamp("2026-01-01T00:00:00Z")
SNAPSHOT_DATE = "19 Juni 2026"
MODEL_NAME = "RandomForest__snapshot__original"
MODEL_FILE = MODEL_NAME + ".joblib"
MODEL_SHA256 = "0fb46dfc884df04a10207c2c3e7932eaa34db5856b629b7226f44ba49d679df7"
CHANNEL_STATS = ["channel_subscriber_count", "channel_total_views", "channel_video_count"]
FEATURES = [
    "duration_seconds", "video_age_days", "title_length", "description_length",
    "tag_count", *CHANNEL_STATS, "has_description", "has_tags",
    "publish_month", "publish_dayofweek",
]
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
CHANNEL_ID = re.compile(r"UC[A-Za-z0-9_-]{22}")
DURATION = re.compile(
    r"P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?"
    r"(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?"
)


class DemoError(Exception):
    """Pesan singkat yang aman ditampilkan pada aplikasi."""


def feature_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Bangun 12 fitur dalam urutan yang dipakai notebook penelitian."""
    published = pd.to_datetime(rows["published_at"], utc=True, format="mixed")
    title = rows["title"].fillna("").astype(str)
    description = rows["description"].fillna("").astype(str)
    tags = rows["tags"].fillna("").astype(str)
    result = pd.DataFrame(index=rows.index)
    result["duration_seconds"] = pd.to_numeric(rows["duration_seconds"])
    result["video_age_days"] = (FEATURE_DATE - published).dt.days.clip(lower=1)
    result["title_length"] = title.str.len()
    result["description_length"] = description.str.len()
    result["tag_count"] = tags.map(lambda value: sum(bool(tag.strip()) for tag in value.split("|")))
    for column in CHANNEL_STATS:
        numeric = pd.to_numeric(rows[column], errors="coerce")
        result[column] = numeric.where(np.isfinite(numeric) & numeric.ge(0))
    result["has_description"] = description.str.strip().ne("").astype(int)
    result["has_tags"] = tags.str.strip().ne("").astype(int)
    result["publish_month"] = published.dt.month
    result["publish_dayofweek"] = published.dt.dayofweek
    return result[FEATURES]


def video_id_from_link(value: str) -> str:
    try:
        link = urlsplit(value.strip())
        host = link.hostname
    except ValueError:
        raise DemoError("Masukkan tautan video YouTube yang valid.") from None

    parts = link.path.strip("/").split("/")
    video_id = ""
    if link.scheme in {"https", "http"} and not link.username and not link.password:
        if host == "youtu.be" and len(parts) == 1:
            video_id = parts[0]
        if host in {"www.youtube.com", "youtube.com", "m.youtube.com"}:
            if parts == ["watch"]:
                video_id = parse_qs(link.query).get("v", [""])[0]
            elif len(parts) == 2 and parts[0] in {"shorts", "live", "embed"}:
                video_id = parts[1]
    if not VIDEO_ID.fullmatch(video_id):
        raise DemoError("Masukkan tautan satu video YouTube, misalnya tautan watch, Shorts, atau youtu.be.")
    return video_id


def channel_link(channel_id: str) -> str:
    if not CHANNEL_ID.fullmatch(channel_id):
        raise ValueError("ID kanal tidak valid.")
    return "https://www.youtube.com/channel/" + channel_id


def duration_seconds(value: object) -> float:
    match = DURATION.fullmatch(value) if isinstance(value, str) else None
    if match:
        units = {key: float(amount or 0) for key, amount in match.groupdict().items()}
        seconds = units["days"] * 86400 + units["hours"] * 3600 + units["minutes"] * 60 + units["seconds"]
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    raise DemoError("Durasi video belum tersedia atau masih nol. Pilih video yang sudah bisa ditonton.")


def api_item(endpoint: str, query: dict, api_key: str) -> dict:
    url = "https://www.googleapis.com/youtube/v3/" + endpoint + "?" + urlencode(query)
    request = Request(url, headers={"X-Goog-Api-Key": api_key})
    try:
        with urlopen(request, timeout=12) as response:
            data = json.load(response)
    except HTTPError as exc:
        if exc.code in {400, 401, 403, 429}:
            raise DemoError("YouTube menolak permintaan. Periksa API key, akses YouTube Data API v3, dan kuota.") from None
        raise DemoError("YouTube API sedang bermasalah. Coba lagi sebentar.") from None
    except (URLError, TimeoutError, ValueError):
        raise DemoError("Metadata YouTube belum bisa diambil. Periksa koneksi lalu coba lagi.") from None
    if not isinstance(data, dict) or not isinstance(data.get("items", []), list):
        raise DemoError("Respons YouTube tidak bisa dibaca. Coba lagi sebentar.")
    items = data.get("items", [])
    if not items:
        noun = "Video" if endpoint == "videos" else "Kanal"
        raise DemoError(noun + " tidak ditemukan atau metadata publiknya tidak tersedia.")
    if not isinstance(items[0], dict):
        raise DemoError("Respons YouTube tidak bisa dibaca. Coba lagi sebentar.")
    return items[0]


def count_value(stats: dict, field: str) -> int | None:
    try:
        count = int(stats[field])
    except (KeyError, TypeError, ValueError):
        return None
    return count if count >= 0 else None


def text_value(values: dict, field: str, fallback: str = "") -> str:
    value = values.get(field)
    return value if isinstance(value, str) and value else fallback


def fetch_video(video_id: str, api_key: str, research_channels: frozenset[str]) -> dict:
    """Ambil metadata video dari YouTube Data API berdasarkan ID yang sudah tervalidasi."""
    video = api_item("videos", {
        "id": video_id,
        "part": "snippet,contentDetails,statistics",
        "fields": "items(id,snippet(channelId,channelTitle,title,description,tags,publishedAt),"
                  "contentDetails(duration),statistics(viewCount,likeCount,commentCount))",
    }, api_key)
    snippet = video.get("snippet")
    if not isinstance(snippet, dict):
        raise DemoError("Informasi dasar video belum tersedia. Coba video lain.")
    channel_id = snippet.get("channelId")
    if not isinstance(channel_id, str) or channel_id not in research_channels:
        raise DemoError("Video ini berasal dari kanal di luar daftar penelitian. Pilih video dari salah satu kanal di tabel.")
    details = video.get("contentDetails")
    seconds = duration_seconds(details.get("duration") if isinstance(details, dict) else None)
    try:
        published_at = snippet["publishedAt"]
        if not isinstance(published_at, str):
            raise TypeError("Tanggal harus berupa teks.")
        published = pd.to_datetime(published_at, utc=True)
    except (KeyError, TypeError, ValueError):
        raise DemoError("Tanggal unggah video tidak tersedia.") from None
    if pd.isna(published):
        raise DemoError("Tanggal unggah video tidak tersedia.")
    channel = api_item("channels", {
        "id": channel_id, "part": "statistics",
        "fields": "items(statistics(subscriberCount,viewCount,videoCount))",
    }, api_key)
    current_channel = channel.get("statistics", {})
    values = [count_value(current_channel, field) for field in ("subscriberCount", "viewCount", "videoCount")]
    video_stats = video.get("statistics")
    if not isinstance(video_stats, dict):
        video_stats = {}
    tags = snippet.get("tags")
    if not isinstance(tags, list):
        tags = []
    return {
        "video_id": video_id,
        "channel_id": channel_id,
        "title": text_value(snippet, "title", "Video tanpa judul"),
        "channel_title": text_value(snippet, "channelTitle", "Kanal penelitian"),
        "description": text_value(snippet, "description"),
        "tags": "|".join(tag for tag in tags if isinstance(tag, str)),
        "published_at": published.isoformat(),
        "duration_seconds": seconds,
        **dict(zip(CHANNEL_STATS, (value if value is not None else 0 for value in values))),
        "missing_channel_stats": any(value is None for value in values),
        "view_count": count_value(video_stats, "viewCount"),
        "like_count": count_value(video_stats, "likeCount"),
        "comment_count": count_value(video_stats, "commentCount"),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


def historical_label(video: dict, baseline: pd.Series, threshold: float) -> dict | None:
    counts = [video[field] for field in ("view_count", "like_count", "comment_count")]
    if any(value is None for value in counts):
        return None
    views, likes, comments = counts
    z_scores = {}
    for name, count in (("views", views), ("interactions", likes + comments)):
        mean = float(baseline["mean_log_" + name])
        sd = float(baseline["sd_log_" + name])
        z_scores[name] = (math.log1p(count) - mean) / sd if sd > 0 else 0.0
    return {**z_scores, "label": int(all(value > threshold for value in z_scores.values()))}


def predict_probabilities(model, features: pd.DataFrame) -> np.ndarray:
    positive = list(model.classes_).index(1)
    probability = np.asarray(model.predict_proba(features[FEATURES]))[:, positive]
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Model memberikan probabilitas di luar rentang.")
    return probability


def load_verified_model(path: Path, manifest: dict, test: pd.DataFrame):
    """Hanya baca artefak lokal dari eksperimen yang dimiliki peneliti."""
    import joblib

    payload = path.read_bytes()
    if sha256(payload).hexdigest() != MODEL_SHA256:
        raise ValueError("Checksum artefak model berbeda.")
    bundle = joblib.load(BytesIO(payload))
    if list(bundle["features"]) != FEATURES:
        raise ValueError("Urutan fitur model berbeda.")
    threshold = float(manifest["decision_threshold"])
    if not math.isclose(float(bundle["threshold"]), threshold, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Ambang keputusan berbeda dari laporan.")
    if bundle["config"]["data_sha256"] != manifest["source_sha256"]:
        raise ValueError("Model berasal dari dataset yang berbeda.")

    model = bundle["model"]
    positions = np.linspace(0, len(test) - 1, num=min(32, len(test)), dtype=int)
    near_threshold = (test["probability"] - threshold).abs().nsmallest(8).index
    sample = pd.concat([test.iloc[positions], test.loc[near_threshold]]).drop_duplicates(subset="video_id")
    probability = predict_probabilities(model, sample)
    if not np.allclose(probability, sample["probability"], rtol=1e-8, atol=1e-10):
        raise ValueError("Probabilitas model berbeda dari hasil eksperimen.")
    if not np.array_equal((probability >= threshold).astype(int), sample["prediction"].to_numpy()):
        raise ValueError("Kelas prediksi berbeda dari hasil eksperimen.")
    return model
