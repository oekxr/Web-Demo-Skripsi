"""Muat dan validasi berkas yang dipakai demo tanpa bergantung pada Streamlit."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from demo_core import CHANNEL_ID, FEATURE_DATE, FEATURES, MODEL_NAME, VIDEO_ID


def read_manifest(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Format manifest tidak valid.")
    counts = ("source_videos", "analysis_videos", "analysis_channels", "test_videos", "test_channels", "test_positives")
    if any(type(manifest.get(key)) is not int or manifest[key] < 1 for key in counts):
        raise ValueError("Jumlah data manifest tidak valid.")
    if (
        manifest.get("feature_names") != FEATURES
        or manifest.get("model_name") != MODEL_NAME
        or manifest.get("reference_date") != FEATURE_DATE.isoformat().replace("+00:00", "Z")
    ):
        raise ValueError("Manifest tidak cocok dengan definisi model penelitian.")
    decision = manifest.get("decision_threshold")
    label = manifest.get("label_threshold")
    if not (
        type(decision) in (float, int) and math.isfinite(decision) and 0 < decision <= 1
        and type(label) in (float, int) and math.isfinite(label) and label > 0
    ):
        raise ValueError("Ambang pada manifest tidak valid.")
    return manifest


def read_test_videos(directory: Path, manifest: dict) -> pd.DataFrame:
    fields = ["video_id", "channel_id", "title", "channel_title", "published_at",
              "label", "prediction", "probability", "z_views", "z_interactions", *FEATURES]
    videos = pd.read_csv(directory / "test_videos.csv", usecols=fields, keep_default_na=False,
                         dtype={"video_id": str, "channel_id": str, "title": str, "channel_title": str})
    videos = videos.set_index("video_id", drop=False, verify_integrity=True)
    if not videos["video_id"].str.fullmatch(VIDEO_ID).all() or not videos["channel_id"].str.fullmatch(CHANNEL_ID).all():
        raise ValueError("ID video uji atau kanal tidak valid.")
    numeric = ["label", "prediction", "probability", "z_views", "z_interactions", *FEATURES]
    videos[numeric] = videos[numeric].apply(pd.to_numeric)
    if (
        len(videos) != manifest["test_videos"]
        or videos["channel_id"].nunique() != manifest["test_channels"]
        or videos["label"].sum() != manifest["test_positives"]
        or not np.isfinite(videos[numeric]).all().all()
        or pd.to_datetime(videos["published_at"], utc=True, errors="coerce", format="mixed").isna().any()
        or not videos["publish_month"].isin(range(1, 13)).all()
        or not videos["publish_dayofweek"].isin(range(7)).all()
        or not videos["duration_seconds"].gt(0).all()
        or not videos["probability"].between(0, 1).all()
        or not videos["label"].isin([0, 1]).all()
        or not videos["prediction"].eq(videos["probability"].ge(manifest["decision_threshold"])).all()
        or not videos["label"].eq(
            videos["z_views"].gt(manifest["label_threshold"]) & videos["z_interactions"].gt(manifest["label_threshold"])
        ).all()
    ):
        raise ValueError("Isi data uji berbeda dari manifest atau aturan eksperimen.")
    videos["picker_label"] = videos["title"] + " · " + videos["channel_title"] + " · " + videos["video_id"]
    return videos


def read_channel_data(directory: Path, manifest: dict, test_channels: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats = ["mean_log_views", "sd_log_views", "mean_log_interactions", "sd_log_interactions"]
    channels = pd.read_csv(directory / "channel_baselines.csv", keep_default_na=False,
                           usecols=["channel_id", "channel_title", "video_count", "viral_count", *stats],
                           dtype={"channel_id": str, "channel_title": str}).set_index(
                               "channel_id", drop=False, verify_integrity=True)
    membership = pd.read_csv(directory / "video_membership.csv", usecols=["video_id", "channel_id", "in_analysis"],
                             dtype={"video_id": str, "channel_id": str}).set_index("video_id", verify_integrity=True)
    analyzed = membership.loc[membership["in_analysis"].eq(1), "channel_id"]
    counts = analyzed.value_counts()
    channels[["video_count", "viral_count", *stats]] = channels[["video_count", "viral_count", *stats]].apply(pd.to_numeric)
    count_columns = channels[["video_count", "viral_count"]]
    if (
        len(channels) != manifest["analysis_channels"]
        or len(membership) != manifest["source_videos"]
        or len(analyzed) != manifest["analysis_videos"]
        or not membership["in_analysis"].isin([0, 1]).all()
        or not membership.index.to_series().str.fullmatch(VIDEO_ID).all()
        or not membership["channel_id"].str.fullmatch(CHANNEL_ID, na=False).all()
        or not channels["channel_id"].str.fullmatch(CHANNEL_ID).all()
        or set(counts.index) != set(channels.index)
        or not np.isfinite(channels[["video_count", "viral_count", *stats]]).all().all()
        or not count_columns.mod(1).eq(0).all().all()
        or not channels[["sd_log_views", "sd_log_interactions"]].ge(0).all().all()
        or not count_columns["video_count"].eq(counts.reindex(channels.index)).all()
        or not count_columns["viral_count"].between(0, count_columns["video_count"]).all()
        or not analyzed.reindex(test_channels.index).eq(test_channels).all()
    ):
        raise ValueError("Patokan kanal atau indeks keanggotaan berbeda dari manifest.")
    return channels, membership


def read_model_evaluation(directory: Path, manifest: dict) -> dict | None:
    counts = ["tn", "fp", "fn", "tp"]
    metrics = ["precision", "recall", "average_precision"]
    try:
        records = pd.read_csv(directory / "test_results.csv", usecols=["name", *counts, *metrics])
        result = pd.to_numeric(records.set_index("name", verify_integrity=True).loc[MODEL_NAME])
    except (OSError, ValueError, KeyError):
        return None
    if (
        not np.isfinite(result).all()
        or not result[counts].ge(0).all()
        or not result[counts].mod(1).eq(0).all()
        or not result[metrics].between(0, 1).all()
        or result[counts].sum() != manifest["test_videos"]
        or result["fn"] + result["tp"] != manifest["test_positives"]
    ):
        return None
    return result.to_dict()
