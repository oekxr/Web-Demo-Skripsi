"""Siapkan data web dari hasil eksperimen penelitian yang sudah selesai."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from demo_core import CHANNEL_ID, FEATURES, MODEL_NAME, SNAPSHOT_DATE, VIDEO_ID, feature_frame


LABEL_INPUTS = ["view_count", "like_count", "comment_count"]
CLEAN_COLUMNS = [
    "video_id", "channel_id", "channel_title", "title", "description", "tags",
    "published_at", "duration_seconds", *LABEL_INPUTS,
    "channel_subscriber_count", "channel_total_views", "channel_video_count",
]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def clean_snapshot(raw: pd.DataFrame, config: dict) -> pd.DataFrame:
    for column, pattern in (("video_id", VIDEO_ID), ("channel_id", CHANNEL_ID)):
        raw[column] = raw[column].str.strip()
        require(raw[column].str.fullmatch(pattern, na=False).all(), "ID video atau kanal tidak valid.")
    clean = raw.drop_duplicates(subset=CLEAN_COLUMNS).copy()
    require(not clean["video_id"].duplicated().any(), "Terdapat metadata berbeda untuk ID video yang sama.")
    for column in ["duration_seconds", *LABEL_INPUTS]:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    require(
        np.isfinite(clean[LABEL_INPUTS]).all().all() and clean[LABEL_INPUTS].ge(0).all().all(),
        "Terdapat penayangan atau interaksi yang tidak valid.",
    )
    clean["published_at"] = pd.to_datetime(clean["published_at"], utc=True, errors="coerce", format="mixed")
    eligible = (
        clean["published_at"].ge(pd.Timestamp(config["start_date"]))
        & clean["published_at"].lt(pd.Timestamp(config["end_date_exclusive"]))
        & np.isfinite(clean["duration_seconds"])
        & clean["duration_seconds"].gt(0)
        & clean["view_count"].gt(0)
    )
    return clean.loc[eligible].reset_index(drop=True)


def export_evaluation(results: Path, test: pd.DataFrame, output: Path) -> None:
    stored_metrics = pd.read_csv(results / "test_results.csv")
    permutation = pd.read_csv(results / "block_permutation_summary.csv")
    reference = test.set_index("video_id")["label"]
    details = {}
    for scenario in stored_metrics.itertuples():
        scores = pd.read_csv(results / f"test_predictions_{scenario.name}.csv").set_index("video_id", verify_integrity=True)
        require(
            len(scores) == len(reference) and scores["y"].eq(reference.reindex(scores.index)).all(),
            f"Label data uji berbeda pada {scenario.name}.",
        )
        actual, probability = scores["y"], scores["probability"]
        predicted = probability.ge(scenario.threshold)
        require(
            np.array_equal(predicted, scores["prediction"].astype(bool))
            and confusion_matrix(actual, predicted, labels=[0, 1]).ravel().tolist()
            == [scenario.tn, scenario.fp, scenario.fn, scenario.tp]
            and np.isclose(average_precision_score(actual, probability), scenario.average_precision)
            and np.isclose(roc_auc_score(actual, probability), scenario.roc_auc),
            f"Evaluasi tidak cocok dengan prediksi tersimpan pada {scenario.name}.",
        )
        precision, recall, _ = precision_recall_curve(actual, probability, drop_intermediate=True)
        fpr, tpr, _ = roc_curve(actual, probability)
        effects = permutation.loc[permutation["name"].eq(scenario.name), ["block", "permutation", "mean"]]
        details[scenario.name] = {
            "pr": np.column_stack((recall[::-1], precision[::-1])).round(6).tolist(),
            "roc": np.column_stack((fpr, tpr)).round(6).tolist(),
            "permutation": effects.to_dict(orient="records"),
        }
    output.write_text(json.dumps(details, separators=(",", ":")) + "\n", encoding="utf-8")


def prepare(repo: Path, destination: Path, export_folder: Path | None = None) -> None:
    results = repo / "hasil"
    source = (export_folder or repo / "data") / "dataset_gabungan_final.csv"
    summary = (export_folder or results) / "test_results.csv"
    config = read_json(results / "configuration.json")
    run = read_json(results / "run_summary.json")
    decision = next(row for row in read_json(results / "model_decisions.json") if row["name"] == MODEL_NAME)
    with source.open("rb") as file:
        source_sha = hashlib.file_digest(file, "sha256").hexdigest()
    require(source_sha == config["data_sha256"] == run["data_sha256"], "CSV sumber berbeda dari eksperimen.")
    require(run["selected_before_test"] == MODEL_NAME and run["mode"] == "full", "Model pilihan atau mode berbeda.")
    require(config["feature_sets"]["snapshot"] == FEATURES, "Urutan fitur berbeda dari eksperimen.")

    raw = pd.read_csv(source, usecols=CLEAN_COLUMNS, dtype={"video_id": str, "channel_id": str})
    clean = clean_snapshot(raw, config)
    clean["log_views"] = np.log1p(clean["view_count"])
    clean["log_interactions"] = np.log1p(clean["like_count"] + clean["comment_count"])
    grouped = clean.groupby("channel_id")
    channels = grouped.agg(
        channel_title=("channel_title", "first"),
        video_count=("video_id", "size"),
        mean_log_views=("log_views", "mean"),
        sd_log_views=("log_views", lambda values: values.std(ddof=0)),
        mean_log_interactions=("log_interactions", "mean"),
        sd_log_interactions=("log_interactions", lambda values: values.std(ddof=0)),
    ).reset_index()
    channels["channel_title"] = channels["channel_title"].fillna("Kanal tanpa nama")
    for name in ("views", "interactions"):
        values = clean["log_" + name]
        mean = clean["channel_id"].map(channels.set_index("channel_id")["mean_log_" + name])
        sd = clean["channel_id"].map(channels.set_index("channel_id")["sd_log_" + name])
        clean["z_" + name] = (values - mean).div(sd.where(sd.gt(0))).fillna(0)
    z_threshold = float(config["label_threshold"])
    clean["label"] = (clean["z_views"].gt(z_threshold) & clean["z_interactions"].gt(z_threshold)).astype(int)
    require((len(clean), len(channels), int(clean["label"].sum())) == (38929, 218, 712), "Jumlah data bersih berbeda.")
    viral_by_channel = clean.groupby("channel_id")["label"].sum()
    channels["viral_count"] = channels["channel_id"].map(viral_by_channel).astype(int)
    membership = raw[["video_id", "channel_id"]].drop_duplicates(subset="video_id").copy()
    membership["in_analysis"] = membership["video_id"].isin(clean["video_id"]).astype(int)
    require((len(membership), int(membership["in_analysis"].sum())) == (38963, 38929), "Indeks dataset berbeda.")

    predictions = pd.read_csv(results / f"test_predictions_{MODEL_NAME}.csv")
    labeled_test = predictions.merge(clean, on=["video_id", "channel_id"], validate="one_to_one")
    require(
        (len(predictions), len(labeled_test), labeled_test["channel_id"].nunique(), int(labeled_test["y"].sum()))
        == (7639, 7639, 44, 149),
        "Komposisi data uji berbeda dari BAB III.",
    )
    require(np.array_equal(labeled_test["y"], labeled_test["label"]), "Label hitung ulang berbeda dari eksperimen.")
    threshold = float(decision["threshold"])
    require(
        np.array_equal(labeled_test["probability"].ge(threshold), labeled_test["prediction"].astype(bool)),
        "Prediksi tersimpan berbeda dari ambang eksperimen.",
    )
    features = feature_frame(labeled_test)
    labeled_test["title"] = labeled_test["title"].fillna("Video tanpa judul")
    labeled_test["channel_title"] = labeled_test["channel_title"].fillna("Kanal tanpa nama")
    metadata = [
        "video_id", "channel_id", "title", "channel_title", "published_at",
        "label", "prediction", "probability", "z_views", "z_interactions",
    ]
    test = pd.concat([labeled_test[metadata], features], axis=1)
    test = test.sort_values("title", key=lambda series: series.str.casefold())
    channels = channels.sort_values("channel_title", key=lambda series: series.str.casefold())

    require(summary.read_bytes() == (results / "test_results.csv").read_bytes(), "Ringkasan metrik berbeda dari eksperimen.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=destination.parent) as temp:
        staged = Path(temp)
        test.to_csv(staged / "test_videos.csv", index=False)
        channels.to_csv(staged / "channel_baselines.csv", index=False)
        membership.to_csv(staged / "video_membership.csv", index=False)
        shutil.copyfile(summary, staged / "test_results.csv")
        export_evaluation(results, test, staged / "evaluation_details.json")
        (staged / "manifest.json").write_text(json.dumps({
            "source_sha256": source_sha,
            "snapshot_date": SNAPSHOT_DATE,
            "model_name": MODEL_NAME,
            "feature_names": FEATURES,
            "source_videos": len(membership),
            "analysis_videos": len(clean),
            "analysis_channels": len(channels),
            "test_videos": len(test),
            "test_channels": test["channel_id"].nunique(),
            "test_positives": int(test["label"].sum()),
            "decision_threshold": threshold,
            "label_threshold": z_threshold,
            "reference_date": config["reference_date"],
            "versions": config["versions"],
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        destination.mkdir(exist_ok=True)
        # Publish the manifest after all files have been generated and verified.
        for path in sorted(staged.iterdir(), key=lambda path: path.name == "manifest.json"):
            path.replace(destination / path.name)
    print(f"Disiapkan {len(test):,} video uji dan {len(channels)} patokan kanal dari {len(clean):,} video bersih.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Folder repositori lampiran penelitian.")
    parser.add_argument("--export-folder", type=Path, help="Folder penyedia dataset sumber dan test_results.csv.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    arguments = parser.parse_args()
    prepare(arguments.source, arguments.output, arguments.export_folder)
