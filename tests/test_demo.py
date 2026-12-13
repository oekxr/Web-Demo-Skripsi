import json
import os
import unittest
from io import BytesIO
from urllib.error import HTTPError, URLError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, confusion_matrix
from streamlit.testing.v1 import AppTest

from demo_core import (
    FEATURES,
    MODEL_FILE,
    MODEL_NAME,
    DemoError,
    api_item,
    feature_frame,
    fetch_video,
    historical_label,
    load_verified_model,
    predict_probabilities,
    video_id_from_link,
)
from demo_data import read_channel_data, read_manifest, read_model_evaluation, read_test_videos
from live_metadata import ReviewBudget, reserve_session_review, review_budget, review_video


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXAMPLE_ID = "GCQi1KaQxUY"


class ResearchArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        cls.videos = pd.read_csv(DATA / "test_videos.csv")

    def test_snapshot_data_contract_rejects_mismatched_manifest(self):
        manifest = read_manifest(DATA)
        videos = read_test_videos(DATA, manifest)
        self.assertEqual(len(videos), manifest["test_videos"])
        channels, membership = read_channel_data(DATA, manifest, videos["channel_id"])
        self.assertEqual((len(channels), len(membership)), (218, 38963))
        self.assertEqual(read_model_evaluation(DATA, manifest)["fp"], 1693)
        with self.assertRaises(ValueError):
            read_test_videos(DATA, {**manifest, "test_videos": 1})
        with self.assertRaises(ValueError):
            read_channel_data(DATA, manifest, videos["channel_id"].shift())

    def test_all_test_predictions_match_the_saved_experiment(self):
        videos = self.videos
        manifest = self.manifest
        self.assertEqual(videos["video_id"].nunique(), manifest["test_videos"])
        self.assertEqual(videos["channel_id"].nunique(), manifest["test_channels"])
        self.assertEqual(videos["label"].sum(), manifest["test_positives"])
        self.assertEqual(manifest["feature_names"], FEATURES)
        model = load_verified_model(ROOT / "models" / MODEL_FILE, manifest, videos)
        probability = predict_probabilities(model, videos)
        self.assertEqual(len(probability), manifest["test_videos"])
        np.testing.assert_allclose(probability, videos["probability"], rtol=1e-8, atol=1e-10)
        predictions = probability >= manifest["decision_threshold"]
        np.testing.assert_array_equal(predictions, videos["prediction"])
        report = pd.read_csv(DATA / "test_results.csv").set_index("name").loc[MODEL_NAME]
        np.testing.assert_array_equal(
            confusion_matrix(videos["label"], predictions, labels=[0, 1]).ravel(),
            report[["tn", "fp", "fn", "tp"]].to_numpy(dtype=int),
        )
        self.assertAlmostEqual(
            average_precision_score(videos["label"], probability), report["average_precision"],
        )
        reconstructed_labels = videos["z_views"].gt(manifest["label_threshold"]) & videos[
            "z_interactions"
        ].gt(manifest["label_threshold"])
        np.testing.assert_array_equal(reconstructed_labels, videos["label"])

    def test_altered_artifact_is_rejected_before_joblib_load(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.joblib"
            path.write_bytes(b"Changed artifact")
            with patch("joblib.load") as load:
                with self.assertRaisesRegex(ValueError, "Checksum"):
                    load_verified_model(path, self.manifest, self.videos)
                load.assert_not_called()

    def test_historical_label_needs_both_z_scores_above_threshold(self):
        baseline = pd.Series({
            "mean_log_views": 0, "sd_log_views": 1,
            "mean_log_interactions": 0, "sd_log_interactions": 1,
        })
        video = {"view_count": 99, "like_count": 1, "comment_count": 0}
        self.assertEqual(historical_label(video, baseline, 2.0)["label"], 0)
        video["comment_count"] = 98
        self.assertEqual(historical_label(video, baseline, 2.0)["label"], 1)
        video["like_count"] = None
        self.assertIsNone(historical_label(video, baseline, 2.0))


class YouTubeReviewTests(unittest.TestCase):
    def setUp(self):
        review_video.clear()
        review_budget.clear()
        self.addCleanup(review_video.clear)
        self.addCleanup(review_budget.clear)

    def test_supported_url_forms_resolve_to_the_same_video(self):
        for url in (
            f"https://www.youtube.com/watch?v={EXAMPLE_ID}",
            f"https://youtu.be/{EXAMPLE_ID}?si=sample",
            f"https://youtube.com/shorts/{EXAMPLE_ID}",
            f"https://www.youtube.com/live/{EXAMPLE_ID}",
        ):
            with self.subTest(url=url):
                self.assertEqual(video_id_from_link(url), EXAMPLE_ID)
        with self.assertRaises(DemoError):
            video_id_from_link(f"https://example.com/watch?v={EXAMPLE_ID}")

    def test_partial_youtube_metadata_is_handled(self):
        video = {"snippet": {"channelId": "channel", "publishedAt": "2026-06-01T00:00:00Z"},
                 "contentDetails": {"duration": "PT10S"}}
        for malformed in (
            {"snippet": None},
            {**video, "contentDetails": {"duration": None}},
            {**video, "snippet": {"channelId": "channel", "publishedAt": []}},
        ):
            with patch("demo_core.api_item", return_value=malformed) as api:
                with self.assertRaises(DemoError):
                    fetch_video(EXAMPLE_ID, "fixture", frozenset({"channel"}))
                self.assertEqual(api.call_count, 1)
        with patch("demo_core.api_item", side_effect=[{**video, "statistics": None}, {}]):
            result = fetch_video(EXAMPLE_ID, "fixture", frozenset({"channel"}))
            self.assertTrue(result["missing_channel_stats"])
            self.assertIsNone(result["comment_count"])

    def test_api_key_is_sent_as_header_and_expected_errors_are_friendly(self):
        with patch('demo_core.urlopen', return_value=BytesIO(b'{"items": [{}]}')) as request:
            api_item("videos", {"id": EXAMPLE_ID}, "fixture-secret")
            outbound = request.call_args.args[0]
            self.assertNotIn("fixture-secret", outbound.full_url)
            self.assertEqual(outbound.get_header("X-goog-api-key"), "fixture-secret")
        for error in (HTTPError("https://example.invalid", 403, "quota", None, None), URLError("timeout")):
            with patch("demo_core.urlopen", side_effect=error):
                with self.assertRaises(DemoError):
                    api_item("videos", {"id": EXAMPLE_ID}, "fixture-secret")

    def test_session_budget_allows_reopening_and_resets(self):
        state = {}
        with patch("live_metadata.st.session_state", state), patch("live_metadata.monotonic", return_value=0) as clock:
            for video in range(6):
                reserve_session_review(str(video))
            reserve_session_review("0")
            with self.assertRaises(DemoError):
                reserve_session_review("another")
            clock.return_value = 60
            reserve_session_review("another")

    def test_repeated_video_review_reuses_cached_metadata(self):
        args = (EXAMPLE_ID, "fixture-key", frozenset({"research-channel"}))
        with patch("live_metadata.fetch_video", return_value={"title": "Fixture"}) as fetch:
            self.assertEqual(review_video(*args), review_video(*args))
            fetch.assert_called_once_with(*args)

    def test_budget_enforces_minute_and_day_windows(self):
        with (
            patch("live_metadata.REVIEWS_PER_MINUTE", 2),
            patch("live_metadata.REVIEWS_PER_DAY", 3),
            patch("live_metadata.monotonic") as clock,
        ):
            budget = ReviewBudget()
            clock.return_value = 0
            budget.reserve()
            budget.reserve()
            with self.assertRaisesRegex(DemoError, "satu menit"):
                budget.reserve()
            clock.return_value = 60
            budget.reserve()
            with self.assertRaisesRegex(DemoError, "besok"):
                budget.reserve()
            clock.return_value = 24 * 60 * 60
            budget.reserve()


class StreamlitFlowTests(unittest.TestCase):
    def make_app(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)

    def test_random_prediction_filter_and_no_key_fallback(self):
        with (
            patch.dict(os.environ, {"YOUTUBE_API_KEY": ""}),
            patch.object(type(st.secrets), "get", return_value=""),
        ):
            app = self.make_app().run()
            app.get("segmented_control")[1].set_value("Acak").run()
            app.button(key="test_predict").click().run()
            self.assertTrue(any("2,53%" in str(caption.value) for caption in app.caption))
            app.get("segmented_control")[1].set_value("Viral").run()
            app.get("segmented_control")[0].set_value("Tautan YouTube").run()
            app.get("segmented_control")[0].set_value("Video Uji").run()
            self.assertEqual(app.get("segmented_control")[1].value, "Viral")
            app.get("segmented_control")[0].set_value("Tautan YouTube").run()
            app.text_input(key="live_link").set_value("https://example.com/invalid").run()
            app.button(key="review_link").click().run()
            self.assertTrue(app.error)
            self.assertFalse(app.exception)
            next(b for b in app.button if b.label == "Contoh dari data uji").click().run()
            self.assertFalse(app.exception)
            next(b for b in app.button if b.label == "Buka di Video Uji").click().run()
            self.assertEqual(app.session_state["selected_test"], EXAMPLE_ID)
            self.assertEqual(app.get("segmented_control")[0].value, "Video Uji")
            self.assertFalse(app.exception)

    def test_classification_examples_show_the_expected_label_comparisons(self):
        app = self.make_app().run()
        self.assertEqual(app.expander[0].label, "Contoh klasifikasi")
        for video_id, label, prediction in ((EXAMPLE_ID, 1, 1), ("Ivufd7WnNUk", 0, 1), ("Ra1-jNpYxIU", 1, 0)):
            app.button(key="example_" + video_id).click().run()
            selected, _, computed, _ = app.session_state["test_result"]
            self.assertEqual((selected, computed), (video_id, prediction))
            row = read_test_videos(DATA, read_manifest(DATA)).loc[video_id]
            self.assertEqual(int(row["label"]), label)
            self.assertFalse(app.exception)

    def test_live_review_and_prediction_reuse_metadata_and_explain_age(self):
        self.addCleanup(review_video.clear)
        self.addCleanup(review_budget.clear)
        review_video.clear()
        review_budget.clear()
        videos = pd.read_csv(DATA / "test_videos.csv").set_index("video_id")
        channel_id = videos.at[EXAMPLE_ID, "channel_id"]
        video = {
            "snippet": {
                "channelId": channel_id, "publishedAt": "2026-07-12T12:00:00Z",
                "title": "Contoh metadata", "description": "Deskripsi", "tags": ["demo"],
            },
            "contentDetails": {"duration": "PT5M2S"},
            "statistics": {"viewCount": "1000000", "likeCount": "1200", "commentCount": "400"},
        }
        channel = {
            "statistics": {"subscriberCount": "23000", "viewCount": "4000000", "videoCount": "121"},
        }
        with (
            patch.dict(os.environ, {"YOUTUBE_API_KEY": "fixture-key"}),
            patch("demo_core.api_item", side_effect=[video, channel]) as api,
        ):
            app = self.make_app().run()
            app.get("segmented_control")[0].set_value("Tautan YouTube").run()
            next(b for b in app.button if b.label == "Contoh dari data uji").click().run()
            self.assertEqual([call.args[0] for call in api.call_args_list], ["videos", "channels"])
            app.button(key="review_link").click().run()
            app.button(key="live_predict").click().run()
            self.assertEqual(api.call_count, 2)
            review = app.session_state["live_review"]["video"]
            self.assertEqual(feature_frame(pd.DataFrame([review])).iloc[0]["video_age_days"], 1)
            self.assertTrue(any("model menetapkan usia video sebesar satu hari" in str(caption.value) for caption in app.caption))
            probability, benchmark = app.session_state["live_result"]
            self.assertGreater(probability, 0)
            self.assertIn(benchmark["label"], (0, 1))
            self.assertFalse(app.exception)
