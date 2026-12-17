"""Tests for the time-safe dynamic feature pipeline and runner scope guardrails."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.data import BASE_FEATURE_NAMES, encode_splits
from src.data.feature_pipeline import _previous_calendar_dates
from starter import data as starter_data
from tools.common import ValidationError
from tools.run_experiment import _settings


def _sample_splits():
    train = [
        (20220408, "u1", "v1", "a1", "1", 10000.0, 1),
        (20220409, "u1", "v2", "a2", "1", 20000.0, 0),
        (20220410, "u2", "v1", "a1", "2", 15000.0, 1),
        (20220411, "u2", "v3", "a2", "2", 30000.0, 0),
        (20220412, "u3", "v1", "a1", "1", 12000.0, 0),
        (20220413, "u3", "v2", "a2", "2", 25000.0, 1),
    ]
    valid = [
        (20220422, "u1", "v1", "a1", "1", 11000.0, 1),
        (20220423, "u1", "v4", "a3", "2", 50000.0, 0),
        (20220424, "u4", "v2", "a2", "1", 18000.0, 1),
    ]
    return {"train": train, "valid": valid}


class FeaturePipelineTests(unittest.TestCase):
    def test_base_features_match_starter_encode_exactly(self):
        splits = _sample_splits()
        ref_enc, ref_dim = starter_data.encode(splits)
        new_enc, new_dim = encode_splits(splits, feature_names=BASE_FEATURE_NAMES)
        self.assertEqual(new_dim, ref_dim)
        for split in ("train", "valid"):
            np.testing.assert_array_equal(new_enc[split][0], ref_enc[split][0])
            np.testing.assert_array_equal(new_enc[split][1], ref_enc[split][1])
            self.assertEqual(new_enc[split][2], ref_enc[split][2])

    def test_derived_features_have_zero_validation_label_leakage(self):
        all_features = (
            *BASE_FEATURE_NAMES,
            "user_activity_bucket",
            "video_popularity_bucket",
            "author_popularity_bucket",
            "video_long_view_rate_bucket",
            "author_long_view_rate_bucket",
            "user_tab_cross",
            "author_tab_cross",
        )
        splits_a = _sample_splits()
        splits_b = {
            "train": list(splits_a["train"]),
            "valid": [
                (*row[:6], 1 - row[6]) for row in splits_a["valid"]
            ],
        }
        enc_a, dim_a = encode_splits(splits_a, feature_names=all_features)
        enc_b, dim_b = encode_splits(splits_b, feature_names=all_features)
        self.assertEqual(dim_a, dim_b)
        self.assertEqual(enc_a["train"][0].shape, (len(splits_a["train"]), len(all_features)))
        self.assertEqual(enc_a["valid"][0].shape, (len(splits_a["valid"]), len(all_features)))
        # Flipping EVERY validation label must not change any encoded feature value
        np.testing.assert_array_equal(enc_a["train"][0], enc_b["train"][0])
        np.testing.assert_array_equal(enc_a["valid"][0], enc_b["valid"][0])

    def test_unregistered_feature_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unregistered feature"):
            encode_splits(_sample_splits(), feature_names=["user_id", "future_click_label"])

    def test_runner_settings_enforces_scope_for_new_features_and_models(self):
        base_config = {
            "model": {"name": "factorization_machine", "embedding_dim": 8, "learning_rate": 0.001, "l2": 1e-6},
            "training": {"seed": 0, "batch_size": 32, "epochs": 2, "patience": 2, "max_batches": None},
            "objective": {"name": "same_user_bpr", "negatives_per_positive": 1},
        }
        strict_spec = {
            "scope": {
                "new_features_allowed": False,
                "model_family_change_allowed": False,
            }
        }
        # Sparse optimizer_mode on FM is allowed without model family change
        sparse_cfg = {**base_config, "model": {**base_config["model"], "optimizer_mode": "sparse"}}
        resolved = _settings(sparse_cfg, spec=strict_spec)
        self.assertEqual(resolved["optimizer_mode"], "sparse")

        # Switching to neural_fm is blocked when model_family_change_allowed is false
        nfm_cfg = {**base_config, "model": {**base_config["model"], "name": "neural_fm", "hidden_dim": 8}}
        with self.assertRaisesRegex(ValidationError, "model family change is not allowed"):
            _settings(nfm_cfg, spec=strict_spec)
        allowed_model_spec = {"scope": {**strict_spec["scope"], "model_family_change_allowed": True}}
        self.assertEqual(_settings(nfm_cfg, spec=allowed_model_spec)["model_name"], "neural_fm")

        # Enabling derived features is blocked when new_features_allowed is false
        feat_cfg = {**base_config, "features": {"enabled": [*BASE_FEATURE_NAMES, "video_popularity_bucket"]}}
        with self.assertRaisesRegex(ValidationError, "new features are not allowed"):
            _settings(feat_cfg, spec=strict_spec)
        allowed_feat_spec = {"scope": {**strict_spec["scope"], "new_features_allowed": True}}
        self.assertEqual(
            _settings(feat_cfg, spec=allowed_feat_spec)["feature_names"],
            (*BASE_FEATURE_NAMES, "video_popularity_bucket"),
        )

    def test_calendar_month_boundary_rolling_window(self):
        self.assertEqual(
            _previous_calendar_dates(20220501, days=3),
            (20220430, 20220429, 20220428),
        )

    def test_causal_rolling_features_have_zero_same_day_and_future_leakage(self):
        causal_features = (
            "user_past_long_view_rate_bucket",
            "video_recent_3d_popularity_bucket",
            "author_recent_3d_long_view_rate_bucket",
            "user_past_impression_trend_bucket",
        )
        train_a = [
            (20220408, "u1", "v1", "a1", "1", 10000.0, 1),
            (20220409, "u1", "v1", "a1", "1", 12000.0, 1),
            (20220410, "u1", "v2", "a1", "1", 14000.0, 0),
            (20220411, "u1", "v1", "a1", "1", 15000.0, 1),
            (20220412, "u1", "v1", "a1", "1", 16000.0, 0),
            (20220413, "u1", "v1", "a1", "1", 17000.0, 1),
        ]
        valid_a = [
            (20220422, "u1", "v1", "a1", "1", 11000.0, 1),
            (20220423, "u2", "v2", "a1", "2", 19000.0, 0),
        ]
        # Mutate labels on date >= 20220411 in train AND all labels in valid
        train_b = [
            (*row[:6], (1 - row[6]) if row[0] >= 20220411 else row[6])
            for row in train_a
        ]
        valid_b = [(*row[:6], 1 - row[6]) for row in valid_a]

        # Every causal feature evaluated on date <= 20220411 MUST have identical within-field
        # bucket IDs even when all labels on dates >= 20220411 and valid are flipped!
        for feat in causal_features:
            with self.subTest(feature=feat):
                enc_a, _ = encode_splits({"train": train_a, "valid": valid_a}, feature_names=[feat])
                enc_b, _ = encode_splits({"train": train_b, "valid": valid_b}, feature_names=[feat])
                np.testing.assert_array_equal(enc_a["train"][0][:4], enc_b["train"][0][:4])

        # Also test flipping ONLY valid labels leaves BOTH train and valid features 100% identical
        enc_valid_flip, _ = encode_splits(
            {"train": train_a, "valid": valid_b},
            feature_names=(*BASE_FEATURE_NAMES, *causal_features),
        )
        enc_orig_full, _ = encode_splits(
            {"train": train_a, "valid": valid_a},
            feature_names=(*BASE_FEATURE_NAMES, *causal_features),
        )
        np.testing.assert_array_equal(enc_orig_full["train"][0], enc_valid_flip["train"][0])
        np.testing.assert_array_equal(enc_orig_full["valid"][0], enc_valid_flip["valid"][0])

    def test_rolling_features_compute_one_window_per_unique_train_date(self):
        splits = _sample_splits()
        splits["train"] *= 4
        names = ("video_recent_3d_popularity_bucket", "author_recent_3d_long_view_rate_bucket")
        with patch("src.data.feature_pipeline._previous_calendar_dates",
                   wraps=_previous_calendar_dates) as windows:
            encoded, _ = encode_splits(splits, names)
        self.assertEqual(windows.call_count, len({row[0] for row in splits["train"]}))
        np.testing.assert_array_equal(encoded["train"][0][:6], encoded["train"][0][6:12])


if __name__ == "__main__":
    unittest.main()
