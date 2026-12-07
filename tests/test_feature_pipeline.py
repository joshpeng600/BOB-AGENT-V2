"""Tests for the time-safe dynamic feature pipeline and runner scope guardrails."""
from __future__ import annotations

import unittest

import numpy as np

from src.data import BASE_FEATURE_NAMES, encode_splits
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


if __name__ == "__main__":
    unittest.main()
