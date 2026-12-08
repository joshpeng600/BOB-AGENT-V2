"""Tests for optional heavy model plugins (LightGBM & PyTorch DeepFM)."""
from __future__ import annotations

import unittest

import numpy as np

from src.models import build_model, list_models, optional_plugins_status
from src.models.plugins import _group_sizes_by_user


class OptionalModelPluginsTests(unittest.TestCase):
    def test_plugins_are_registered_and_status_is_reported(self):
        models = list_models()
        self.assertIn("lightgbm_ranker", models)
        self.assertIn("torch_deepfm", models)
        status = optional_plugins_status()
        self.assertIn("lightgbm_ranker", status)
        self.assertIn("torch_deepfm", status)
        for name, info in status.items():
            self.assertIn("available", info)
            self.assertIn("install_hint", info)
            if not info["available"]:
                with self.assertRaisesRegex(ImportError, "pip install"):
                    build_model(name, feature_dim=32)

    def test_group_sizes_by_user_groups_identically_and_preserves_total_rows(self):
        users = ["u2", "u1", "u2", "u3", "u1", "u2"]
        order, groups = _group_sizes_by_user(users)
        self.assertEqual(len(order), len(users))
        self.assertEqual(int(groups.sum()), len(users))
        grouped_users = [users[i] for i in order.tolist()]
        self.assertEqual(grouped_users, ["u2", "u2", "u2", "u1", "u1", "u3"])
        np.testing.assert_array_equal(groups, np.asarray([3, 2, 1], dtype=np.int32))


if __name__ == "__main__":
    unittest.main()
