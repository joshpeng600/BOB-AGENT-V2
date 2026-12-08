"""Tests for same-user listwise InfoNCE loss, cosine LR schedule, and runner integration."""
from __future__ import annotations

import unittest

import numpy as np

from src.models import FactorizationMachine, NeuralFactorizationMachine
from src.training import (
    ResolvedTrainingConfig,
    build_same_user_pair_index,
    compute_learning_rate,
    fit_infonce_epoch,
    sample_same_user_groups,
)
from tools.run_experiment import _settings


class InfoNCEAndScheduleTests(unittest.TestCase):
    def test_infonce_with_single_negative_and_unit_temp_matches_bpr_exactly(self):
        pos = np.asarray([[0, 3, 6], [2, 5, 8], [1, 3, 7]], dtype=np.int32)
        neg = np.asarray([[1, 4, 7], [0, 4, 8], [2, 5, 6]], dtype=np.int32)
        for mode in ("dense", "sparse"):
            with self.subTest(optimizer_mode=mode):
                fm_bpr = FactorizationMachine(
                    20, embedding_dim=4, learning_rate=0.01, l2=1e-5, seed=11, optimizer_mode=mode
                )
                fm_nce = FactorizationMachine(
                    20, embedding_dim=4, learning_rate=0.01, l2=1e-5, seed=11, optimizer_mode=mode
                )
                loss_bpr = fm_bpr.pairwise_step(pos, neg)
                loss_nce = fm_nce.listwise_step(pos, neg[:, None, :], temperature=1.0)
                self.assertAlmostEqual(loss_nce, loss_bpr, places=5)
                np.testing.assert_allclose(fm_nce.V, fm_bpr.V, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(fm_nce.W, fm_bpr.W, rtol=1e-5, atol=1e-6)

    def test_infonce_multi_negative_trains_fm_and_nfm_and_increases_margin(self):
        users = ["u1"] * 5 + ["u2"] * 5
        labels = np.asarray([1, 0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)
        features = np.asarray(
            [
                [0, 10, 20],
                [0, 11, 21],
                [0, 12, 22],
                [0, 13, 23],
                [0, 14, 24],
                [1, 15, 25],
                [1, 16, 26],
                [1, 17, 27],
                [1, 18, 28],
                [1, 19, 29],
            ],
            dtype=np.int32,
        )
        pair_index = build_same_user_pair_index(users, labels)
        pos_idx, neg_idx, cov = sample_same_user_groups(
            users, labels, negatives_per_positive=4, seed=3, pair_index=pair_index
        )
        self.assertEqual(pos_idx.shape, (2,))
        self.assertEqual(neg_idx.shape, (2, 4))
        self.assertEqual(cov.eligible_users, 2)
        self.assertEqual(cov.pair_count, 8)

        cfg = ResolvedTrainingConfig(seed=3, batch_size=2, epochs=1, patience=1)
        for model in (
            FactorizationMachine(40, embedding_dim=4, learning_rate=0.05, l2=0.0, seed=5, optimizer_mode="sparse"),
            NeuralFactorizationMachine(40, embedding_dim=4, hidden_dim=6, learning_rate=0.03, l2=0.0, seed=5),
        ):
            before_scores = model.predict_scores(features)
            before_gap = float(before_scores[0] - before_scores[1:5].max())
            losses = []
            for ep in range(15):
                loss, _ = fit_infonce_epoch(
                    model,
                    features,
                    labels,
                    users,
                    cfg,
                    negatives_per_positive=4,
                    temperature=0.5,
                    epoch=ep,
                    pair_index=pair_index,
                )
                losses.append(loss)
            after_scores = model.predict_scores(features)
            after_gap = float(after_scores[0] - after_scores[1:5].max())
            self.assertLess(losses[-1], losses[0])
            self.assertGreater(after_gap, before_gap)

    def test_cosine_lr_schedule_decays_smoothly(self):
        lrs = [
            compute_learning_rate(0.01, ep, 5, schedule="cosine", min_lr_ratio=0.1)
            for ep in range(5)
        ]
        self.assertAlmostEqual(lrs[0], 0.01, places=7)
        self.assertAlmostEqual(lrs[-1], 0.001, places=7)
        self.assertTrue(all(lrs[i] > lrs[i + 1] for i in range(len(lrs) - 1)))
        self.assertEqual(compute_learning_rate(0.01, 3, 5, schedule="constant"), 0.01)
        with self.assertRaises(ValueError):
            compute_learning_rate(0.01, 0, 5, schedule="exponential")

    def test_runner_settings_accepts_infonce_and_cosine_schedule(self):
        cfg = {
            "model": {"name": "factorization_machine", "embedding_dim": 16, "learning_rate": 0.002, "l2": 1e-6, "optimizer_mode": "sparse"},
            "training": {"seed": 0, "batch_size": 1024, "epochs": 10, "patience": 3, "max_batches": None, "lr_schedule": "cosine", "min_lr_ratio": 0.05},
            "objective": {"name": "same_user_infonce", "negatives_per_positive": 4, "temperature": 0.7},
        }
        resolved = _settings(cfg)
        self.assertEqual(resolved["objective"], "same_user_infonce")
        self.assertEqual(resolved["negatives_per_positive"], 4)
        self.assertAlmostEqual(resolved["temperature"], 0.7)
        self.assertEqual(resolved["lr_schedule"], "cosine")
        self.assertAlmostEqual(resolved["min_lr_ratio"], 0.05)


if __name__ == "__main__":
    unittest.main()
