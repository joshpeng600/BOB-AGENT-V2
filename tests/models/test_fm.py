import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

from src.models import (
    FactorizationMachine,
    NeuralFactorizationMachine,
    build_model,
    list_models,
)


def load_official_baseline():
    starter_dir = Path(__file__).resolve().parents[2] / "starter"
    sys.path.insert(0, str(starter_dir))
    try:
        spec = importlib.util.spec_from_file_location("official_baseline_for_d_test", starter_dir / "baseline.py")
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


class FactorizationMachineTests(unittest.TestCase):
    def setUp(self):
        self.features = np.asarray(
            [[0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8]], dtype=np.int32
        )
        self.labels = np.asarray([1, 0, 1, 0], dtype=np.float32)

    def test_pointwise_behaviour_matches_official_fm(self):
        official_module = load_official_baseline()
        official = official_module.FM(dim=9, k=4, lr=0.003, l2=1e-6, seed=17)
        working = FactorizationMachine(
            feature_dim=9,
            embedding_dim=4,
            learning_rate=0.003,
            l2=1e-6,
            seed=17,
        )
        np.testing.assert_allclose(working.predict_scores(self.features), official.predict(self.features))
        self.assertAlmostEqual(working.step(self.features, self.labels), official.step(self.features, self.labels))
        np.testing.assert_allclose(working.V, official.V, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(working.W, official.W, rtol=1e-6, atol=1e-7)
        self.assertAlmostEqual(float(working.b), float(official.b), places=7)

    def test_predict_scores_preserves_count_order_and_batch_independence(self):
        model = FactorizationMachine(9, embedding_dim=4, seed=2)
        all_at_once = model.predict_scores(self.features)
        batched = model.predict_scores(self.features, batch_size=1)
        self.assertEqual(all_at_once.shape, (len(self.features),))
        np.testing.assert_array_equal(all_at_once, batched)
        reversed_scores = model.predict_scores(self.features[::-1])
        np.testing.assert_array_equal(reversed_scores, all_at_once[::-1])

    def test_fixed_seed_is_reproducible(self):
        first = FactorizationMachine(9, embedding_dim=4, seed=9)
        second = FactorizationMachine(9, embedding_dim=4, seed=9)
        self.assertEqual(first.step(self.features, self.labels), second.step(self.features, self.labels))
        np.testing.assert_array_equal(first.predict_scores(self.features), second.predict_scores(self.features))

    def test_sparse_fm_updates_only_active_ids_and_preserves_inactive_rows(self):
        # Vocab size 500, only IDs < 9 appear in self.features
        model = FactorizationMachine(
            feature_dim=500,
            embedding_dim=4,
            learning_rate=0.01,
            l2=1e-4,
            seed=7,
            optimizer_mode="sparse",
        )
        inactive_v_before = model.V[9:].copy()
        inactive_w_before = model.W[9:].copy()
        loss_1 = model.step(self.features, self.labels)
        loss_2 = model.step(self.features, self.labels)
        self.assertLess(loss_2, loss_1)
        np.testing.assert_array_equal(model.V[9:], inactive_v_before)
        np.testing.assert_array_equal(model.W[9:], inactive_w_before)
        self.assertTrue(np.all(model.step_count[9:] == 0))
        self.assertTrue(np.all(model.step_count[:9] == 2))

        # Sparse state_dict round-trip
        restored = FactorizationMachine(
            feature_dim=500, embedding_dim=4, learning_rate=0.01, l2=1e-4, seed=99, optimizer_mode="sparse"
        )
        restored.load_state_dict(model.state_dict())
        np.testing.assert_array_equal(restored.predict_scores(self.features), model.predict_scores(self.features))
        np.testing.assert_array_equal(restored.step_count, model.step_count)

    def test_sparse_fm_matches_dense_when_all_features_active_and_zero_l2(self):
        dense = FactorizationMachine(9, embedding_dim=4, learning_rate=0.005, l2=0.0, seed=13, optimizer_mode="dense")
        sparse = FactorizationMachine(9, embedding_dim=4, learning_rate=0.005, l2=0.0, seed=13, optimizer_mode="sparse")
        self.assertAlmostEqual(
            dense.step(self.features, self.labels),
            sparse.step(self.features, self.labels),
            places=6,
        )
        np.testing.assert_allclose(sparse.V, dense.V, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(sparse.W, dense.W, rtol=1e-5, atol=1e-6)

    def test_sparse_fm_pairwise_step_increases_margin(self):
        pos = np.asarray([[0, 3, 6], [2, 5, 8]], dtype=np.int32)
        neg = np.asarray([[1, 4, 7], [0, 4, 8]], dtype=np.int32)
        model = FactorizationMachine(100, embedding_dim=4, learning_rate=0.05, l2=1e-5, seed=3, optimizer_mode="sparse")
        inactive_before = model.V[9:].copy()
        before_gap = float(np.mean(model.predict_scores(pos) - model.predict_scores(neg)))
        for _ in range(10):
            model.pairwise_step(pos, neg)
        after_gap = float(np.mean(model.predict_scores(pos) - model.predict_scores(neg)))
        self.assertGreater(after_gap, before_gap)
        np.testing.assert_array_equal(model.V[9:], inactive_before)

    def test_model_registry_and_neural_fm_pointwise_and_bpr(self):
        self.assertIn("factorization_machine", list_models())
        self.assertIn("neural_fm", list_models())
        nfm = build_model("neural_fm", feature_dim=50, embedding_dim=4, hidden_dim=6, learning_rate=0.02, seed=5)
        self.assertIsInstance(nfm, NeuralFactorizationMachine)
        loss_1 = nfm.step(self.features, self.labels)
        for _ in range(15):
            loss_n = nfm.step(self.features, self.labels)
        self.assertLess(loss_n, loss_1)

        pos = np.asarray([[0, 3, 6], [2, 5, 8]], dtype=np.int32)
        neg = np.asarray([[1, 4, 7], [0, 4, 8]], dtype=np.int32)
        gap_before = float(np.mean(nfm.predict_scores(pos) - nfm.predict_scores(neg)))
        for _ in range(15):
            nfm.pairwise_step(pos, neg)
        gap_after = float(np.mean(nfm.predict_scores(pos) - nfm.predict_scores(neg)))
        self.assertGreater(gap_after, gap_before)

        restored = build_model("neural_fm", feature_dim=50, embedding_dim=4, hidden_dim=6, seed=99)
        restored.load_state_dict(nfm.state_dict())
        np.testing.assert_array_equal(restored.predict_scores(self.features), nfm.predict_scores(self.features))


if __name__ == "__main__":
    unittest.main()
