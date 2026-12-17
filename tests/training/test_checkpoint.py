import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.models import build_model
from src.models.fm import FactorizationMachine
from src.training.checkpoint import load_checkpoint, save_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_restores_parameters_optimizer_and_predictions(self):
        features = np.asarray([[0, 2], [1, 3], [0, 3]], dtype=np.int32)
        labels = np.asarray([1, 0, 1], dtype=np.float32)
        model = FactorizationMachine(4, embedding_dim=3, seed=4)
        model.step(features, labels)
        expected = model.predict_scores(features)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            save_checkpoint(
                path,
                model,
                config={"seed": 4, "batch_size": 3},
                epoch=1,
                best_metric=0.5,
            )
            restored, metadata = load_checkpoint(path)
        np.testing.assert_array_equal(restored.predict_scores(features), expected)
        self.assertEqual(restored.t, model.t)
        for field in ("V", "W", "mV", "vV", "mW", "vW"):
            np.testing.assert_array_equal(getattr(restored, field), getattr(model, field))
        self.assertEqual(float(restored.b), float(model.b))
        self.assertEqual(metadata["epoch"], 1)
        self.assertEqual(metadata["best_metric"], 0.5)
        self.assertEqual(metadata["config"]["seed"], 4)

    def check_roundtrip(self, name):
        x = np.tile(np.array([[0, 2], [1, 3]], dtype=np.int32), (32, 1))
        y = np.tile([0, 1], 32)
        model = build_model(name, feature_dim=4, embedding_dim=3, hidden_dim=5,
                            optimizer_mode="sparse", seed=7, n_estimators=3)
        if name == "lightgbm_ranker":
            users = [str(i // 2) for i in range(len(y))]
            model.fit_full(x, y, users, x, y, users, patience=2)
        else:
            model.step(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            save_checkpoint(path, model, config={}, epoch=1, best_metric=0.5)
            restored, meta = load_checkpoint(path)
        self.assertEqual(meta["model_name"], name)
        self.assertIs(type(restored), type(model))
        np.testing.assert_allclose(restored.predict_scores(x), model.predict_scores(x), atol=1e-7)
        if name != "lightgbm_ranker":
            model.step(x, y)
            restored.step(x, y)
            np.testing.assert_allclose(restored.predict_scores(x), model.predict_scores(x), atol=1e-7)

    def test_neural_and_sparse_fm_roundtrip_and_resume(self):
        for name in ("neural_fm", "factorization_machine"):
            with self.subTest(name=name):
                self.check_roundtrip(name)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_torch_checkpoint_roundtrip_and_resume(self):
        self.check_roundtrip("torch_deepfm")

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "optional lightgbm")
    def test_lightgbm_checkpoint_roundtrip(self):
        self.check_roundtrip("lightgbm_ranker")

    def test_v1_dense_sparse_and_mislabeled_nfm_checkpoints(self):
        x = np.array([[0, 1], [2, 3]])
        for name, mode in (("factorization_machine", "dense"), ("factorization_machine", "sparse"),
                           ("neural_fm", "sparse")):
            with self.subTest(name=name, mode=mode), tempfile.TemporaryDirectory() as tmp:
                original = build_model(name, feature_dim=4, embedding_dim=3, hidden_dim=5,
                                       optimizer_mode=mode)
                meta = dict(model_class="FactorizationMachine", format_version=1,
                            feature_dim=4, embedding_dim=3, learning_rate=0.001, l2=1e-6)
                path = Path(tmp) / "old.npz"
                np.savez(path, metadata=json.dumps(meta), **original.state_dict())
                restored, _ = load_checkpoint(path)
                self.assertIs(type(restored), type(original))
                if name == "factorization_machine":
                    self.assertEqual(restored.optimizer_mode, mode)
                np.testing.assert_array_equal(restored.predict_scores(x), original.predict_scores(x))


if __name__ == "__main__":
    unittest.main()
