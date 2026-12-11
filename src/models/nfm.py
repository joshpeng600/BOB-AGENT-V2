"""Pure-NumPy Neural Factorization Machine (bi-interaction pooling + ReLU MLP) with Sparse Adam."""
from __future__ import annotations

import numpy as np

from src.models.fm import sigmoid, sparse_accumulate


class NeuralFactorizationMachine:
    """NFM: linear term + bi-interaction pooling vector -> ReLU hidden layer -> scalar score."""

    checkpoint_model_name = "neural_fm"

    def __init__(
        self,
        feature_dim: int,
        embedding_dim: int = 16,
        hidden_dim: int = 16,
        learning_rate: float = 0.001,
        l2: float = 1e-6,
        seed: int = 0,
    ) -> None:
        if feature_dim < 1 or embedding_dim < 1 or hidden_dim < 1:
            raise ValueError("feature_dim, embedding_dim, and hidden_dim must be positive")
        rng = np.random.default_rng(seed)
        self.V = rng.normal(0, 0.01, (feature_dim, embedding_dim)).astype(np.float32)
        self.W = np.zeros(feature_dim, dtype=np.float32)
        self.b = np.float32(0.0)
        # He-style small initialization for the bi-interaction MLP head
        self.H1 = rng.normal(
            0, np.sqrt(2.0 / embedding_dim) * 0.1, (embedding_dim, hidden_dim)
        ).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.h2 = rng.normal(0, np.sqrt(1.0 / hidden_dim) * 0.1, hidden_dim).astype(
            np.float32
        )

        self.checkpoint_params = {
            "feature_dim": int(feature_dim),
            "embedding_dim": int(embedding_dim),
            "hidden_dim": int(hidden_dim),
        }
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)

        # Sparse Adam state for embeddings/linear weights
        self.mV = np.zeros_like(self.V)
        self.vV = np.zeros_like(self.V)
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.step_count = np.zeros(feature_dim, dtype=np.int64)

        # Dense Adam state for compact MLP head
        self.mH1 = np.zeros_like(self.H1)
        self.vH1 = np.zeros_like(self.H1)
        self.mb1 = np.zeros_like(self.b1)
        self.vb1 = np.zeros_like(self.b1)
        self.mh2 = np.zeros_like(self.h2)
        self.vh2 = np.zeros_like(self.h2)
        self.t = 0

    def _forward(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        features = self._validate_features(features)
        embeddings = self.V[features]  # (B, F, k)
        summed = embeddings.sum(axis=1)  # (B, k)
        bi_interaction = 0.5 * (
            summed * summed - (embeddings * embeddings).sum(axis=1)
        )  # (B, k)
        pre_act = bi_interaction @ self.H1 + self.b1  # (B, H)
        hidden = np.maximum(pre_act, np.float32(0.0))  # (B, H)
        scores = self.b + self.W[features].sum(axis=1) + hidden @ self.h2
        return scores, embeddings, summed, bi_interaction, hidden

    def step(self, features: np.ndarray, labels: np.ndarray) -> float:
        labels = self._validate_labels(labels, len(features))
        if len(labels) == 0:
            raise ValueError("pointwise batch must contain at least one row")
        scores, embeddings, summed, bi, hidden = self._forward(features)
        dscore = ((sigmoid(scores) - labels) / len(labels)).astype(np.float32)

        # MLP gradients
        grad_h2 = hidden.T @ dscore
        dhidden = dscore[:, None] * self.h2[None, :]
        dpre = dhidden * (hidden > 0).astype(np.float32)
        grad_H1 = bi.T @ dpre
        grad_b1 = dpre.sum(axis=0)
        dbi = dpre @ self.H1.T  # (B, k)

        # Sparse embedding & linear gradients
        flat_ids = features.ravel()
        flat_w = np.repeat(dscore, features.shape[1])
        flat_v = (dbi[:, None, :] * (summed[:, None, :] - embeddings)).reshape(
            -1, self.V.shape[1]
        )
        active_ids, grad_w, grad_v = sparse_accumulate(flat_ids, flat_w, flat_v)

        self._apply_updates(active_ids, grad_v, grad_w, grad_H1, grad_b1, grad_h2)
        self.b -= np.float32(self.learning_rate) * dscore.sum()
        probabilities = sigmoid(scores)
        return float(
            -np.mean(
                labels * np.log(probabilities + 1e-9)
                + (1 - labels) * np.log(1 - probabilities + 1e-9)
            )
        )

    def pairwise_step(self, positive: np.ndarray, negative: np.ndarray) -> float:
        if len(positive) != len(negative):
            raise ValueError("positive and negative batches must have equal length")
        if len(positive) == 0:
            raise ValueError("BPR batch must contain at least one valid pair")
        p_scores, p_emb, p_sum, p_bi, p_hid = self._forward(positive)
        n_scores, n_emb, n_sum, n_bi, n_hid = self._forward(negative)
        diff = p_scores - n_scores
        dpos = ((sigmoid(diff) - 1.0) / len(diff)).astype(np.float32)
        dneg = -dpos

        # MLP gradients combined across pos & neg
        grad_h2 = p_hid.T @ dpos + n_hid.T @ dneg
        dp_pre = (dpos[:, None] * self.h2[None, :]) * (p_hid > 0).astype(np.float32)
        dn_pre = (dneg[:, None] * self.h2[None, :]) * (n_hid > 0).astype(np.float32)
        grad_H1 = p_bi.T @ dp_pre + n_bi.T @ dn_pre
        grad_b1 = dp_pre.sum(axis=0) + dn_pre.sum(axis=0)
        dp_bi = dp_pre @ self.H1.T
        dn_bi = dn_pre @ self.H1.T

        flat_ids = np.concatenate((positive.ravel(), negative.ravel()))
        flat_w = np.concatenate((
            np.repeat(dpos, positive.shape[1]),
            np.repeat(dneg, negative.shape[1]),
        ))
        flat_v = np.concatenate(
            (
                (dp_bi[:, None, :] * (p_sum[:, None, :] - p_emb)).reshape(-1, self.V.shape[1]),
                (dn_bi[:, None, :] * (n_sum[:, None, :] - n_emb)).reshape(-1, self.V.shape[1]),
            ),
            axis=0,
        )
        active_ids, grad_w, grad_v = sparse_accumulate(flat_ids, flat_w, flat_v)

        self._apply_updates(active_ids, grad_v, grad_w, grad_H1, grad_b1, grad_h2)
        return float(np.mean(np.logaddexp(0.0, -diff)))

    def listwise_step(
        self,
        positive: np.ndarray,
        negatives: np.ndarray,
        *,
        temperature: float = 1.0,
    ) -> float:
        """Optimize same-user listwise InfoNCE / softmax loss over (1 pos, K negs)."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        pos_arr = self._validate_features(positive)
        neg_raw = np.asarray(negatives)
        if neg_raw.ndim != 3 or neg_raw.shape[0] != len(pos_arr) or neg_raw.shape[2] != pos_arr.shape[1]:
            raise ValueError(
                f"negatives must have shape (B, K, F) aligned with positive {pos_arr.shape}, got {neg_raw.shape}"
            )
        batch_size, k_neg, n_fields = neg_raw.shape
        if batch_size == 0 or k_neg < 1:
            raise ValueError("InfoNCE batch must contain at least one positive and one negative")

        neg_flat = self._validate_features(neg_raw.reshape(batch_size * k_neg, n_fields))
        p_scores, p_emb, p_sum, p_bi, p_hid = self._forward(pos_arr)
        n_scores_flat, n_emb, n_sum, n_bi, n_hid = self._forward(neg_flat)
        n_scores = n_scores_flat.reshape(batch_size, k_neg)

        inv_temp = 1.0 / float(temperature)
        logits = np.concatenate((p_scores[:, None], n_scores), axis=1) * inv_temp
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_shifted = np.exp(shifted)
        sum_exp = exp_shifted.sum(axis=1, keepdims=True)
        probs = exp_shifted / sum_exp
        loss = float(np.mean(np.log(sum_exp[:, 0]) - shifted[:, 0]))

        scale = inv_temp / float(batch_size)
        dneg_2d = (probs[:, 1:] * scale).astype(np.float32)
        dpos = -np.sum(dneg_2d, axis=1, dtype=np.float32)
        dneg = dneg_2d.reshape(batch_size * k_neg)

        grad_h2 = p_hid.T @ dpos + n_hid.T @ dneg
        dp_pre = (dpos[:, None] * self.h2[None, :]) * (p_hid > 0).astype(np.float32)
        dn_pre = (dneg[:, None] * self.h2[None, :]) * (n_hid > 0).astype(np.float32)
        grad_H1 = p_bi.T @ dp_pre + n_bi.T @ dn_pre
        grad_b1 = dp_pre.sum(axis=0) + dn_pre.sum(axis=0)
        dp_bi = dp_pre @ self.H1.T
        dn_bi = dn_pre @ self.H1.T

        flat_ids = np.concatenate((pos_arr.ravel(), neg_flat.ravel()))
        flat_w = np.concatenate((
            np.repeat(dpos, n_fields),
            np.repeat(dneg, n_fields),
        ))
        flat_v = np.concatenate(
            (
                (dp_bi[:, None, :] * (p_sum[:, None, :] - p_emb)).reshape(-1, self.V.shape[1]),
                (dn_bi[:, None, :] * (n_sum[:, None, :] - n_emb)).reshape(-1, self.V.shape[1]),
            ),
            axis=0,
        )
        active_ids, grad_w, grad_v = sparse_accumulate(flat_ids, flat_w, flat_v)
        self._apply_updates(active_ids, grad_v, grad_w, grad_H1, grad_b1, grad_h2)
        return loss

    def predict_scores(self, features: np.ndarray, batch_size: int = 200_000) -> np.ndarray:
        features = self._validate_features(features)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if len(features) == 0:
            return np.empty(0, dtype=np.float32)
        chunks = [
            self._forward(features[start : start + batch_size])[0]
            for start in range(0, len(features), batch_size)
        ]
        scores = np.concatenate(chunks)
        if len(scores) != len(features):
            raise RuntimeError("predict_scores violated the one-score-per-row contract")
        if not np.isfinite(scores).all():
            raise FloatingPointError("predict_scores produced NaN or Inf")
        return scores

    predict = predict_scores

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "V": self.V.copy(),
            "W": self.W.copy(),
            "b": np.asarray(self.b, dtype=np.float32),
            "H1": self.H1.copy(),
            "b1": self.b1.copy(),
            "h2": self.h2.copy(),
            "mV": self.mV.copy(),
            "vV": self.vV.copy(),
            "mW": self.mW.copy(),
            "vW": self.vW.copy(),
            "step_count": self.step_count.copy(),
            "mH1": self.mH1.copy(),
            "vH1": self.vH1.copy(),
            "mb1": self.mb1.copy(),
            "vb1": self.vb1.copy(),
            "mh2": self.mh2.copy(),
            "vh2": self.vh2.copy(),
            "t": np.asarray(self.t, dtype=np.int64),
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        required = {
            "V", "W", "b", "H1", "b1", "h2",
            "mV", "vV", "mW", "vW", "step_count",
            "mH1", "vH1", "mb1", "vb1", "mh2", "vh2", "t",
        }
        missing = required.difference(state)
        if missing:
            raise ValueError(f"checkpoint is missing state fields: {sorted(missing)}")
        for name in (
            "V", "W", "H1", "b1", "h2",
            "mV", "vV", "mW", "vW", "step_count",
            "mH1", "vH1", "mb1", "vb1", "mh2", "vh2",
        ):
            current = getattr(self, name)
            incoming = np.asarray(state[name])
            if incoming.shape != current.shape:
                raise ValueError(
                    f"checkpoint shape mismatch for {name}: expected {current.shape}, got {incoming.shape}"
                )
            current[...] = incoming.astype(current.dtype, copy=False)
        self.b = np.float32(np.asarray(state["b"]).item())
        self.t = int(np.asarray(state["t"]).item())

    def _apply_updates(
        self,
        active_ids: np.ndarray,
        grad_v: np.ndarray,
        grad_w: np.ndarray,
        grad_H1: np.ndarray,
        grad_b1: np.ndarray,
        grad_h2: np.ndarray,
    ) -> None:
        self.t += 1
        beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
        one_b1 = np.float32(1.0) - beta1
        one_b2 = np.float32(1.0) - beta2
        lr = np.float32(self.learning_rate)
        l2 = np.float32(self.l2)

        steps = self.step_count[active_ids] + 1
        self.step_count[active_ids] = steps
        bc1 = (1.0 - (0.9 ** steps)).astype(np.float32)
        bc2 = (1.0 - (0.999 ** steps)).astype(np.float32)

        gv = grad_v + l2 * self.V[active_ids]
        mv = beta1 * self.mV[active_ids] + one_b1 * gv
        vv = beta2 * self.vV[active_ids] + one_b2 * (gv * gv)
        self.mV[active_ids] = mv
        self.vV[active_ids] = vv
        self.V[active_ids] -= lr * (mv / bc1[:, None]) / (np.sqrt(vv / bc2[:, None]) + eps)

        gw = grad_w + l2 * self.W[active_ids]
        mw = beta1 * self.mW[active_ids] + one_b1 * gw
        vw = beta2 * self.vW[active_ids] + one_b2 * (gw * gw)
        self.mW[active_ids] = mw
        self.vW[active_ids] = vw
        self.W[active_ids] -= lr * (mw / bc1) / (np.sqrt(vw / bc2) + eps)

        g_bc1 = np.float32(1.0 - 0.9 ** self.t)
        g_bc2 = np.float32(1.0 - 0.999 ** self.t)
        for param, grad, first, second in (
            (self.H1, grad_H1 + l2 * self.H1, self.mH1, self.vH1),
            (self.b1, grad_b1, self.mb1, self.vb1),
            (self.h2, grad_h2 + l2 * self.h2, self.mh2, self.vh2),
        ):
            first *= beta1
            first += one_b1 * grad
            second *= beta2
            second += one_b2 * (grad * grad)
            param -= lr * (first / g_bc1) / (np.sqrt(second / g_bc2) + eps)

    def _validate_features(self, features: np.ndarray) -> np.ndarray:
        array = np.asarray(features)
        if array.ndim != 2:
            raise ValueError(f"features must be a 2D array, got shape {array.shape}")
        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError("features must contain integer feature indexes")
        if array.size and (array.min() < 0 or array.max() >= len(self.W)):
            raise ValueError("feature index is outside the model feature dimension")
        return array

    @staticmethod
    def _validate_labels(labels: np.ndarray, expected_rows: int) -> np.ndarray:
        array = np.asarray(labels, dtype=np.float32)
        if array.ndim != 1 or len(array) != expected_rows:
            raise ValueError("labels must be a 1D array aligned with feature rows")
        if not np.isin(array, (0.0, 1.0)).all():
            raise ValueError("labels must contain only 0 and 1")
        return array
