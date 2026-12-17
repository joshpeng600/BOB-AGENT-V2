"""Reproducible NumPy FM matching the official pointwise implementation."""
from __future__ import annotations

import numpy as np


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def sparse_accumulate(
    flat_ids: np.ndarray,
    flat_w: np.ndarray,
    flat_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized sparse gradient aggregation via sort + np.add.reduceat."""
    order = np.argsort(flat_ids)
    sorted_ids = flat_ids[order]
    mask = np.empty(len(sorted_ids), dtype=bool)
    mask[0] = True
    mask[1:] = sorted_ids[1:] != sorted_ids[:-1]
    starts = np.flatnonzero(mask)
    active_ids = sorted_ids[starts]
    grad_w_64 = np.add.reduceat(flat_w[order].astype(np.float64), starts)
    grad_w_64[np.abs(grad_w_64) < 1e-12] = 0.0
    grad_w = grad_w_64.astype(np.float32)
    grad_v = np.add.reduceat(flat_v[order], starts, axis=0)
    return active_ids, grad_w, grad_v


class FactorizationMachine:
    """Factorization Machine supporting official dense Adam and accelerated sparse Adam."""

    VALID_OPTIMIZER_MODES = ("dense", "sparse")

    checkpoint_model_name = "factorization_machine"

    def __init__(
        self,
        feature_dim: int,
        embedding_dim: int = 16,
        learning_rate: float = 0.001,
        l2: float = 1e-6,
        seed: int = 0,
        optimizer_mode: str = "dense",
    ) -> None:
        if feature_dim < 1 or embedding_dim < 1:
            raise ValueError("feature_dim and embedding_dim must be positive")
        if optimizer_mode not in self.VALID_OPTIMIZER_MODES:
            raise ValueError(
                f"optimizer_mode must be one of {self.VALID_OPTIMIZER_MODES}, got {optimizer_mode!r}"
            )
        rng = np.random.default_rng(seed)
        self.V = rng.normal(0, 0.01, (feature_dim, embedding_dim)).astype(np.float32)
        self.W = np.zeros(feature_dim, dtype=np.float32)
        self.b = np.float32(0.0)
        self.checkpoint_params = {
            "feature_dim": int(feature_dim),
            "embedding_dim": int(embedding_dim),
            "optimizer_mode": optimizer_mode,
        }
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.optimizer_mode = optimizer_mode
        self.mV = np.zeros_like(self.V)
        self.vV = np.zeros_like(self.V)
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.t = 0
        self.step_count = np.zeros(feature_dim, dtype=np.int64)

    def logits(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        features = self._validate_features(features)
        embeddings = self.V[features]
        summed = embeddings.sum(axis=1)
        interactions = 0.5 * (
            (summed**2).sum(axis=1) - (embeddings**2).sum(axis=(1, 2))
        )
        return self.b + self.W[features].sum(axis=1) + interactions, embeddings, summed

    def step(self, features: np.ndarray, labels: np.ndarray) -> float:
        labels = self._validate_labels(labels, len(features))
        if len(labels) == 0:
            raise ValueError("pointwise batch must contain at least one row")
        scores, embeddings, summed = self.logits(features)
        gradient = ((sigmoid(scores) - labels) / len(labels)).astype(np.float32)
        if self.optimizer_mode == "sparse":
            flat_ids = features.ravel()
            flat_w = np.repeat(gradient, features.shape[1])
            flat_v = (
                gradient[:, None, None] * (summed[:, None, :] - embeddings)
            ).reshape(-1, self.V.shape[1])
            active_ids, grad_w, grad_v = sparse_accumulate(flat_ids, flat_w, flat_v)
            self._apply_sparse_adam(active_ids, grad_v, grad_w)
        else:
            grad_v = np.zeros_like(self.V)
            grad_w = np.zeros_like(self.W)
            np.add.at(grad_w, features, gradient[:, None])
            np.add.at(
                grad_v,
                features,
                gradient[:, None, None] * (summed[:, None, :] - embeddings),
            )
            self._apply_adam(grad_v + self.l2 * self.V, grad_w + self.l2 * self.W)
        self.b -= self.learning_rate * gradient.sum()
        probabilities = sigmoid(scores)
        return float(
            -np.mean(
                labels * np.log(probabilities + 1e-9)
                + (1 - labels) * np.log(1 - probabilities + 1e-9)
            )
        )

    def pairwise_step(self, positive: np.ndarray, negative: np.ndarray) -> float:
        """Optimize -log(sigmoid(score_pos-score_neg)) for aligned pairs."""
        if len(positive) != len(negative):
            raise ValueError("positive and negative batches must have equal length")
        if len(positive) == 0:
            raise ValueError("BPR batch must contain at least one valid pair")
        pos_scores, pos_embeddings, pos_summed = self.logits(positive)
        neg_scores, neg_embeddings, neg_summed = self.logits(negative)
        difference = pos_scores - neg_scores
        gradient = ((sigmoid(difference) - 1.0) / len(difference)).astype(np.float32)
        if self.optimizer_mode == "sparse":
            flat_ids = np.concatenate((positive.ravel(), negative.ravel()))
            flat_w = np.concatenate((
                np.repeat(gradient, positive.shape[1]),
                np.repeat(-gradient, negative.shape[1]),
            ))
            flat_v = np.concatenate(
                (
                    (gradient[:, None, None] * (pos_summed[:, None, :] - pos_embeddings)).reshape(
                        -1, self.V.shape[1]
                    ),
                    (-gradient[:, None, None] * (neg_summed[:, None, :] - neg_embeddings)).reshape(
                        -1, self.V.shape[1]
                    ),
                ),
                axis=0,
            )
            active_ids, grad_w, grad_v = sparse_accumulate(flat_ids, flat_w, flat_v)
            self._apply_sparse_adam(active_ids, grad_v, grad_w)
        else:
            grad_v = np.zeros_like(self.V)
            grad_w = np.zeros_like(self.W)
            np.add.at(grad_w, positive, gradient[:, None])
            np.add.at(grad_w, negative, -gradient[:, None])
            np.add.at(
                grad_v,
                positive,
                gradient[:, None, None] * (pos_summed[:, None, :] - pos_embeddings),
            )
            np.add.at(
                grad_v,
                negative,
                -gradient[:, None, None] * (neg_summed[:, None, :] - neg_embeddings),
            )
            self._apply_adam(grad_v + self.l2 * self.V, grad_w + self.l2 * self.W)
        return float(np.mean(np.logaddexp(0.0, -difference)))

    def pairwise_grouped_step(self, positive: np.ndarray, negatives: np.ndarray) -> float:
        """Optimize mean pairwise BPR over K negatives per positive in one update step.

        For each positive i and K negatives (i, k), computes
        mean_{i,k} log(1 + exp(score_neg[i, k] - score_pos[i]))
        with exact zero-sum linear gradient conservation (dpos = -sum_k dneg_k).
        When K=1, this is mathematically and numerically identical to pairwise_step
        and to listwise_step(..., temperature=1.0).
        """
        pos_arr = self._validate_features(positive)
        neg_raw = np.asarray(negatives)
        if neg_raw.ndim != 3 or neg_raw.shape[0] != len(pos_arr) or neg_raw.shape[2] != pos_arr.shape[1]:
            raise ValueError(
                f"negatives must have shape (B, K, F) aligned with positive {pos_arr.shape}, got {neg_raw.shape}"
            )
        batch_size, k_neg, n_fields = neg_raw.shape
        if batch_size == 0 or k_neg < 1:
            raise ValueError("Grouped BPR batch must contain at least one positive and one negative")

        neg_flat = self._validate_features(neg_raw.reshape(batch_size * k_neg, n_fields))
        pos_scores, pos_emb, pos_sum = self.logits(pos_arr)
        neg_scores_flat, neg_emb, neg_sum = self.logits(neg_flat)
        neg_scores = neg_scores_flat.reshape(batch_size, k_neg)

        diff = pos_scores[:, None] - neg_scores  # (B, K)
        loss = float(np.mean(np.logaddexp(0.0, -diff)))

        scale = 1.0 / float(batch_size * k_neg)
        dneg_2d = ((1.0 - sigmoid(diff)) * scale).astype(np.float32)  # (B, K)
        dpos = -np.sum(dneg_2d, axis=1, dtype=np.float32)
        dneg = dneg_2d.reshape(batch_size * k_neg)

        if self.optimizer_mode == "sparse":
            flat_ids = np.concatenate((pos_arr.ravel(), neg_flat.ravel()))
            flat_w = np.concatenate((
                np.repeat(dpos, n_fields),
                np.repeat(dneg, n_fields),
            ))
            flat_v = np.concatenate(
                (
                    (dpos[:, None, None] * (pos_sum[:, None, :] - pos_emb)).reshape(
                        -1, self.V.shape[1]
                    ),
                    (dneg[:, None, None] * (neg_sum[:, None, :] - neg_emb)).reshape(
                        -1, self.V.shape[1]
                    ),
                ),
                axis=0,
            )
            active_ids, grad_w, grad_v = sparse_accumulate(flat_ids, flat_w, flat_v)
            self._apply_sparse_adam(active_ids, grad_v, grad_w)
        else:
            grad_v = np.zeros_like(self.V)
            grad_w_64 = np.zeros(self.W.shape, dtype=np.float64)
            np.add.at(grad_w_64, pos_arr, dpos.astype(np.float64)[:, None])
            np.add.at(grad_w_64, neg_flat, dneg.astype(np.float64)[:, None])
            grad_w_64[np.abs(grad_w_64) < 1e-12] = 0.0
            grad_w = grad_w_64.astype(np.float32)
            np.add.at(grad_v, pos_arr, dpos[:, None, None] * (pos_sum[:, None, :] - pos_emb))
            np.add.at(grad_v, neg_flat, dneg[:, None, None] * (neg_sum[:, None, :] - neg_emb))
            self._apply_adam(grad_v + self.l2 * self.V, grad_w + self.l2 * self.W)
        return loss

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
        pos_scores, pos_emb, pos_sum = self.logits(pos_arr)
        neg_scores_flat, neg_emb, neg_sum = self.logits(neg_flat)
        neg_scores = neg_scores_flat.reshape(batch_size, k_neg)

        inv_temp = 1.0 / float(temperature)
        logits = np.concatenate((pos_scores[:, None], neg_scores), axis=1) * inv_temp
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_shifted = np.exp(shifted)
        sum_exp = exp_shifted.sum(axis=1, keepdims=True)
        probs = exp_shifted / sum_exp
        loss = float(np.mean(np.log(sum_exp[:, 0]) - shifted[:, 0]))

        scale = inv_temp / float(batch_size)
        dneg_2d = (probs[:, 1:] * scale).astype(np.float32)
        dpos = -np.sum(dneg_2d, axis=1, dtype=np.float32)
        dneg = dneg_2d.reshape(batch_size * k_neg)

        if self.optimizer_mode == "sparse":
            flat_ids = np.concatenate((pos_arr.ravel(), neg_flat.ravel()))
            flat_w = np.concatenate((
                np.repeat(dpos, n_fields),
                np.repeat(dneg, n_fields),
            ))
            flat_v = np.concatenate(
                (
                    (dpos[:, None, None] * (pos_sum[:, None, :] - pos_emb)).reshape(
                        -1, self.V.shape[1]
                    ),
                    (dneg[:, None, None] * (neg_sum[:, None, :] - neg_emb)).reshape(
                        -1, self.V.shape[1]
                    ),
                ),
                axis=0,
            )
            active_ids, grad_w, grad_v = sparse_accumulate(flat_ids, flat_w, flat_v)
            self._apply_sparse_adam(active_ids, grad_v, grad_w)
        else:
            grad_v = np.zeros_like(self.V)
            grad_w_64 = np.zeros(self.W.shape, dtype=np.float64)
            np.add.at(grad_w_64, pos_arr, dpos.astype(np.float64)[:, None])
            np.add.at(grad_w_64, neg_flat, dneg.astype(np.float64)[:, None])
            grad_w_64[np.abs(grad_w_64) < 1e-12] = 0.0
            grad_w = grad_w_64.astype(np.float32)
            np.add.at(
                grad_v,
                pos_arr,
                dpos[:, None, None] * (pos_sum[:, None, :] - pos_emb),
            )
            np.add.at(
                grad_v,
                neg_flat,
                dneg[:, None, None] * (neg_sum[:, None, :] - neg_emb),
            )
            self._apply_adam(grad_v + self.l2 * self.V, grad_w + self.l2 * self.W)
        return loss

    def predict_scores(self, features: np.ndarray, batch_size: int = 200_000) -> np.ndarray:
        features = self._validate_features(features)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if len(features) == 0:
            return np.empty(0, dtype=np.float32)
        chunks = [
            self.logits(features[start : start + batch_size])[0]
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
        state = {
            "V": self.V.copy(),
            "W": self.W.copy(),
            "b": np.asarray(self.b, dtype=np.float32),
            "mV": self.mV.copy(),
            "vV": self.vV.copy(),
            "mW": self.mW.copy(),
            "vW": self.vW.copy(),
            "t": np.asarray(self.t, dtype=np.int64),
        }
        if self.optimizer_mode == "sparse":
            state["step_count"] = self.step_count.copy()
        return state

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        required = {"V", "W", "b", "mV", "vV", "mW", "vW", "t"}
        missing = required.difference(state)
        if missing:
            raise ValueError(f"checkpoint is missing state fields: {sorted(missing)}")
        for name in ("V", "W", "mV", "vV", "mW", "vW"):
            current = getattr(self, name)
            incoming = np.asarray(state[name])
            if incoming.shape != current.shape:
                raise ValueError(
                    f"checkpoint shape mismatch for {name}: expected {current.shape}, got {incoming.shape}"
                )
            current[...] = incoming.astype(current.dtype, copy=False)
        self.b = np.float32(np.asarray(state["b"]).item())
        self.t = int(np.asarray(state["t"]).item())
        if "step_count" in state:
            incoming_steps = np.asarray(state["step_count"], dtype=np.int64)
            if incoming_steps.shape != self.step_count.shape:
                raise ValueError(
                    f"checkpoint shape mismatch for step_count: expected {self.step_count.shape}, got {incoming_steps.shape}"
                )
            self.step_count[...] = incoming_steps
        else:
            self.step_count.fill(self.t)

    def _apply_adam(self, grad_v: np.ndarray, grad_w: np.ndarray) -> None:
        self.t += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        for parameter, gradient, first, second in (
            (self.V, grad_v, self.mV, self.vV),
            (self.W, grad_w, self.mW, self.vW),
        ):
            first *= beta1
            first += (1 - beta1) * gradient
            second *= beta2
            second += (1 - beta2) * (gradient * gradient)
            parameter -= self.learning_rate * (
                first / (1 - beta1**self.t)
            ) / (np.sqrt(second / (1 - beta2**self.t)) + epsilon)

    def _apply_sparse_adam(
        self, active_ids: np.ndarray, grad_v: np.ndarray, grad_w: np.ndarray
    ) -> None:
        self.t += 1
        beta1, beta2, epsilon = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
        one_minus_b1 = np.float32(1.0) - beta1
        one_minus_b2 = np.float32(1.0) - beta2

        steps = self.step_count[active_ids] + 1
        self.step_count[active_ids] = steps
        bc1 = (1.0 - (0.9 ** steps)).astype(np.float32)
        bc2 = (1.0 - (0.999 ** steps)).astype(np.float32)

        gv = grad_v + np.float32(self.l2) * self.V[active_ids]
        mv = beta1 * self.mV[active_ids] + one_minus_b1 * gv
        vv = beta2 * self.vV[active_ids] + one_minus_b2 * (gv * gv)
        self.mV[active_ids] = mv
        self.vV[active_ids] = vv
        self.V[active_ids] -= np.float32(self.learning_rate) * (
            mv / bc1[:, None]
        ) / (np.sqrt(vv / bc2[:, None]) + epsilon)

        gw = grad_w + np.float32(self.l2) * self.W[active_ids]
        mw = beta1 * self.mW[active_ids] + one_minus_b1 * gw
        vw = beta2 * self.vW[active_ids] + one_minus_b2 * (gw * gw)
        self.mW[active_ids] = mw
        self.vW[active_ids] = vw
        self.W[active_ids] -= np.float32(self.learning_rate) * (
            mw / bc1
        ) / (np.sqrt(vw / bc2) + epsilon)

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
