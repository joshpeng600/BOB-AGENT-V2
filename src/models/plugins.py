"""Optional heavy ranking backends (LightGBM & PyTorch DeepFM).

Zero hard dependency impact: BOB-Agent's core runtime and CI require only NumPy.
When ``lightgbm`` or ``torch`` are installed locally (or on a GPU workstation),
these plugins automatically expose ``lightgbm_ranker`` and ``torch_deepfm``
through ``ModelRegistry`` with identical RankingModel / checkpoint contracts.
"""
from __future__ import annotations

import importlib.util
from typing import Any, Sequence

import numpy as np


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def optional_plugins_status() -> dict[str, dict[str, Any]]:
    """Report availability of optional heavy ML plugins without importing them eagerly."""
    return {
        "lightgbm_ranker": {
            "package": "lightgbm",
            "available": _module_available("lightgbm"),
            "install_hint": "pip install lightgbm",
        },
        "torch_deepfm": {
            "package": "torch",
            "available": _module_available("torch"),
            "install_hint": "pip install torch",
        },
    }


def _group_sizes_by_user(user_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return stable permutation grouping identical users and per-user group sizes."""
    buckets: dict[str, list[int]] = {}
    for idx, uid in enumerate(user_ids):
        buckets.setdefault(str(uid), []).append(idx)
    order: list[int] = []
    groups: list[int] = []
    for idxs in buckets.values():
        order.extend(idxs)
        groups.append(len(idxs))
    return np.asarray(order, dtype=np.int64), np.asarray(groups, dtype=np.int32)


class LightGBMRankingModel:
    """Optional LightGBM LambdaRank / Binary ranking plugin."""

    checkpoint_model_name = "lightgbm_ranker"

    def __init__(
        self,
        feature_dim: int,
        *,
        learning_rate: float = 0.05,
        l2: float = 1.0,
        num_leaves: int = 31,
        n_estimators: int = 200,
        objective: str = "lambdarank",
        seed: int = 0,
    ) -> None:
        if not _module_available("lightgbm"):
            raise ImportError(
                "lightgbm_ranker requires the optional 'lightgbm' package (pip install lightgbm)"
            )
        self.feature_dim = int(feature_dim)
        self.checkpoint_params = {
            "feature_dim": int(feature_dim),
            "num_leaves": int(num_leaves),
            "n_estimators": int(n_estimators),
            "lgb_objective": str(objective),
            "seed": int(seed),
        }
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.num_leaves = int(num_leaves)
        self.n_estimators = int(n_estimators)
        self.objective = str(objective)
        self.seed = int(seed)
        self._booster: Any = None

    def fit_full(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        users_train: Sequence[str],
        X_valid: np.ndarray,
        y_valid: np.ndarray,
        users_valid: Sequence[str],
        *,
        patience: int = 20,
    ) -> dict[str, Any]:
        import lightgbm as lgb

        params: dict[str, Any] = {
            "learning_rate": self.learning_rate,
            "reg_lambda": self.l2,
            "num_leaves": self.num_leaves,
            "seed": self.seed,
            "verbose": -1,
            "force_col_wise": True,
        }
        if self.objective == "lambdarank":
            tr_order, tr_groups = _group_sizes_by_user(users_train)
            va_order, va_groups = _group_sizes_by_user(users_valid)
            params.update({"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [5]})
            dtrain = lgb.Dataset(X_train[tr_order], label=y_train[tr_order], group=tr_groups)
            dvalid = lgb.Dataset(
                X_valid[va_order], label=y_valid[va_order], group=va_groups, reference=dtrain
            )
        else:
            params.update({"objective": "binary", "metric": "auc"})
            dtrain = lgb.Dataset(X_train, label=y_train)
            dvalid = lgb.Dataset(X_valid, label=y_valid, reference=dtrain)

        self._booster = lgb.train(
            params,
            dtrain,
            num_boost_round=self.n_estimators,
            valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(stopping_rounds=patience, verbose=False)],
        )
        return {"best_iteration": int(self._booster.best_iteration or self.n_estimators)}

    def predict_scores(self, features: np.ndarray, batch_size: int = 200_000) -> np.ndarray:
        if self._booster is None:
            raise RuntimeError("LightGBMRankingModel must be fitted before predict_scores")
        scores = np.asarray(self._booster.predict(features), dtype=np.float32)
        if not np.isfinite(scores).all():
            raise FloatingPointError("LightGBMRankingModel produced NaN or Inf")
        return scores

    predict = predict_scores

    def state_dict(self) -> dict[str, np.ndarray]:
        model_str = "" if self._booster is None else self._booster.model_to_string()
        return {"booster_utf8": np.frombuffer(model_str.encode("utf-8"), dtype=np.uint8)}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        import lightgbm as lgb

        raw = bytes(np.asarray(state["booster_utf8"], dtype=np.uint8).tolist()).decode("utf-8")
        self._booster = lgb.Booster(model_str=raw) if raw else None


class PyTorchDeepFM:
    """Optional PyTorch DeepFM (Linear + 2nd-order FM + Deep MLP) with automatic GPU/MPS/CPU."""

    checkpoint_model_name = "torch_deepfm"

    def __init__(
        self,
        feature_dim: int,
        *,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        learning_rate: float = 0.001,
        l2: float = 1e-6,
        seed: int = 0,
    ) -> None:
        if not _module_available("torch"):
            raise ImportError(
                "torch_deepfm requires the optional 'torch' package (pip install torch)"
            )
        import torch
        import torch.nn as nn

        torch.manual_seed(int(seed))
        self._torch = torch
        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        )
        self.checkpoint_params = {
            "feature_dim": int(feature_dim),
            "embedding_dim": int(embedding_dim),
            "hidden_dim": int(hidden_dim),
            "seed": int(seed),
        }
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)

        class _Net(nn.Module):
            def __init__(self, dim: int, k: int, h: int) -> None:
                super().__init__()
                self.emb = nn.Embedding(dim, k)
                self.lin = nn.Embedding(dim, 1)
                self.bias = nn.Parameter(torch.zeros(1))
                nn.init.normal_(self.emb.weight, std=0.01)
                nn.init.zeros_(self.lin.weight)
                self.mlp = nn.Sequential(
                    nn.Linear(k, h),
                    nn.ReLU(),
                    nn.Linear(h, 1),
                )

            def forward(self, x: Any) -> Any:
                e = self.emb(x)  # (B, F, k)
                summed = e.sum(dim=1)
                bi = 0.5 * (summed * summed - (e * e).sum(dim=1))
                fm_term = bi.sum(dim=1)
                lin_term = self.lin(x).sum(dim=1).squeeze(-1) + self.bias
                mlp_term = self.mlp(bi).squeeze(-1)
                return lin_term + fm_term + mlp_term

        self._net = _Net(int(feature_dim), int(embedding_dim), int(hidden_dim)).to(self.device)
        self._opt = torch.optim.Adam(self._net.parameters(), lr=self.learning_rate, weight_decay=self.l2)

    def _sync_lr(self) -> None:
        for group in self._opt.param_groups:
            group["lr"] = float(self.learning_rate)

    def step(self, features: np.ndarray, labels: np.ndarray) -> float:
        torch = self._torch
        self._sync_lr()
        self._net.train()
        x = torch.as_tensor(features, dtype=torch.long, device=self.device)
        y = torch.as_tensor(labels, dtype=torch.float32, device=self.device)
        self._opt.zero_grad()
        logits = self._net(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        self._opt.step()
        return float(loss.detach().cpu().item())

    def pairwise_step(self, positive: np.ndarray, negative: np.ndarray) -> float:
        torch = self._torch
        self._sync_lr()
        self._net.train()
        xp = torch.as_tensor(positive, dtype=torch.long, device=self.device)
        xn = torch.as_tensor(negative, dtype=torch.long, device=self.device)
        self._opt.zero_grad()
        diff = self._net(xp) - self._net(xn)
        loss = torch.nn.functional.softplus(-diff).mean()
        loss.backward()
        self._opt.step()
        return float(loss.detach().cpu().item())

    def listwise_step(
        self,
        positive: np.ndarray,
        negatives: np.ndarray,
        *,
        temperature: float = 1.0,
    ) -> float:
        torch = self._torch
        self._sync_lr()
        self._net.train()
        bsz, k_neg, n_fields = negatives.shape
        xp = torch.as_tensor(positive, dtype=torch.long, device=self.device)
        xn = torch.as_tensor(negatives.reshape(bsz * k_neg, n_fields), dtype=torch.long, device=self.device)
        self._opt.zero_grad()
        ps = self._net(xp).unsqueeze(1)
        ns = self._net(xn).reshape(bsz, k_neg)
        logits = torch.cat([ps, ns], dim=1) / float(temperature)
        targets = torch.zeros(bsz, dtype=torch.long, device=self.device)
        loss = torch.nn.functional.cross_entropy(logits, targets)
        loss.backward()
        self._opt.step()
        return float(loss.detach().cpu().item())

    def predict_scores(self, features: np.ndarray, batch_size: int = 200_000) -> np.ndarray:
        torch = self._torch
        self._net.eval()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(features), batch_size):
                x = torch.as_tensor(features[start : start + batch_size], dtype=torch.long, device=self.device)
                chunks.append(self._net(x).detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)

    predict = predict_scores

    def state_dict(self) -> dict[str, np.ndarray]:
        state = {
            name: tensor.detach().cpu().numpy().copy()
            for name, tensor in self._net.state_dict().items()
        }
        for name, param in self._net.named_parameters():
            for key, tensor in self._opt.state.get(param, {}).items():
                state[f"adam/{name}/{key}"] = tensor.detach().cpu().numpy().copy()
        return state

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        torch = self._torch
        weights = {
            name: torch.as_tensor(arr, device=self.device)
            for name, arr in state.items() if not name.startswith("adam/")
        }
        self._net.load_state_dict(weights)
        self._opt.state.clear()
        for name, param in self._net.named_parameters():
            prefix = f"adam/{name}/"
            for key in ("step", "exp_avg", "exp_avg_sq"):
                if prefix + key in state:
                    device = "cpu" if key == "step" else self.device
                    self._opt.state[param][key] = torch.tensor(state[prefix + key], device=device)
