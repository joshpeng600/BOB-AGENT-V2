#!/usr/bin/env python3
"""Study 1: Mechanistic 3-Group Ablation of Same-User BPR vs Listwise InfoNCE.

Answers TWO scientific questions under strict ceteris-paribus controls (identical model,
identical seed, identical positive order, identical update-step count, identical 4 negatives
shared between Group B and Group C):

  Group A (BPR-1)       : pairwise BPR with 1 negative per positive (reproduces exp_001).
  Group B (BPR-4 mean)  : mean pairwise BPR over 4 negatives inside ONE gradient step.
                          -> (B - A) isolates the effect of more negatives per update step.
  Group C (InfoNCE-4)   : listwise softmax InfoNCE (T=1.0) over the EXACT SAME 4 negatives.
                          -> (C - B) isolates the effect of joint negative competition.

Pre-flight self-check:
  Verifies mathematically and numerically that at K=1, T=1.0 (even with shared user_id),
  pairwise_grouped_step and listwise_step produce identical loss and parameter updates.

Hard-Negative Stratification:
  Before comparing A/B/C, scores validation rows with a frozen pointwise baseline FM and
  splits eligible users into Hard-Negative users (at least one negative outscores a positive
  under the baseline) vs Easy-Negative users, directly testing whether InfoNCE's joint
  competition gain (C - B) concentrates in hard-negative slates.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.fm import FactorizationMachine
from src.training.bpr import build_same_user_pair_index
from src.training.infonce import sample_same_user_groups


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def verify_k1_t1_equivalence(*, seed: int = 42) -> dict[str, Any]:
    """Self-check: verify K=1, T=1.0 InfoNCE matches BPR in loss and parameter updates."""
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, 60, size=(64, 5), dtype=np.int32)
    neg = rng.integers(0, 60, size=(64, 5), dtype=np.int32)
    neg[:, 0] = pos[:, 0]  # Enforce shared user_id on every single pair

    checks: dict[str, dict[str, float]] = {}
    all_ok = True
    for mode in ("dense", "sparse"):
        m_grp = FactorizationMachine(
            feature_dim=60, embedding_dim=8, learning_rate=0.01, l2=1e-5, seed=seed, optimizer_mode=mode
        )
        m_nce = FactorizationMachine(
            feature_dim=60, embedding_dim=8, learning_rate=0.01, l2=1e-5, seed=seed, optimizer_mode=mode
        )
        loss_grp = m_grp.pairwise_grouped_step(pos, neg[:, None, :])
        loss_nce = m_nce.listwise_step(pos, neg[:, None, :], temperature=1.0)
        loss_diff = abs(loss_grp - loss_nce)
        param_diff = max(
            float(np.max(np.abs(m_grp.state_dict()[k] - m_nce.state_dict()[k])))
            for k in m_grp.state_dict()
        )
        ok = loss_diff < 1e-7 and param_diff < 1e-5
        all_ok = all_ok and ok
        checks[mode] = {
            "loss_bpr": round(loss_grp, 8),
            "loss_infonce": round(loss_nce, 8),
            "loss_abs_diff": loss_diff,
            "max_param_abs_diff": param_diff,
            "passed": ok,
        }
    return {"all_passed": all_ok, "modes": checks}


def generate_hard_negative_synthetic_splits(
    *,
    seed: int = 0,
    n_users: int = 360,
    n_videos: int = 160,
    n_authors: int = 40,
    train_impressions_per_user: int = 16,
    valid_impressions_per_user: int = 10,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, list[str]]], int]:
    """Generate a synthetic KuaiRand-like ranking task with realistic hard-negative distractors.

    Includes latent user-video affinity plus popular 'clickbait' hard-negative videos that
    attract high baseline scores despite negative long_view labels, creating a clean testbed
    for testing hard-negative weighting mechanisms.
    """
    rng = np.random.default_rng(seed)
    dim = 6
    u_vec = rng.normal(0.0, 1.0, size=(n_users, dim))
    v_vec = rng.normal(0.0, 1.0, size=(n_videos, dim))
    video_author = rng.integers(0, n_authors, size=n_videos)
    a_vec = rng.normal(0.0, 0.5, size=(n_authors, dim))
    # 20% of videos are hard-negative distractors: share author/tab traits with positives
    # but carry a strong negative true long-view offset
    distractor_mask = np.zeros(n_videos, dtype=bool)
    distractor_mask[: n_videos // 5] = True

    field_dims = [n_users, n_videos, n_authors, 4, 10]
    offsets = np.cumsum([0] + field_dims[:-1]).astype(np.int32)
    feature_dim = int(sum(field_dims))

    def _build_split(impr_per_user: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
        total = n_users * impr_per_user
        X = np.empty((total, 5), dtype=np.int32)
        y = np.empty(total, dtype=np.float32)
        users: list[str] = []
        row = 0
        for u in range(n_users):
            vids = rng.choice(n_videos, size=impr_per_user, replace=False)
            tabs = rng.integers(0, 4, size=impr_per_user)
            durs = rng.integers(0, 10, size=impr_per_user)
            # True long_view utility: user-video + user-author interaction - distractor penalty
            aff = (v_vec[vids] @ u_vec[u]) + 0.45 * (a_vec[video_author[vids]] @ u_vec[u])
            logits = aff - 1.35 * distractor_mask[vids].astype(np.float64) + 0.15 * (durs - 4.5)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15, 15)))
            labels = (rng.random(impr_per_user) < probs).astype(np.float32)
            # Guarantee non-degenerate mix for evaluation coverage
            if labels.sum() == 0:
                labels[int(np.argmax(logits))] = 1.0
            elif labels.sum() == impr_per_user:
                labels[int(np.argmin(logits))] = 0.0
            for k in range(impr_per_user):
                X[row, 0] = u + offsets[0]
                X[row, 1] = int(vids[k]) + offsets[1]
                X[row, 2] = int(video_author[vids[k]]) + offsets[2]
                X[row, 3] = int(tabs[k]) + offsets[3]
                X[row, 4] = int(durs[k]) + offsets[4]
                y[row] = labels[k]
                users.append(f"u{u}")
                row += 1
        return X, y, users

    splits = {
        "train": _build_split(train_impressions_per_user),
        "valid": _build_split(valid_impressions_per_user),
    }
    return splits, feature_dim


def _stratify_hard_negative_users(
    users: Sequence[str],
    labels: np.ndarray,
    baseline_scores: np.ndarray,
) -> tuple[set[str], set[str]]:
    """Split eligible valid users 50/50 into Hard-Negative vs Easy-Negative via frozen baseline margin.

    For each user with both positives and negatives, defines
    ``hardness_margin = max(baseline_neg_scores) - mean(baseline_pos_scores)``.
    Users at or above the median hardness margin form the Hard-Negative stratum
    (slates with strong high-scoring distractor negatives); users below form the
    Easy-Negative stratum.
    """
    by_user: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for u, y, s in zip(users, labels, baseline_scores):
        by_user[str(u)].append((float(y), float(s)))

    margins: list[tuple[str, float]] = []
    for u, rows in by_user.items():
        pos_scores = [s for y, s in rows if y > 0.5]
        neg_scores = [s for y, s in rows if y <= 0.5]
        if not pos_scores or not neg_scores:
            continue
        margin = max(neg_scores) - (sum(pos_scores) / len(pos_scores))
        margins.append((u, margin))

    if not margins:
        return set(), set()
    median_margin = float(np.median([m for _, m in margins]))
    hard_users = {u for u, m in margins if m >= median_margin}
    easy_users = {u for u, m in margins if m < median_margin}
    return hard_users, easy_users


def _evaluate_subset(
    starter_evaluate: Any,
    users: Sequence[str],
    labels: np.ndarray,
    scores: np.ndarray,
    allowed_users: set[str] | None = None,
) -> dict[str, float]:
    if allowed_users is None:
        raw = starter_evaluate.evaluate(list(users), labels, scores)
        n_users = len(set(users))
    else:
        idx = [i for i, u in enumerate(users) if str(u) in allowed_users]
        if not idx:
            return {"GAUC": 0.0, "nDCG@5": 0.0, "primary": 0.0, "users": 0}
        sub_u = [users[i] for i in idx]
        sub_y = labels[idx]
        sub_s = scores[idx]
        raw = starter_evaluate.evaluate(sub_u, sub_y, sub_s)
        n_users = len(allowed_users)
    return {
        "GAUC": round(float(raw["GAUC"]), 6),
        "nDCG@5": round(float(raw["nDCG@5"]), 6),
        "primary": round(float(raw["primary"]), 6),
        "users": int(n_users),
    }


def _train_group(
    group: str,
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    users_train: Sequence[str],
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    users_valid: Sequence[str],
    feature_dim: int,
    embedding_dim: int,
    learning_rate: float,
    l2: float,
    batch_size: int,
    epochs: int,
    patience: int,
    k_negatives: int,
    seed: int,
    starter_evaluate: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train one of Group A (BPR-1), B (BPR-K mean), or C (InfoNCE-K, T=1) on identical batches."""
    model = FactorizationMachine(
        feature_dim=feature_dim,
        embedding_dim=embedding_dim,
        learning_rate=learning_rate,
        l2=l2,
        seed=seed,
        optimizer_mode="sparse",
    )
    pair_index = build_same_user_pair_index(list(users_train), y_train)
    best_primary = float("-inf")
    best_epoch = 0
    best_scores: np.ndarray | None = None
    bad_epochs = 0
    total_steps = 0

    for epoch in range(epochs):
        # All three groups draw the EXACT SAME (pos, K negs) tensor and batch permutation!
        pos_idx, neg_idx, _cov = sample_same_user_groups(
            list(users_train),
            y_train,
            negatives_per_positive=k_negatives,
            seed=seed + epoch,
            pair_index=pair_index,
        )
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(len(pos_idx))
        for start in range(0, len(order), batch_size):
            batch_ord = order[start : start + batch_size]
            pos_batch = X_train[pos_idx[batch_ord]]
            neg_batch = X_train[neg_idx[batch_ord]]  # (B, K, F)
            if group == "A_bpr_1":
                model.pairwise_grouped_step(pos_batch, neg_batch[:, :1, :])
            elif group == "B_bpr_k_mean":
                model.pairwise_grouped_step(pos_batch, neg_batch)
            elif group == "C_infonce_k_t1":
                model.listwise_step(pos_batch, neg_batch, temperature=1.0)
            else:
                raise ValueError(f"unknown group: {group}")
            total_steps += 1

        scores = model.predict_scores(X_valid)
        val_metrics = starter_evaluate.evaluate(list(users_valid), y_valid, scores)
        primary = float(val_metrics["primary"])
        if primary > best_primary:
            best_primary = primary
            best_epoch = epoch + 1
            best_scores = scores.copy()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    assert best_scores is not None
    return best_scores, {"best_epoch": best_epoch, "total_update_steps": total_steps}


def run_bpr_infonce_mechanism_study(
    repo_root: Path,
    *,
    data_dir: Path | None = None,
    synthetic: bool = False,
    seeds: Sequence[int] = (0, 1, 2),
    k_negatives: int = 4,
    embedding_dim: int = 16,
    learning_rate: float = 0.005,
    l2: float = 1e-6,
    batch_size: int = 2048,
    epochs: int = 18,
    patience: int = 4,
    persist_outputs: bool = True,
) -> dict[str, Any]:
    """Run the full 3-group mechanism study + K=1 equivalence check + hard-negative stratification."""
    t0 = time.monotonic()
    repo_root = repo_root.resolve()
    starter_evaluate = importlib.import_module("starter.evaluate")

    # 1. Mathematical equivalence self-check (fail-closed)
    equiv = verify_k1_t1_equivalence(seed=42)
    if not equiv["all_passed"]:
        raise RuntimeError(f"K=1 T=1 BPR/InfoNCE equivalence self-check FAILED: {equiv}")

    # 2. Load data (strictly train + valid only, test_access=False)
    if synthetic:
        splits, feature_dim = generate_hard_negative_synthetic_splits(seed=0)
        X_train, y_train, users_train = splits["train"]
        X_valid, y_valid, users_valid = splits["valid"]
        data_source = "synthetic_hard_negative_benchmark(360u x 160v)"
    else:
        target_dir = (data_dir or (repo_root / "data")).resolve()
        starter_data = importlib.import_module("starter.data")
        raw_splits = starter_data.load(str(target_dir))
        if raw_splits.get("test"):
            raw_splits = {"train": raw_splits["train"], "valid": raw_splits["valid"]}
        encoded, feature_dim = starter_data.encode(raw_splits)
        X_train, y_train, users_train = encoded["train"]
        X_valid, y_valid, users_valid = encoded["valid"]
        data_source = f"kuairand_train_valid_only({target_dir.name})"

    # 3. Frozen pre-study pointwise baseline for hard-negative stratification (before A/B/C)
    base_fm = FactorizationMachine(
        feature_dim=feature_dim,
        embedding_dim=embedding_dim,
        learning_rate=learning_rate,
        l2=l2,
        seed=0,
        optimizer_mode="sparse",
    )
    rng_b = np.random.default_rng(0)
    for _ep in range(min(5, epochs)):
        order = rng_b.permutation(len(y_train))
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            base_fm.step(X_train[idx], y_train[idx])
    baseline_valid_scores = base_fm.predict_scores(X_valid)
    hard_users, easy_users = _stratify_hard_negative_users(
        users_valid, y_valid, baseline_valid_scores
    )

    # 4. Run Groups A, B, C across all seeds with identical positive/negative draws
    groups = ("A_bpr_1", "B_bpr_k_mean", "C_infonce_k_t1")
    per_seed_results: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {
        g: {"overall": [], "hard": [], "easy": [], "gauc": [], "ndcg5": []}
        for g in groups
    }

    for seed in seeds:
        seed_row: dict[str, Any] = {"seed": int(seed), "groups": {}}
        for grp in groups:
            scores, train_meta = _train_group(
                grp,
                X_train=X_train,
                y_train=y_train,
                users_train=users_train,
                X_valid=X_valid,
                y_valid=y_valid,
                users_valid=users_valid,
                feature_dim=feature_dim,
                embedding_dim=embedding_dim,
                learning_rate=learning_rate,
                l2=l2,
                batch_size=batch_size,
                epochs=epochs,
                patience=patience,
                k_negatives=k_negatives,
                seed=int(seed),
                starter_evaluate=starter_evaluate,
            )
            ov = _evaluate_subset(starter_evaluate, users_valid, y_valid, scores, None)
            hd = _evaluate_subset(starter_evaluate, users_valid, y_valid, scores, hard_users)
            ez = _evaluate_subset(starter_evaluate, users_valid, y_valid, scores, easy_users)
            seed_row["groups"][grp] = {
                "overall": ov,
                "hard_negative_users": hd,
                "easy_negative_users": ez,
                **train_meta,
            }
            agg[grp]["overall"].append(ov["primary"])
            agg[grp]["gauc"].append(ov["GAUC"])
            agg[grp]["ndcg5"].append(ov["nDCG@5"])
            agg[grp]["hard"].append(hd["primary"])
            agg[grp]["easy"].append(ez["primary"])

        g_res = seed_row["groups"]
        seed_row["deltas"] = {
            "B_minus_A_overall": round(
                g_res["B_bpr_k_mean"]["overall"]["primary"] - g_res["A_bpr_1"]["overall"]["primary"], 6
            ),
            "C_minus_B_overall": round(
                g_res["C_infonce_k_t1"]["overall"]["primary"] - g_res["B_bpr_k_mean"]["overall"]["primary"], 6
            ),
            "C_minus_B_hard_users": round(
                g_res["C_infonce_k_t1"]["hard_negative_users"]["primary"]
                - g_res["B_bpr_k_mean"]["hard_negative_users"]["primary"],
                6,
            ),
            "C_minus_B_easy_users": round(
                g_res["C_infonce_k_t1"]["easy_negative_users"]["primary"]
                - g_res["B_bpr_k_mean"]["easy_negative_users"]["primary"],
                6,
            ),
        }
        per_seed_results.append(seed_row)

    def _mean(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 6) if xs else 0.0

    def _std(xs: list[float]) -> float:
        return round(float(np.std(xs)), 6) if xs else 0.0

    group_summary = {
        g: {
            "overall_primary_mean": _mean(agg[g]["overall"]),
            "overall_primary_std": _std(agg[g]["overall"]),
            "overall_gauc_mean": _mean(agg[g]["gauc"]),
            "overall_ndcg5_mean": _mean(agg[g]["ndcg5"]),
            "hard_users_primary_mean": _mean(agg[g]["hard"]),
            "easy_users_primary_mean": _mean(agg[g]["easy"]),
        }
        for g in groups
    }

    b_minus_a = round(
        group_summary["B_bpr_k_mean"]["overall_primary_mean"]
        - group_summary["A_bpr_1"]["overall_primary_mean"],
        6,
    )
    c_minus_b_overall = round(
        group_summary["C_infonce_k_t1"]["overall_primary_mean"]
        - group_summary["B_bpr_k_mean"]["overall_primary_mean"],
        6,
    )
    c_minus_b_hard = round(
        group_summary["C_infonce_k_t1"]["hard_users_primary_mean"]
        - group_summary["B_bpr_k_mean"]["hard_users_primary_mean"],
        6,
    )
    c_minus_b_easy = round(
        group_summary["C_infonce_k_t1"]["easy_users_primary_mean"]
        - group_summary["B_bpr_k_mean"]["easy_users_primary_mean"],
        6,
    )

    report = {
        "schema_version": 1,
        "study": "bpr_vs_infonce_mechanism_ablation",
        "generated_at_utc": _utc_now(),
        "data_source": data_source,
        "test_access": False,
        "k_negatives": k_negatives,
        "seeds": [int(s) for s in seeds],
        "equivalence_self_check_k1_t1": equiv,
        "stratification": {
            "hard_negative_users": len(hard_users),
            "easy_negative_users": len(easy_users),
            "definition": "Frozen pointwise baseline FM median split on hardness_margin = max(neg_score) - mean(pos_score)",
        },
        "group_summary": group_summary,
        "mechanism_decomposition": {
            "A_to_B_more_negatives_same_step": b_minus_a,
            "B_to_C_joint_competition_overall": c_minus_b_overall,
            "B_to_C_joint_competition_hard_users": c_minus_b_hard,
            "B_to_C_joint_competition_easy_users": c_minus_b_easy,
            "hard_minus_easy_competition_advantage": round(c_minus_b_hard - c_minus_b_easy, 6),
            "hard_negative_hypothesis_supported": bool(c_minus_b_hard > c_minus_b_easy),
        },
        "per_seed": per_seed_results,
        "wall_time_seconds": round(time.monotonic() - t0, 4),
    }

    if persist_outputs:
        out_path = repo_root / "reports" / "bpr_infonce_mechanism_study.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 3-group BPR vs InfoNCE mechanism study.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Real KuaiRand train/valid directory")
    parser.add_argument("--synthetic", action="store_true", help="Run offline hard-negative synthetic study")
    parser.add_argument("--seeds", default="0,1,2", help="Comma-separated seeds")
    parser.add_argument("--k-negatives", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--no-persist", action="store_true")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    repo_root = Path(__file__).resolve().parents[1]
    report = run_bpr_infonce_mechanism_study(
        repo_root,
        data_dir=args.data_dir,
        synthetic=args.synthetic,
        seeds=seeds,
        k_negatives=args.k_negatives,
        epochs=args.epochs,
        persist_outputs=not args.no_persist,
    )
    gs = report["group_summary"]
    md = report["mechanism_decomposition"]
    print(f"=== Study 1: BPR vs InfoNCE Mechanism Study ({report['data_source']}) ===")
    print(
        f"K=1 T=1 Equivalence Self-Check: PASS "
        f"(dense diff={report['equivalence_self_check_k1_t1']['modes']['dense']['max_param_abs_diff']:.2e}, "
        f"sparse diff={report['equivalence_self_check_k1_t1']['modes']['sparse']['max_param_abs_diff']:.2e})"
    )
    print(
        f"Stratification: Hard-Negative Users={report['stratification']['hard_negative_users']}, "
        f"Easy-Negative Users={report['stratification']['easy_negative_users']}"
    )
    for grp, label in (
        ("A_bpr_1", "Group A (BPR-1)      "),
        ("B_bpr_k_mean", f"Group B (BPR-{args.k_negatives} mean) "),
        ("C_infonce_k_t1", f"Group C (InfoNCE-{args.k_negatives})  "),
    ):
        r = gs[grp]
        print(
            f"  {label}: Overall={r['overall_primary_mean']:.5f} (+/-{r['overall_primary_std']:.5f}) | "
            f"Hard={r['hard_users_primary_mean']:.5f} | Easy={r['easy_users_primary_mean']:.5f}"
        )
    print(
        f"Decomposition: A->B (more negs)={md['A_to_B_more_negatives_same_step']:+.5f} | "
        f"B->C (joint competition)={md['B_to_C_joint_competition_overall']:+.5f} | "
        f"B->C on Hard={md['B_to_C_joint_competition_hard_users']:+.5f} vs Easy={md['B_to_C_joint_competition_easy_users']:+.5f} "
        f"(Hard-Easy gap={md['hard_minus_easy_competition_advantage']:+.5f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
