#!/usr/bin/env python3
"""Build the read-only bilingual research demo from reviewed repository evidence.

This entry point intentionally has no dependencies outside the standard library.
It never scans artifacts, inspects credentials, or makes a model request.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.experiment_review import load_experiment_reviews

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tools/ui/research_demo.html"
# The written interpretations, sample sizes and table layout refer to these two
# specific studies. Review the captions when updating the published snapshot.
STRUCTURED = "reports/quant_structured_comparison.md"
COVERAGE = "reports/quant_coverage_ablation.md"
CAMPAIGN = "reports/quant_campaign_summary.json"
ATTRIBUTION = "reports/quant_attribution_2x2.json"
HISTORY = "coordination/experiment_history.jsonl"
EDITIONS = {
    STRUCTURED: "4cd61ac6c12c59625df159f3e2ef0cb34f1dfeb2bb37c9a8c1bc7fcbad502b96",
    COVERAGE: "a9ec8188b83299af2d1d8755570e781447fabe90ff518cb524a5cf3823af1d6f",
}


def _study(structured: str, coverage: str) -> dict:
    def row(report, label):
        (line,) = [line for line in report.splitlines() if line.startswith(f"| {label} |")]
        return [s.strip().replace("−", "-").replace(",", "") for s in line.split("|")[2:-1]]

    before_after = [row(structured, key) for key in ("有效配对", "完成搜索", "总 token")]
    arms = [row(coverage, key) for key in ("固定规则", "一次性规划", "逐步无反馈", "逐步有反馈")]
    overall = [float(r[1]) for r in arms] + [float(row(coverage, "有反馈减无反馈")[1])]
    windows = [[float(v) for v in row(coverage, name)] for name in ("2023 上半年", "2023 下半年", "2024 上半年")]
    for i, score in enumerate(overall):
        if abs(sum(w[i] for w in windows) / len(windows) - score) > 0.000002:
            raise ValueError("Inconsistent window mean")
    ablations = []
    for name in ("结构化解码", "因子集合去重", "反馈及动作约束"):
        completed, matched, _, effect, _ = row(coverage, name)
        ablations.append([completed, matched, None if effect == "无法估计" else float(effect)])
    return {
        "scores": [overall, *windows], "tokens": [int(r[4]) for r in arms],
        "calls": [int(r[3]) for r in arms], "reliability": before_after, "ablations": ablations,
    }


def _quant(run: dict, attribution: dict) -> dict:
    keys = ("data_hash", "commit_sha", "transaction_cost_bps", "maximum_development_date", "protected_quant_files")
    if (any(run[k] != attribution[k] for k in keys) or run["planner_mode"] != "rule"
            or any(doc["test_access"] is not False for doc in (run, attribution))
            or run["protected_quant_files"]["all_ok"] is not True
            or run["n_assets"] != 25 or run["execution_lag_days"] != 1 or run["transaction_cost_bps"] != 10
            or run["maximum_development_date"] != "2024-06-30" or len(run["folds"]) != 3
            or not any(r["experiment_id"] == "qexp_003" and r["decision"] == "REJECT_LOOKAHEAD"
                       and r["canary_passed"] is False for r in run["experiments"])):
        raise ValueError("Incompatible quant evidence")
    base, best = run["baseline"], run["champion"]
    cells = attribution["cells"]
    fields = ("net_sharpe", "rank_ic", "max_drawdown", "daily_turnover")
    grid = [[cells[key][k] for k in fields] for key in ("S0_P0", "S0_P1", "S1_P0", "S1_P1")]
    for key, case, values in (("qexp_000", base, grid[0]), ("qexp_007", best, grid[3])):
        if case["experiment_id"] != key or values != [case[k] for k in fields]:
            raise ValueError("Campaign and attribution disagree")
    a, b, c, d = [r[0] for r in grid]
    parts = attribution["attribution"]["net_sharpe"]
    for key, expected in (("total_delta", d-a), ("signal_shapley_contribution", (c-a+d-b)/2),
                          ("portfolio_shapley_contribution", (b-a+d-c)/2)):
        if not math.isclose(parts[key], expected, abs_tol=0.000002):
            raise ValueError("Inconsistent signal and portfolio decomposition")
    x, y = base["equity_curve"], best["equity_curve"]
    if not x or [v["date"] for v in x] != [v["date"] for v in y]:
        raise ValueError("Unmatched NAV dates")
    if parts["portfolio_shapley_contribution"] <= parts["signal_shapley_contribution"] or d <= a:
        raise ValueError("Attribution no longer matches the reviewed interpretation")
    if len(x) != 373 or any(not 0.8 <= point["nav"] <= 1.1 for point in x + y):
        raise ValueError("NAV series outside the reviewed chart range")
    return {
        "grid": grid, "curve": [[u["date"], u["nav"], v["nav"]] for u, v in zip(x, y)],
        "split": [parts[k + "_shapley_contribution"] for k in ("signal", "portfolio")],
        "dsr": best["deflated_sharpe_ratio"],
    }


def collect_demo(repo: Path) -> dict:
    repo = repo.resolve()
    sources = {}

    def read(name):
        path = (repo / name).resolve()
        path.relative_to(repo)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if name in EDITIONS and EDITIONS[name] != digest:
            raise ValueError(f"Unreviewed study revision in {name}")
        sources[name] = digest
        return raw.decode("utf-8")

    agent = _study(read(STRUCTURED), read(COVERAGE))
    quant = _quant(json.loads(read(CAMPAIGN)), json.loads(read(ATTRIBUTION)))
    decisions = [json.loads(line) for line in read(HISTORY).splitlines() if line.strip()]
    cases = load_experiment_reviews(repo, decisions)
    reviews = []
    for key in ("exp_001", "exp_002"):
        case = cases[key]
        if "error" in case or case["champion"] != "exp_001":
            raise ValueError(f"Unverified ranking evidence for {key}")
        # Project just the decision and numeric scores. Never embed raw notes,
        # configs, prediction paths, local runtime metadata or an entire report.
        reviews.append({
            "id": key, "keep": case["decision"] == "KEEP", "delta": case["delta"],
            "floor": case["absolute_floor"], "gain": case["minimum_gain"],
            "rows": case["candidate"]["rows"], "users": case["candidate"]["users"],
            "scores": [[case[s][k] for k in ("GAUC", "nDCG@5", "primary")] for s in ("baseline", "candidate")],
        })
        for name, content in case["sources"].items():
            if name.endswith("_evaluation_result.md"):
                sources[name] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return {"agent": agent, "quant": quant, "reviews": reviews, "sources": sources}


def render_demo(repo: Path) -> str:
    data = json.dumps(collect_demo(repo), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__RESEARCH_DATA__", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/portfolio/BOB-Agent-V2.html")
    path = parser.parse_args().output
    html = render_demo(ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    print(path.resolve().as_uri())


if __name__ == "__main__":
    main()
