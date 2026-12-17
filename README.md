# BOB-Agent V2

**A multi-agent experiment platform for machine learning and quantitative research.**

Can a model use feedback to choose better strategies? BOB-Agent lets you compare planners with the same search budget, inspect a rejected model change and trace each result back to its evaluation record.

**[Open live demo](https://joshpeng600.github.io/BOB-AGENT-V2/#agent/en)** · [在线演示](https://joshpeng600.github.io/BOB-AGENT-V2/) · [Quant attribution](https://joshpeng600.github.io/BOB-AGENT-V2/#quant/en)

[中文介绍](docs/README.zh-CN.md) · [Interactive demo](docs/DEMO.md) · [Architecture](docs/ARCHITECTURE.md) · [Operator reference](docs/REFERENCE.md) · [Study protocols](tools/FEEDBACK_STUDY.md) · [Source revisions](docs/SOURCE_REVISIONS.md)

![Separate evaluation paths for ranking and ETF strategies, with a common review interface](docs/research-flow.svg)

## Try the demo

Run from the repository root with Python 3.10 or newer. The command prints a local file URL. Open it in a browser to switch between English and Chinese, compare windows and inspect source hashes.

```bash
python3 tools/research_demo.py
```

The [exporter](tools/research_demo.py) builds one standalone HTML file from tracked evidence. It needs no packages, datasets, API keys or network access. The file contains recorded results and has no training or execution controls.

## What the experiments show

| Question | Result | Evidence |
| --- | --- | --- |
| Can the planners complete a fair comparison? | With constrained JSON, revised prompts and deduplication, matched pairs rose from **0/6 to 6/6**. Total tokens fell **33.9%** under the same budget. | [Before](reports/quant_feedback_development.md) · [After](reports/quant_structured_comparison.md) |
| Did feedback help? | Across three retrospective windows, the adaptive planner scored **0.1567 lower** in mean outer net Sharpe than sequential search without feedback. It used **33.8% more tokens**. | [Four planners and three ablations](reports/quant_coverage_ablation.md) |
| What changed the rule portfolio? | On 25 ETFs, net Sharpe went from **−1.795 to +0.423** and max drawdown from **19.61% to 6.02%**. A 2×2 study attributed **48.49%** of the Sharpe change to signal choice and **51.51%** to portfolio controls. | [Evaluator audit](reports/quant_evaluator_comparison.md) · [Attribution](reports/quant_attribution_2x2.json) |

The quant rule study and the planner comparison use different selection procedures. The rule result is a historical, three-fold development backtest with T+1 execution and 10 bps one-way costs. The two planner seeds share each market window. These results do not establish live performance. The official holdout stays locked.

## Verified experiment trajectory

V2 replays the two V1 decisions in Control Tower. The task ranks items within each user. GAUC and nDCG@5 are combined as their
arithmetic mean (the primary metric), and a candidate must beat its approved
baseline by strictly more than `0.002`.

| Experiment | Single scientific change | Baseline primary | Candidate primary | Delta | Decision | Champion after decision |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `exp_001` | pointwise BCE → same-user BPR | 0.601468756352959 | 0.603871007132627 | +0.0024022507796679 | ACCEPT / KEEP | `exp_001` |
| `exp_002` | BPR negatives per positive: 1 → 2 | 0.603871007132627 | 0.6032604702292279 | -0.0006105369033990726 | REJECT | `exp_001` |

The trajectory comes from V1's independent validation records. Review the
[accepted change](coordination/inbox/E/exp_001_fresh_44fd36_evaluation_result.md) and
[rejected follow-up](coordination/inbox/E/exp_002_evaluation_result.md) in the demo's **Ranking review** tab.

## What changed in V2

[BOB-Agent V1](https://github.com/joshpeng600/BOB-AGENT-PUBLIC) established five research roles and the original KuaiRand ranking decisions. V2 builds on that team project with an independently developed experiment platform and quant research workflow.

| Component | Implementation |
| --- | --- |
| Experiment orchestration | [Role routing](tools/orchestrator/backends.py) across Codex, Claude, Gemini and HTTP backends, [bounded execution](tools/run_agent_cycle.py), [hashed artifact transfers](tools/orchestrator/artifact_store.py) and [telemetry](tools/orchestrator/telemetry.py) |
| ML engineering | [Causal rolling features](src/data/feature_pipeline.py), [InfoNCE](src/training/infonce.py), [model registry](src/models/registry.py), [multi-seed evaluation](tools/run_experiment.py) and [checkpoint recovery](src/training/checkpoint.py) |
| Agent evaluation | [Constrained decoding](tools/quant_decoder.py), [factor-set exclusions and feedback](src/quant/search_policy.py), [paired planner benchmark](tools/agent_value_benchmark.py) and [ablation analysis](tools/coverage_analysis.py) |
| Quant research | [Future-data perturbation checks](src/quant/canary.py), [continuous walk-forward evaluation](src/quant/evaluator.py) and [2×2 attribution](tools/quant_attribution_study.py) |
| Review | [Control Tower](tools/control_tower.py), [ranking evidence checks](tools/experiment_review.py) and [offline bilingual replay](tools/ui/research_demo.html) |

## Run Control Tower and tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/control_tower.py --serve --port 8765
```

Open the loopback URL printed by the server. Select **研究演示 · Demo** for the read-only view or **实验复核** to inspect the full ranking decisions. The live workbench can also run local tools. Share only the dedicated read-only export when presenting results.

```bash
python scripts/check_repository_contracts.py
python scripts/check_protected_files.py
python -m unittest discover -s tests -v
```

Optional LightGBM and PyTorch tests use `python -m pip install -e ".[ml]"`. See [installation options](docs/REFERENCE.md#installation--layered-dependencies), [automation](docs/AGENT_CYCLE_AUTOMATION.md) and the [evaluation contract](docs/EVALUATION_CONTRACT.md) for details.

[MIT license](LICENSE)
