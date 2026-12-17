# Research demo

[English](https://joshpeng600.github.io/BOB-AGENT-V2/#agent/en) · [中文](https://joshpeng600.github.io/BOB-AGENT-V2/) · [Quant attribution](https://joshpeng600.github.io/BOB-AGENT-V2/#quant/en) · [Ranking decisions](https://joshpeng600.github.io/BOB-AGENT-V2/#review/en)

The Pages site serves only the static replay. To rebuild the same file locally, use the steps below.

A read-only walkthrough of BOB-Agent V2. Both the English and Chinese interfaces work offline. Start in the repository root. A clean V2 checkout is sufficient.

```bash
git clone https://github.com/joshpeng600/BOB-AGENT-V2.git
cd BOB-AGENT-V2
python3 tools/research_demo.py
```

Open the printed file URL in a browser. Only the Python standard library is required. Select **EN** for English. With Control Tower running, **研究演示 · Demo** opens the same page at `/demo`. Append `#agent/en`, `#quant/en` or `#review/en` to open an English view directly.

## A 90-second walkthrough

| Time | Action | What it demonstrates |
| --- | --- | --- |
| 0–30 s | Open **Agent evaluation**. Select 2023 H2, then 2024 H1. | Adaptive minus no-feedback net Sharpe changes from −0.473175 to +0.003110. Each half-year has two seeds. Only completed equal-call pairs count. |
| 30–45 s | Return to **All**. Compare the reliability and ablation tables. | Constrained decoding, prompt changes and deduplication raised matched coverage to 6/6. Without constrained decoding, no pair completed in the later ablation. Its Sharpe effect is unknown. |
| 45–70 s | Open **Quant attribution**. Move the slider or use the arrow keys. | Inspect 373 recorded NAV points. The 2×2 comparison separates signal selection from portfolio controls. T+1 execution and 10 bps one-way costs apply. |
| 70–90 s | Open **Ranking review**, switch from `exp_001` to `exp_002` and open **Sources**. | Replay the two V1 decisions. Inspect both promotion criteria and the hashes of the source reports. |

For a quant-first presentation start with the NAV view. Explain why carrying positions across folds changed the reported result, then show the [evaluator audit](../reports/quant_evaluator_comparison.md). Keep the rule backtest separate from the planner benchmark.

## What can be shared

`artifacts/portfolio/BOB-Agent-V2.html` is the single-file replay. It uses an allowlist of recorded metrics, aggregate portfolio curves and source digests. It contains no workbench execution controls. Preview the exact file before sharing. Generating it does not train a model, call a provider, or read the local `artifacts/agent_value` runs.

The [workbench](../README.md#run-control-tower-and-tests) and its full dashboard export contain more information, including local repository state. Use them for local diagnosis. The demo presents a reviewed edition of the [published studies](../reports/quant_coverage_ablation.md). A changed study digest requires an explicit review of the captions and tables in [the exporter](../tools/research_demo.py). The live demo endpoint returns HTTP 409 for missing or inconsistent evidence.

## Optional checks

After installing the project requirements, run the following commands from the repository root.

```bash
python3 scripts/check_repository_contracts.py
python3 scripts/check_protected_files.py
python3 -m unittest discover -s tests -v
python3 tools/run_agent_cycle.py --experiment exp_002 --action report
```

The last command reads the ranking history and writes local summaries under `artifacts/agent_cycle/`. It does not advance the campaign. See [technical reference](REFERENCE.md) for operations and [feedback study](../tools/FEEDBACK_STUDY.md) for protocol reproduction.
