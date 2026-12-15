# BOB-Agent V2 & BOB-Quant

**A safety-gated, pluggable multi-agent platform for reproducible ML & quantitative alpha research.**

BOB-Agent V2 turns iterative ML and quantitative strategy research into a strictly auditable,
fail-closed engineering loop: propose one falsifiable hypothesis (via deterministic rules or
multi-LLM backends), run automated anti-leakage verification, evaluate out-of-sample with
SHA-256 locked evaluators, apply multi-seed / multi-fold statistical promotion gates, and
inspect everything in an interactive **Control Tower Workbench**.

### Dual-Domain Verified Benchmarks (`test_access=false` everywhere)

| Domain / Task | Baseline | Verified Champion | Key Improvement | Anti-Leakage & Integrity |
| :--- | :--- | :--- | :--- | :--- |
| **RecSys Ranking** (`kuairand_within_user_ranking`) | Pointwise FM (`0.6015` valid primary) | `exp_001` Same-User BPR (`0.6039`, `exp_003` InfoNCE multi-seed ready) | `+0.0024` primary (`> ε=0.002`) | 7/7 `starter/` SHA-256 locked + causal rolling features |
| **Quant Alpha** (`quant_cross_sectional_alpha`, 25 US ETFs, T+1, 10 bps) | `qexp_000` 20d Momentum (Net Sharpe `-1.795`, MDD `19.61%`, Turn `37.8%/d`) | `qexp_007` Inv-Vol Crash-Protected Walk-Forward Ridge (Net Sharpe **`+0.423`**, DSR `0.192`, Beta `+0.09`, MDD **`6.02%`**, Turn **`9.5%/d`**) | **`+2.218` OOS Net Sharpe**, MDD `-13.6 pp`, Turnover `-75%` | 2/2 Quant evaluator/canary SHA-256 locked + automated future-perturbation Canary (`qexp_003` leaky control auto-blocked) |

The rule campaign and 2×2 attribution use the continuous walk-forward evaluator at `7e55797`. The three-arm LLM benchmark retains its original evaluator. [Old and new results, input hashes and reproduction commands](reports/quant_evaluator_comparison.md).

Open **实验复核** in Control Tower to review `exp_001` or `exp_002`. The same view is available in standalone HTML exports. Expand an evidence filename to inspect the evaluation or decision and use **导出复核记录** to save the comparison.

### V2 Platform Architecture

```mermaid
flowchart TD
    UI["Control Tower Workbench<br/>(HTTP CSRF/413 Hardened + Live Quant & Sandbox Lab)"] --> Orch["Tiered Governance Orchestrator<br/>(7-Step Standard / 4-Step config_only Fast-Track)"]
    Orch --> Backends["Pluggable AgentBackend<br/>(codex / claude / gemini / http_api)"]
    Orch --> Store["SHA-256 ArtifactStore<br/>(file:// · s3:// · gh-release://)"]
    Orch --> Tasks["TaskContract + TaskAdapter Registry"]
    Tasks --> RecSys["KuaiRand RecSys Plugin<br/>(Sparse FM / NFM / InfoNCE / LightGBM / DeepFM)"]
    Tasks --> Quant["BOB-Quant Alpha Plugin<br/>(Canary Auditor · T+1 10bps · Walk-Forward · DSR · Risk-Parity)"]
    RecSys --> Gate["Role E Immutable Evaluator (SHA-256 Locked) + GitHub 4/4 CI Gate"]
    Quant --> Gate
```

## What the system does

```mermaid
flowchart LR
    A["A · Plan & approve"] --> C["C · Data & features"]
    A --> D["D · Model & training"]
    C --> B["B · Validate & run"]
    D --> B
    B --> S["Synthetic smoke"]
    S --> G{"Public-valid gate"}
    G -->|approved| V["Public-valid run"]
    V --> E["E · Independent evaluation"]
    E --> Q{"Strict improvement?"}
    Q -->|yes| K["ACCEPT · update champion"]
    Q -->|no| R["REJECT · keep champion"]
    K --> M["Experiment memory"]
    R --> M
    M --> A
```

Each role has separate write authority and passes evidence through a pull request:

| Role | Responsibility | Independence boundary |
| --- | --- | --- |
| A — Controller | Plans one-variable experiments, approves gates, integrates decisions | Does not implement or evaluate its own research change |
| B — Harness & reliability | Validates contracts, runs approved jobs, freezes artifacts | Does not approve scientific scope or score its own output |
| C — Data & features | Defines development data, leakage rules, and feature proposals | Does not change model or evaluation logic |
| D — Models & training | Implements models, objectives, samplers, and training | Does not change data boundaries or official evaluation |
| E — Independent evaluator | Audits immutable predictions and produces valid-only metrics | Does not train models or alter candidate outputs |

See [Architecture](docs/ARCHITECTURE.md) for the role and evidence boundaries.

## Three-minute quick start — no dataset required

Python 3.10+ is recommended.

```bash
git clone https://github.com/joshpeng600/BOB-AGENT-PUBLIC.git
cd BOB-AGENT-PUBLIC
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/run_agent_cycle.py --experiment exp_002 --action report
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

The final command is a **read-only demonstration** of the repository's recorded
state. It does not propose, create, train, or evaluate a new experiment. It reads the
completed `exp_001`/`exp_002` history, reports A as the next legal receiver, shows
the closed public-valid gate and `test_access=false`, and writes only ignored runtime
summaries below `artifacts/agent_cycle/exp_002/`.

For a guided recording sequence, use [the demo guide](docs/DEMO.md).

## Verified experiment trajectory

The task ranks items within each user. GAUC and nDCG@5 are combined as their
arithmetic mean (the primary metric), and a candidate must beat its approved
baseline by strictly more than `0.002`.

| Experiment | Single scientific change | Baseline primary | Candidate primary | Delta | Decision | Champion after decision |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `exp_001` | pointwise BCE → same-user BPR | 0.601468756352959 | 0.603871007132627 | +0.0024022507796679 | ACCEPT / KEEP | `exp_001` |
| `exp_002` | BPR negatives per positive: 1 → 2 | 0.603871007132627 | 0.6032604702292279 | -0.0006105369033990726 | REJECT | `exp_001` |

The trajectory is the product story: the system found a valid improvement, then
rejected a plausible but regressing follow-up and retained the verified champion.
The numbers above come from committed, independent E valid-only evidence:
[exp_001](coordination/inbox/E/exp_001_fresh_44fd36_evaluation_result.md) and
[exp_002](coordination/inbox/E/exp_002_evaluation_result.md). Quarantined PR #25
evidence is not used.

**The product is the learning loop, not a single score.** The two scores are evidence
that the agent can remember a successful change, test a plausible follow-up, reject a
regression, and keep the verified champion. `exp_001` and `exp_002` are therefore the
first two recorded learning steps of BOB-Agent rather than two standalone leaderboard
submissions.

## Agent-cycle interface

`tools/run_agent_cycle.py` is a conservative, state-driven asynchronous
coordinator. Its currently implemented actions are:

| Action | Purpose | Mutating? |
| --- | --- | --- |
| `status` | Show the current legal receiver and cycle state (default) | Only ignored runtime summaries |
| `report` | Render state, experiment comparison, and demo summary | Only ignored runtime summaries |
| `step` | Dispatch one legal role; requires `--execute` | Yes, through a role worktree and PR |
| `run` | Advance an A-authorized bounded campaign across legal role/PR/CI transitions (supports `standard` 7-step and `config_only` 4-step fast-track) | Yes; fail-closed and resumable within recorded limits |
| `sandbox-run` | Run a single-machine governed `A → B → E → A` cycle with SHA-256 handoff and real wall-time telemetry (no GitHub/Codex required) | Writes ignored artifacts under `artifacts/agent_cycle/` |
| `watch-pr` | Inspect a PR and the four required checks | Read-only unless `--auto-merge` is explicitly supplied |
| `handoff` | Hash large local artifacts for private transfer | Writes an ignored handoff manifest |

### Control Tower Workbench & Platform Plugins

Inspect repository state, live protected `starter/` SHA-256 verification, tiered role pipelines (`standard` 7-step vs `config_only` 4-step), champion trajectory charts, multi-seed telemetry, pluggable `AgentBackend` (`codex` / `claude` / `gemini` / `http_api`), cross-host `ArtifactStore` (`file://` / `s3://` / `gh-release://`), declarative `governance/task_contract.json` (`TaskAdapter`), and interactive Human Gate Authorization / Local Sandbox tools with zero extra web dependencies:

```bash
# Export a standalone offline HTML workbench snapshot
python tools/control_tower.py --export artifacts/control_tower.html

# Launch the interactive local Control Tower server (GET /api/overview, POST /api/authorization-preview, POST /api/sandbox-run)
python tools/control_tower.py --serve --port 8765

# Route different roles to different AgentBackends
python tools/run_agent_cycle.py --action step --execute --agent-backend codex --role-backends A=claude,E=gemini
```

## Safety model

BOB-Agent separates three evidence tiers:

| Tier | Purpose | What it may prove |
| --- | --- | --- |
| Synthetic fixture | Bounded interface smoke without KuaiRand | Code paths and contracts are operable; never model quality |
| Public validation | Approved train/valid research iteration | GAUC, nDCG@5, ACCEPT/REJECT, and champion selection |
| Hidden test | External final evaluation | Never visible to the ordinary orchestrated agent workflow |

The development split is fixed by date: train `20220408–20220421`, validation
`20220422–20220428`; development is capped at `20220428`. Public-valid execution
is double locked. A one-step run needs repository gate state plus the operator's
explicit `--allow-real-valid` flag. A continuous campaign instead needs both the
current experiment's allowed gate and A's unchanged, explicit bounded authorization
with `automatic_public_valid=true`. The orchestrated workflow never accesses or
scores test data and records `test_access=false`. Hidden test and final approval are
never authorized inside an ordinary campaign. A final approval can only freeze a
label-free submission with `tools/final_submission.py`; hidden-test scoring is absent
locally and must occur on the organizer side.

Additional safeguards include:

- SHA-256 pins for the seven canonical `starter/` files;
- fail-closed JSON/JSONL contracts and full 40-character Git provenance;
- clean-worktree binding for formal run evidence;
- immutable prediction/checkpoint/config hashes;
- four required GitHub Actions checks before integration;
- small evidence in Git and byte-hashed private handoff for large artifacts;
- no committed datasets, predictions, checkpoints, credentials, or generated runs.

See [Evaluation contract](docs/EVALUATION_CONTRACT.md) for exact rejection rules.

## Data

Formal experiments use the KuaiRand-Pure data layout expected by
`starter/data.py`. Obtain the dataset from its official distribution and place it
outside Git in `data/` (already gitignored). Never commit downloaded data. The
quick start and three-minute demo do not require KuaiRand or any real user records.

To verify environment, dataset, credentials, and `exp_003` (`same_user_infonce`,
`config_only` governance tier) readiness in one command:

```bash
python3 tools/env_readiness.py
```

## BOB-Quant: Cross-Sectional Multi-Asset Alpha Extension

To prove that `BOB-AGENT-V2`'s governance engine generalizes beyond recommender systems,
the repository ships a full quantitative finance vertical plugin (`quant_cross_sectional_alpha`
in `src/quant/` and `governance/quant_task_contract.json`) featuring:

- **SHA-256 Locked Quant Referee (`governance/quant_protected_files.json`)**: pins
  `src/quant/evaluator.py` and `src/quant/canary.py`, enforced both before every campaign
  and inside GitHub Actions `contracts` CI;
- **Automated Look-Ahead Bias Canary (`src/quant/canary.py`)**: perturbs all future OHLCV
  bars after probe timestamps and fails closed (`REJECT_LOOKAHEAD`) if any historical
  factor/signal changes;
- **Institutional Risk & Statistical Rigor (`src/quant/evaluator.py`)**: strict T+1
  execution, 10 bps one-way transaction costs, causal Inverse-Volatility risk-parity
  weighting, **Bailey–López de Prado Deflated Sharpe Ratio (DSR)** for multiple-testing
  correction, SPY **Market Beta** neutrality check, and locked holdout (`test_access=false`);
- **Dual-Mode Strategist (`--planner rule|llm`)**: deterministic 8-iteration campaign OR
  live LLM strategist (`src/quant/planner.py`) proposing structured JSON hypotheses with
  schema repair retries and token tracking;
- **Verified Real-Market Results (25 US ETFs, 2018–2024, holdout `2024-07..2025-12` locked)**:
  `qexp_007` (`inv_vol_crash_protected_ridge`) lifts 3-fold OOS Net Sharpe from `-1.795`
  (`mom_20d` baseline) to **`+0.423`** (`ΔSharpe=+2.218`, `DSR=0.192`, `RankIC=+0.0262`,
  `Beta=+0.087`), cuts Max Drawdown from `19.61%` to `6.02%` and daily turnover from
  `37.8%` to `9.5%`, while automatically blocking a leaky control (`qexp_003`).

```bash
# 1. Fetch 25 public US multi-asset ETF daily OHLCV CSVs into gitignored data/quant/
python3 tools/quant_fetch_data.py --output-dir data/quant

# 2. Run the 0-intervention campaign (rule mode, or --planner llm --agent-backend http_api)
python3 tools/quant_research_loop.py --data-dir data/quant

# 3. Launch Control Tower with Live Quant Factor & Canary Lab (POST /api/quant-backtest)
python3 tools/control_tower.py --serve --port 8765
```

## Scientific Deep-Dive Studies (Beyond Leaderboard Chasing)

To move from *"which config won"* to *"why it won, under what conditions, and how much the
closed-loop Agent itself contributed"*, the repository ships three reproducible scientific
studies (`reports/`):

1. **RecSys Mechanism Study (`tools/bpr_infonce_mechanism_study.py`)**:
   - First runs a mandatory **`K=1, T=1.0` mathematical & numerical equivalence self-check**
     between `pairwise_grouped_step` and `listwise_step` with shared `user_id`s (zero-sum
     float64 linear gradient conservation brings `loss_diff = 0.0`, `max_param_diff = 3.91e-8`).
   - Runs strict ceteris-paribus 3-group ablation sharing identical `(pos, 4 negs)` batches
     and update counts: **A (`BPR-1`)** vs **B (`BPR-4 mean`)** vs **C (`InfoNCE-4, T=1`)**,
     stratified into balanced 50/50 **Hard-Negative vs Easy-Negative Users** via a frozen
     pre-study baseline (`reports/bpr_infonce_mechanism_study.json`).
2. **Quant 2×2 Attribution Study (`tools/quant_attribution_study.py`, real 25 US ETFs)**:
   - Separates **Prediction Signal (`S0` 20d Momentum vs `S1` 4-Factor Ridge)** from
     **Portfolio/Risk/Cost Control (`P0` Equal/Raw vs `P1` Inv-Vol + EMA-10 + Buffer-0.35)**
     under identical 3-fold Walk-Forward OOS folds and 10 bps cost (`reports/quant_attribution_2x2.json`):
     - `S0 × P0`: Net Sharpe `-1.795` | Gross `-0.367` | RankIC `-0.0149` | MDD `19.61%` | Turn `37.8%`
     - `S0 × P1`: Net Sharpe `-0.988` | Gross `-0.246` | RankIC `-0.0034` | MDD `9.79%` | Turn `17.2%`
     - `S1 × P0`: Net Sharpe `-1.055` | Gross `+0.284` | RankIC `+0.0202` | MDD `9.18%` | Turn `29.3%`
     - `S1 × P1`: Net Sharpe **`+0.423`** | Gross **`+0.906`** | RankIC **`+0.0262`** | MDD **`6.02%`** | Turn **`9.5%`**
   - **Shapley Attribution**: **78.7%** of `RankIC` gain and **70.8%** of pre-cost `Gross Sharpe`
     gain come from the **Prediction Signal** (`S1`), while **Net Sharpe (`+2.218`)** splits
     **48.5% Signal (`+1.075`) + 51.5% Portfolio/Cost Control (`+1.143`)** with **`+0.672` synergy**.
3. **Historical three-arm benchmark (original evaluator, 25 US ETFs)**:
   - Evaluates **Arm 1 (`Rule-Fixed`)** vs **Arm 2 (`LLM-OneShot`, writes all steps upfront)** vs
     **Arm 3 (`LLM-Adaptive`, sees intermediate OOS feedback)** on one shared 12-month
     outer window (`2023-07..2024-06`) after searching on `2022-01..2023-06`
     (official `2024-07..2025-12` holdout remains 100% locked, `test_access=false`).
   - Empirical 2-round live NVIDIA NIM (`nemotron-3.5-bolt-e4b`, budget=6) findings
     (`reports/agent_value_benchmark.json`):
     - `Rule-Fixed`: Blind Sharpe `-3.061` (MDD `15.5%`, `0` tokens)
     - `LLM-OneShot`: Blind Sharpe `-0.916 ± 2.145` (`+1.230` in R1, `-3.061` in R2; `1,848` tokens — high variance)
     - `LLM-Adaptive`: Blind Sharpe `-1.418 ± 0.000` (MDD `6.4%`, `+1.643` over Rule-Fixed across two runs, `12,319` tokens). Both repeats share the same market window and planning frequency differs between arms.

```bash
python3 tools/bpr_infonce_mechanism_study.py --synthetic --seeds 0,1,2
python3 tools/quant_attribution_study.py --data-dir data/quant
```

### Four-arm feedback study

Run the offline check with the [versioned protocol](configs/benchmarks/agent_value_v2.json).

```bash
python3 tools/agent_value_benchmark.py --synthetic --mock-llm
python3 tools/control_tower.py --export artifacts/experiment-review.html
```

Open **反馈对照** to inspect the latest local run by window. Each run writes a fresh
`artifacts/agent_value/<run>/report.json` and `results.csv`. The historical
[three-arm report](reports/agent_value_benchmark.json) uses the earlier evaluator.

| Planner | Proposal timing | Visible after the common baseline |
|---|---|---|
| Fixed rule | Preset sequence, once per window | Fixed plan including the blocked look-ahead control |
| One-shot | All proposals in one response | Training EDA and baseline |
| Sequential without feedback | One per step | Prior proposal IDs and parameters |
| Adaptive | One per step | Same proposals plus inner scores, decisions, canary outcomes and reflections |

Each of three non-overlapping half-year outer windows follows a 12-month inner
search. Only bars through the inner cutoff reach the search. All choices for a
window are locked before outer scoring. The two repeats use seeds 17 and 18.
The primary contrast is adaptive minus sequential without feedback in outer net
Sharpe. Only completed pairs with equal call counts enter the contrast. Average
the paired differences within each window first, then weight windows equally.
A false promotion is a final inner winner that fails the same gate against the
outer baseline. The denominator counts final promotions with an outer score.
A failed run contributes its recorded costs and has no outer score.

Each run has eight experiment slots including the baseline, nine planner calls
at most, up to two schema repairs per request, 2,048 output tokens per call and
a 24,000 total-token budget. Rejected responses consume budget. The HTTP adapter
limits output to the remaining allowance and checks total usage when each
response arrives. A response crossing the limit is charged in full and discarded.
Missing usage stops that arm with `usage_complete=false`. The offline fixture
uses identical proposal sequences for both sequential arms and simulated usage.
Its zero feedback difference checks isolation and accounting.

Use `--protocol FILE` to change the schedule, and `--rounds` or `--budget` for
explicit overrides. The effective protocol hash covers those settings, model,
data, evaluation inputs and fixed plan. Pass it back via `--expect-protocol-sha256`
to reject drift before search. A partial run saves its evidence and exits 1.
Invalid configuration exits 2. Development windows are retrospective.

## Installation & layered dependencies

Core governance, NumPy models (`factorization_machine`, `neural_fm`), and the Control
Tower Workbench require only `numpy` (see `pyproject.toml` and `requirements.txt`):

```bash
pip install -e .                  # lightweight core (numpy only)
pip install -e ".[ml]"            # optional LightGBM + PyTorch DeepFM plugins
pip install -e ".[cloud]"         # optional boto3 for S3ArtifactStore
pip install -e ".[dev]"           # pytest + ruff
```

## Technology

- Python and NumPy for sparse Adam FM, Neural FM, same-user BPR / Listwise InfoNCE,
  cosine LR decay, and strictly causal rolling date-window features;
- Optional zero-overhead ML plugins (`lightgbm_ranker`, `torch_deepfm`) via `src/models/plugins.py`;
- Pluggable multi-agent backends (`codex`, `claude`, `gemini`, `http_api`) with per-role
  routing (`--role-backends A=claude,B=codex,E=gemini`);
- Pluggable SHA-256 verified `ArtifactStore` (`file://`, `s3://`, `gh-release://`) wired
  into `--action handoff --artifact-store-uri ...` and `--action artifact-pull`;
- Declarative `governance/task_contract.json` & `TaskAdapter` registry for non-KuaiRand reuse;
- Local stdlib Interactive Control Tower Workbench (`tools/control_tower.py --serve`) with
  origin/body-size hardening, live readiness checks, and offline HTML export;
- GitHub Branch Protection + 4 required GitHub Actions checks (`verify-protected-files`,
  `tests`, `prediction-contract`, `contracts`).

## Repository map

```text
configs/          candidate and approved experiment configurations
contracts/        schemas and evidence templates
coordination/     current state, history, decisions, and role handoffs
docs/             architecture, demo, automation, and evaluation guides
experiments/      approved single-variable experiment specifications
governance/       policy, protected-file pins, and manual interventions
scripts/          repository, protected-file, and prediction checks
src/              model and training implementation
starter/          protected canonical task kit
tests/            contract, runner, security, and orchestration tests
tools/            safe runner, evaluator gate, audits, and cycle coordinator
```

## Reproducibility and audit trail

Every formal result binds the experiment specification, exact config, seed, data
hash, clean producing commit, protected evaluator hash, and immutable artifact
hashes. A and E decide from validation evidence only. Decisions are appended to
`coordination/experiment_history.jsonl`; the current champion remains in
`configs/approved/`. GitHub PRs expose each handoff, and CI rechecks repository
contracts on every proposed integration.

## Current limitations

- Continuous orchestration is bounded and state-driven. It stops for unresolved
  role/PR/CI failures, authorization changes, and policy limits, then resumes only after
  the external condition is resolved.
- Automatic public-valid is limited to experiments and budgets that A explicitly
  records in a bounded campaign authorization; one-step execution still requires the
  operator flag.
- Cross-host artifact sync (`s3://` or `gh-release://`) requires operator credentials
  (`boto3`/`aws` CLI or `gh` CLI); same-host `file://` stores work out of the box.
- Hidden-test submission/upload is intentionally outside the agent cycle (`test_access=false`).
- Real KuaiRand-Pure CSVs in `data/` are required for formal `exp_003+` reproduction,
  though not for synthetic multi-seed sandbox or Control Tower demos.

## Roadmap

1. Execute real-data multi-seed `exp_003` (`same_user_infonce` under `config_only` fast-track)
   via `python3 tools/run_experiment.py --experiment-spec experiments/exp_003.json --config configs/candidates/infonce_fm.json --data-dir data --output-dir artifacts/exp_003 --seeds 0,1,2 --mode valid-only`.
2. Benchmark `neural_fm`, `lightgbm_ranker`, `torch_deepfm`, and causal rolling features
   on real KuaiRand validation data.
3. Connect the existing label-free final-submission freeze to organizer upload after
   explicit human final approval.
4. Add additional domain `TaskAdapter` implementations alongside `TabularBinaryAUCAdapter`.

## Why it matters

BOB-Agent treats scientific restraint as a feature. It demonstrates that an agentic
system can learn from both success and failure, preserve the best known result, and
leave enough evidence for another person to reproduce or reject every decision. The
same pattern applies to ranking, ads, search, and other iterative ML systems where
speed matters but leakage and silent regressions are costly.

## More documentation

- [Architecture and trust boundaries](docs/ARCHITECTURE.md)
- [Three-minute demo](docs/DEMO.md)
- [Agent-cycle automation](docs/AGENT_CYCLE_AUTOMATION.md)
- [Evaluation contract](docs/EVALUATION_CONTRACT.md)
- [Submission checklist](docs/SUBMISSION_CHECKLIST.md)
- [Devpost draft](docs/DEVPOST_DRAFT.md)

Released under the [MIT License](LICENSE). Repository publication was completed under
explicit repository-owner authorization. Video upload and Devpost submission remain
human-controlled release actions; see the submission checklist before the final submission.
