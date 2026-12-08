# BOB-Agent

**A safety-gated five-agent platform for reproducible recommender-system experiments.**

BOB-Agent turns a recommendation experiment into a reviewable workflow: propose one
hypothesis, implement it within a role boundary, run a bounded synthetic check,
train on public validation data only after an explicit gate, evaluate independently,
accept or reject the result, and retain the best verified champion.

The project addresses a practical failure mode in recommender-system research:
iterations are slow, experimental roles blur together, leakage is easy, and a
regressing model can look attractive when provenance is incomplete. BOB-Agent makes
the hypothesis, code, configuration, data boundary, commit, hashes, evaluation, and
decision part of one auditable trail.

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

- **Automated Look-Ahead Bias Canary (`src/quant/canary.py`)**: perturbs all future OHLCV
  bars after probe timestamps and fails closed (`REJECT_LOOKAHEAD`) if any historical
  factor/signal changes;
- **Strict T+1 Execution & Cost Accounting (`src/quant/evaluator.py`)**: 3-fold Walk-Forward
  out-of-sample evaluation with 10 bps one-way transaction costs, turnover limits, max
  drawdown guardrails, and locked holdout (`test_access=false`);
- **Zero-Intervention Autonomous Campaign (`tools/quant_research_loop.py`)**: reproduces a
  real 7-iteration campaign on 25 public US ETFs (`2018–2024`, holdout `2024-07..2025-12`
  locked), improving OOS Net Sharpe from `-2.095` (`mom_20d` baseline) to `+0.133`
  (`walk_forward_ridge_multifactor`, `ΔSharpe=+2.228`), cutting Max Drawdown from `19.24%`
  to `5.64%` and daily turnover from `38.1%` to `6.5%`, while automatically catching and
  blocking a leaky control (`qexp_003`).

```bash
# 1. Fetch 25 public US multi-asset ETF daily OHLCV CSVs into gitignored data/quant/
python3 tools/quant_fetch_data.py --output-dir data/quant

# 2. Run the 0-intervention Walk-Forward + Canary research loop (or --synthetic offline)
python3 tools/quant_research_loop.py --data-dir data/quant

# 3. Inspect both KuaiRand RecSys and BOB-Quant equity curves in Control Tower
python3 tools/control_tower.py --serve --port 8765
```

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
