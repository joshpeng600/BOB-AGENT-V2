# Reproducing the development study and review pilot

For GitHub checkouts, use the [source revision map](../docs/SOURCE_REVISIONS.md) to locate each original run by its Git tree.

## Time two evidence reviews

Run from the repository root. The server prints a loopback URL and waits for the reviewer to start.

```sh
python3 tools/review_pilot.py --participant P01 --owner --port 58015
```

Use a fresh participant code such as P02 without the owner flag for an independent reviewer. Use one person per server and keep it running until both answers are submitted. Leave out the port to allocate a free one. Open only one tab. The server keeps incomplete sessions in memory. Reloading leaves the clock running and clears unsent form fields. Restarting the server loses incomplete sessions.

Each person uses the original documents first and the Control Tower view second. Odd IDs start with exp_001 and even IDs start with exp_002. Each reviewer sees both cases once. The clock includes reading and entering the answer. Breaks between tasks are excluded. The two cases must each have the correct variable, decision, two threshold outcomes, signed primary difference within 0.0000005 and independent evaluation SHA prefix of at least seven characters. The participant sees the key only after the second submission.

```sh
python3 tools/review_pilot.py --summary
```

Completed records are published once under `artifacts/review_pilot/Pnn.json`. Reusing a completed ID displays its results. Keep answers private. Report owner and other reviewers separately. The five-minute count requires two fully correct tasks with combined elapsed time at most 300 seconds. The summary also reports help requests, errors and median time among correct tasks per interface. Missing times stay null. The second interface may benefit from practice. A self-trial by someone familiar with the project cannot establish a usability gain.

## Reproduce the frozen comparison

The study uses the [v2 schedule](../configs/benchmarks/agent_value_v2.json) with 25 local ETFs through June 2024, seeds 17 and 18, and a stateless local model. The original benchmark code came from the clean commit `e6e4523252a2630da16da0dc51cd3116f0e4ec4c`. For an exact code snapshot, run the benchmark command from a clean checkout of that revision and supply absolute data and output directories. Use the current checkout for the local inference adapter and table exporter.

The optional Apple Silicon environment used Python 3.13, mlx-lm 0.32.2, mlx 0.32.5 and transformers 5.27.1. Place the nine model files pinned in [quant_local_inference.py](quant_local_inference.py) in a dedicated directory outside Git. The adapter checks their SHA-256 values before loading. It binds only to loopback. It resets the seed for each request and logs counts, elapsed seconds and request/response digests. The numerical output may vary with the runtime and hardware.

In a separate terminal, set `MODEL_DIR` to that directory. Start with a fresh log for each invocation of the benchmark and use the URL on its Ready line.

```sh
mkdir -p artifacts
python3 tools/quant_local_inference.py --model-dir "$MODEL_DIR" --port 58457 > artifacts/local-inference.log
```

Set `DATA_DIR` to the local development panel and `OUTPUT_DIR` to the desired artifacts/agent_value directory. Use a shell with no API credentials configured.

```sh
export BOB_AGENT_API_BASE_URL=http://127.0.0.1:58457/v1
export BOB_AGENT_API_MODEL='mlx-community/Qwen2.5-3B-Instruct-4bit@4f83f8f146fdf28b512a06562b671d7af4fab457'
OMP_NUM_THREADS=1 python3 tools/agent_value_benchmark.py \
  --data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR" \
  --expect-protocol-sha256 1cdf4f397ea26e1d4d2d8c38b76ab0ede268b52efac5878c7f43c9a9d0a50d2e
```

A protocol mismatch stops the run before search. A partial comparison exits 1 and still saves all arms. Retain failed attempts. Set `RUN` to the directory printed by the benchmark, then return to the current checkout.

```sh
python3 tools/feedback_tables.py "$RUN/report.json" --inference-log artifacts/local-inference.log
python3 tools/control_tower.py --export artifacts/experiment-review.html
```

* **paired_windows.csv** preserves every scheduled pair and exclusions. Compute adaptive minus sequential without feedback only when both searches complete with equal actual call counts. Average those deltas per window, then average available windows equally. An empty set has no estimate. Repeating seeds does not add market windows.
* **arm_costs.csv** counts the fixed search once per window. All attempts, including rejected proposals, count toward costs. Tokens per completion divide the full cost by completed runs if usage is known and there is a completion. Arm times exclude shared setup and shared baseline work.
* **inference_receipts.csv** reconciles the separate log against the ordered planner attempts by count, seed and usage. Raw prompt and response bodies are not retained. The receipt hashes allow comparison across runs, but the planner does not independently store the request bytes.

Keep all benchmark files and participant records in ignored artifact directories. The Control Tower reads the latest local study. Its offline HTML must be re-exported to include new results.

## Compare structured proposals with the original run

Use the same model files and runtime described above. To reproduce the first structured development run, use the benchmark and local transport from clean commit `fd1176f08ea12d143f53bec36ea81f5088b7a986`. Run the server with a fresh log. Keep the original report and log separate. From the same model and data environment, run

```sh
OMP_NUM_THREADS=1 python3 tools/agent_value_benchmark.py --structured \
  --data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR" \
  --expect-protocol-sha256 40c9ea55139be8e992dff2bee3d649cb3c35afe9935bbcb070f3fc5085dda0d3
```

The optional `--structured` switch selects `quant-json-v1`. The current local MLX adapter enforces the grammar during decoding. Other HTTP servers must implement the same extension and acknowledge it. A missing acknowledgement consumes the recorded response budget and cannot yield a valid proposal. The default command keeps the original planner for reproducibility. Mock responses exercise the validator and accounting only.

The decoder enforces field types, factor membership, list length, numeric ranges and nonempty descriptions. It names each proposal by its position, limits each text field to 21 tokens, blend weights and ridge penalties to six decimal places, and turnover buffers to four. Each batch is generated from a single prompt with no intermediate scores. The two sequential arms use the same exclusions, each derived only from that arm's prior strategies including the baseline. Only the adaptive prompt includes later decisions and scores.

Positive rescalings of blend weights and permutations of ridge columns are treated as duplicates. The mask excludes used EMA spans at the last parameter choice when all other parameters match. The model selects among remaining continuations. No strategy is substituted after sampling. Each proposal still passes independent JSON, bounds, causal-factor and uniqueness checks before scoring. Changing only EMA can produce a distinct specification, so unique specifications alone do not establish diverse signals.

With the current checkout, set `BEFORE` and `AFTER` to the two run directories and `LOG` to the new transport log. Generate the paired table, costs, receipts and a comparison in the new directory.

```sh
python3 tools/feedback_tables.py "$AFTER/report.json" --inference-log "$LOG" \
  --compare-with "$BEFORE/report.json"
```

`before_after.csv` compares all windows and each window separately. Only the proposal format may change in the effective protocol. Both runs must agree on fixed control status, strategy and outer metrics. Changes are computed as after minus before. Undefined estimates remain blank. Sequential tokens per matched pair include failed attempts in both sequential arms, divided by completed equal-call pairs. Compare feedback effects only when both studies identify them on comparable windows.

## Family coverage and three conditional ablations

Use commit `9e933693de194be3744ffb7356ffa9bc307470a1` for the benchmark and the local server. Use the model, runtime and data settings above and start a fresh inference log. Keep the previous structured study as the reference. Set `BEFORE` and `AFTER` to the two run directories. The analysis script runs in the current checkout.

```sh
OMP_NUM_THREADS=1 python3 tools/agent_value_benchmark.py --diverse-study \
  --data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR" \
  --expect-protocol-sha256 e125fbe64bfc6831fa51ee71aea065a37ec3e1a2095f404b1a0f4637971d9101
python3 tools/coverage_analysis.py "$AFTER/report.json" \
  --previous "$BEFORE/report.json" --inference-log "$LOG" --data-dir "$DATA_DIR"
```

The original four arms remain the primary study. The coverage design adds two controls per window and seed. Every search in a window is locked before the first outer score. All model arms cover single factors, blends and walk-forward ridge twice in that order, followed by one free choice. A pilot on synthetic records established the common JSON examples before the protocol was frozen.

| Contrast | Disabled mechanism | What stays fixed |
|---|---|---|
| Full adaptive minus without_structure | Constrained decoding | Same prompt, strict parsing, factor-set validation, feedback and retry limits |
| Full adaptive minus without_dedup | Prompt exclusions, generation mask for repeats and factor-set rejection | Family order, JSON grammar, safety checks and feedback |
| Full adaptive minus llm_no_feedback | Access to later inner outcomes, the next measurable objective and its action constraint | Baseline, past proposals, family schedule, constrained decoding and deduplication |

Identity for this design is the strategy kind and unordered set of active factors. Duplicate slots in the disabled control consume budget. The schedule encourages breadth. It does not prove that trading signals are uncorrelated. For each adaptive proposal after the first, use only the preceding scored inner result to assign a target. If the prior result is missing, no target is assigned. Keep the complete preceding proposal history for the exclusions. No later outcome enters the no-feedback prompt.

1. For a turnover failure with room to increase smoothing, raise the minimum EMA span. For a drawdown failure, require inverse volatility weighting.
2. For a rank IC failure or another rejection, rotate factors. Enumerate unused sets within each allowed family and require the smallest feasible number of shared factors. The free slot retains all three families. Turning off deduplication removes the exclusions before this calculation.
3. After an inner promotion, transfer at least one factor if feasible. Record the actual overlap even if no factor could be transferred.

The decoder masks choices with no feasible continuation. A separate validator enforces the objective in both decoding arms. The trace measures action compliance and the next change in the targeted inner metric separately. Compliance is enforced by design and cannot demonstrate that the model learned. The feedback contrast measures the complete feedback policy, including the action constraints.

The advisory pilot used benchmark and server commit `b67e540cbe52d7ea008a3acc68489a7c7af78c42`, protocol `c9c196b645f2454c6e53ca1912ff889d2d6d228f2df52cf742a401f73c9b5770`, and analysis commit `4d6c6a8fbd3ad8249f8f98ac8a0f6b1f6ad1be57`. Some proposed rotations required impossible disjoint factor sets. Keep those outputs separate. Use the pilot analysis revision for that schema. The current analyzer rejects a different search design.

The primary contrast for each mechanism is full minus disabled outer net Sharpe on same-seed, same-window completed searches with equal actual calls. Average within each window, then across available windows equally. No eligible pair leaves the effect undefined. Count rejected calls, retries, costs and completions on all scheduled runs. These are conditional leave-one-out contrasts. The study cannot separate all interactions. Never sum three contrasts as independent returns.

- `ablation_pairs.csv` and `ablation_summary.csv` retain exclusions, per-window estimates, overall effects and full costs. The full adaptive arm is reused by all three contrasts.
- `week_comparison.csv` and `search_diagnostics.csv` show the four-arm comparison and run-level diagnostics. New factor sets exclude the baseline and count each kind and active factor set once per run. Completed-search means use the available observations. With `--data-dir`, raw signals are rebuilt using each inner fold's fit cutoff. Compute absolute cross-sectional Pearson correlations on dates with at least three finite observations and nonconstant signals. Average by date, then across proposal pairs and runs. This statistic excludes the baseline and blocked proposals.
- `feedback_trace.csv` contains the measurable targets and hypotheses. `results.csv` and `inference_receipts.csv` include the extra controls. `arm_costs.csv`, `paired_windows.csv` and Control Tower cover only the primary four arms. Total run time includes both extra controls. A partial ablation returns exit code 1 even when all four primary arms complete.
