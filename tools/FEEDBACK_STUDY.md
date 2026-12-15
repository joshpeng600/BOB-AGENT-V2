# Reproducing the development study and review pilot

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
