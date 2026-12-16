# Find a serving limit under latency constraints

Use this when deciding how much traffic to admit or when to add a replica.
For fixed user counts, measure closed-loop concurrency too. A closed-loop
client slows down when the server does, which can hide a growing queue.

## Freeze the traffic contract

1. Pick a model ID, endpoint, engine build, host allocation and one unchanged
   config. Put a sanitized prompt panel in `prompts_file` beside that config.
   Keep the token length distribution, template and sampling fixed. Set the
   `slo` object in [the example](../examples/config-existing-server.json).
   Use `expect_stop: true` when truncation is a failure. Record a new label
   and separate ledger for each configuration or workload change.
2. Choose a low rate, the planned peak and a higher rate within the approved
   budget. Abort on memory pressure, errors or impact to other users. Use a
   dedicated test endpoint. Each invocation runs the configured baseline
   phases before open-loop traffic. Include those in time and cost estimates.
3. Use different integer arrival seeds for repeats. Replay the same seed set
   at every rate and on both sides of an engine comparison. Keep the config
   seed constant. Rotate rate order between repeats to detect thermal drift.
   Size each window for substantially more than 100 requests at the lowest
   rate. Extend the window and repeat before trusting p99.

From a fresh experiment directory, set `S` to the absolute skill scripts path.
This Bash example schedules nine 120-second load windows plus warmup, baseline
and drain. Inspect exit 2 and the ledger after each miss. Continue past a clean
`SLO_MISS` only if the next run is safe. Stop on other failures.

```bash
S=/absolute/path/to/wynfall-inference-opt/scripts
for pair in "11 2" "11 4" "11 8" "22 4" "22 8" "22 2" "33 8" "33 2" "33 4"; do
  read -r seed rate <<< "$pair"
  python3 "$S/bench.py" run base.json --label sweep --arrival-seed "$seed" \
    --request-rate "$rate" --duration 120 || break
done
python3 "$S/capacity.py" --ledger ledger.jsonl --label sweep --rates 2,4,8
```

The loop pauses on any failed run. Complete the remaining safe pairs manually
or start a new sweep at lower rates. Do not delete bad runs. The analyzer is
offline and requires all planned points. It checks fingerprints of the config
contents and the request profile. A ledger predating those fields or arrival
seeds needs fresh runs. To compare two candidates with `compare.py`, use separate labels
per rate and at least six runs per label with matching schedules.

## Visible output and pauses

For streaming chat, set the limits your users care about. This example adds
two optional constraints to the default first-token and average decode checks.

```json
{
  "slo": {
    "ttft_ms": 1000,
    "tpot_ms": 50,
    "ttfo_ms": 1500,
    "max_gap_ms": 250
  }
}
```

`ttfo_ms` starts at scheduled arrival and ends at the first nonempty content
chunk. A reasoning-only chunk can satisfy TTFT before any answer appears.
`max_gap_ms` limits the longest interval between consecutive nonempty content
chunks in one response. A stream with fewer than two such chunks has no
measurable gap. If this limit is enabled, missing samples invalidate the run.
For very short or buffered responses omit the gap limit and report coverage.

The benchmark records the p50, p95 and p99 across requests for both metrics
and their sample counts. The capacity analyzer enforces the selected tail and
joint success rate for all configured limits. A chunk may carry several tokens.
Proxy buffering, network delay and client load can all change these numbers.
Use server-side iteration timings before attributing a pause to the GPU.

## Read the result

- **bracketed** means every repeat through the reported rate passed and at
  least one higher rate missed. If 2 and 4 pass and 8 misses, test 6 next.
  The supported observation is 4 offered requests/s. Interpolation is untested.
- **lower_bound** means all tested points passed. Extend only within budget.
- **below_range** means even the lowest point missed. Reduce load and inspect
  prefill time, KV pressure and scheduling before buying additional hardware.
- **inconclusive** includes client saturation, missing rates, repeated or
  mismatched seeds, too few arrivals and a pass above a miss. Fix the cause
  and repeat. No rate is recommended. Invalid inputs, inconclusive sweeps and
  below-range results exit 2.

Each point shows the realized arrival range, median successful requests per
second **including drain**, worst per-run tail latencies, client delay and
drain. A request must meet both TTFT and TPOT limits and pass the benchmark's
output checks. TTFT includes local scheduling delay and can include a reasoning
token. Use the visible response and a task evaluator for user-facing quality.
TPOT averages decode time over the remaining tokens in a request. It cannot
detect every inter-token stall. Tail percentiles are per run, never pooled.

Defaults are screening choices. Declare any changes before the run.

| Setting | Default | What it guards |
|---|---|---|
| `--min-runs` | 3 | Distinct arrival schedules per rate |
| `--min-requests` | 100 | Minimum number observed in **each** run |
| `--tail` | 95 | Check p95 or p99 TTFT and TPOT against the configured limits |
| `--min-success` | 0.95 | Joint success using counts before rounding. Can tighten the benchmark floor. |
| `--max-delay-ms` | 25 | Reject high client scheduling delay at p95 |
| `--rate-tolerance` | 0.20 | Reject realized arrival rates too far from the requested rate |
| `--max-drain` | 0.10 | Flag elapsed time beyond the arrival window as a fraction of the window |

Use a longer soak, a held-out panel and a burst test before setting admission.
Check queue depth over time, retries, cache eviction, error rate, memory margin
and cost per successful task. This sweep cannot detect a backend silently
changing behind a stable URL. Pin the deployment and record its identity.
Poisson requests do not reproduce a tool-using session. For dependent turns,
cache pressure or high enough rates to saturate the client, cross-check with
[AIPerf session pacing and trace replay](https://github.com/ai-dynamo/aiperf/releases/tag/v0.15.0)
or a production-shaped trace. Match the actual arrival schedule and metric
definitions when comparing with [vLLM bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/).
