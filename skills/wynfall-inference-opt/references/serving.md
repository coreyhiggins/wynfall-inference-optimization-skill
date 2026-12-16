# Serving: SLO, goodput, capacity and cost

A hill-climb optimises a metric. A serving decision needs a target. Get the
target in writing before tuning, or you will make p99 worse to improve a median
nobody is measuring.

## Define the metrics precisely

| Metric | Definition | Watch out |
|---|---|---|
| **TTFT** | request sent to first token, reasoning included unless the tool says otherwise | includes queue time |
| **TTFO** | request sent to first output token, reasoning excluded where supported | do not mix with TTFT in one comparison |
| **TPOT** | mean time per output token after the first | state whether TTFT is included in ITL |
| **ITL** | inter-token latency distribution | p99 spikes during prefill of another request |
| **Interactivity** | tokens/s/user at a stated latency percentile | meaningless without throughput per GPU alongside it |
| **End-to-end latency** | request sent to last token | what the user actually feels |
| **Throughput** | output tokens per second across all streams | wall clock, not summed per-stream rates |
| **Goodput** | requests per second that met the SLO | the only throughput number that matters for a service |
| **Queue time** | time waiting for a scheduler slot | should be a small fraction of TTFT |
| **Cost per 1M tokens** | GPU cost divided by tokens produced | state whether input, output or blended |

Goodput is the headline. A config that produces 30% more tokens but misses the
latency SLO on 20% of requests is a regression. Always state the SLO pair that
defines goodput, for example TTFT and ITL bounds. A bare goodput number without
its pair is not comparable.

## Two phases, two bottlenecks

Prefill and decode are different workloads sharing one scheduler:

- **Prefill** processes the prompt, is usually compute-bound, and benefits from
  large chunks, prefix reuse and fast attention kernels.
- **Decode** emits one token at a time, is usually memory-bandwidth-bound, and
  benefits from fewer bytes per token, graphs and accepted speculation.

Tune and report them separately. A configuration that maximises prefill can
stall decode for every other user; a configuration that maximises decode can
leave TTFT poor. Chunk size, admission policy and KV capacity are the coupling
points.

## SLO design

Pick numbers that come from the product, not from the benchmark:

- Interactive chat: TTFT p95 under 1 s, TPOT p95 under 50 ms.
- Coding agent: TTFT p95 under 2 s for a 30-50K prompt, tool call under 5 s.
- RAG answer: TTFT p95 under 3 s for 32K of context, TPOT p95 under 80 ms.
- Batch: no latency SLO, optimise tokens per dollar and completion time.

Then measure the goodput curve: request rate on the x-axis, goodput and latency
on the y-axis. The knee is your capacity. Publish the knee, not a single point.
Report throughput per GPU and interactivity together; either number alone lets
a system look good by starving the other.

## Closed loop versus open loop

- **Closed loop** (a fixed number of workers) measures what a fixed concurrency
  achieves. Useful for comparing configs, misleading for capacity.
- **Open loop** (a fixed request rate with Poisson arrivals) measures what the
  service does under a real load. Use it before quoting a capacity number.

`bench.py` supports both: `--concurrency N` for closed, `--request-rate R
--duration S` for open.

## Little's law, and why it is not enough

    concurrency = request_rate x average_latency

Use it to sanity check a load test. If you are sending 8 requests/s at 2 s
latency, about 16 requests are in flight; a server with `max_num_seqs=8` is
queueing, not serving. Little's law does not tell you the latency at that rate:
you need the curve.

## Capacity planning

1. Measure single-stream decode and prefill on the target hardware.
2. Compute KV bytes per token (`ceilings.md`) and the pool under the memory cap.
3. Compute the maximum concurrent full-length streams.
4. Run a soak at that concurrency with full-length requests. Reduce until all
   requests succeed and memory stays under 90% of the cap.
5. Run an open-loop sweep at 25%, 50%, 75%, 100% and 125% of the estimated
   capacity. Record goodput, TTFT p95, TPOT p95 and queue time.
6. State capacity as "N requests/s at SLO X on this hardware and this prompt
   mix". Prompt mix matters: a long-prompt traffic profile has a different knee.

Add 20-30% headroom for bursts and for the fact that production prompts are more
variable than a benchmark panel.

## Cost per million tokens

    cost_per_1M_output_tokens = gpu_hourly_cost x 1e6 / (output_tokens_per_second x 3600 x utilisation)

Include everything that runs: replicas, idle capacity for burst, and the
prefill/decode split if disaggregated. A GPU busy 30% of the day costs roughly
three times per token at the same hardware and tuning. Report cost from measured
throughput and measured duty cycle, not from a price sheet.

    energy_per_1K_tokens_joules = average_watts x seconds_to_produce_1000_tokens

Energy is worth reporting on laptops, mini PCs and anything thermally limited,
because the steady-state number is often 20-30% below the burst number.

Example: a $0.50/h GPU producing 50 tok/s single-stream costs $2.78 per million
output tokens. The same card at 200 tok/s aggregate with 4 users costs $0.69.
Utilisation, not the headline tok/s, sets the unit cost.

## Workload shapes and what to tune

### Interactive chat

- Latency dominated. Optimise TTFT then TPOT at the p95.
- Keep batches small enough that queueing stays low.
- Speculation helps when acceptance is high; it hurts TPOT if the draft is
  expensive.
- Prefill chunking should be large enough to clear prompts fast, small enough
  not to stall other streams.

### Coding agent

- Long system prompt, repeated tools, many turns. Prefix cache hit rate is the
  biggest lever, then prefill.
- Lay the prompt out for reuse: stable system material first, documents next,
  the changing question last. A timestamp or request id at the top destroys the
  cache for every turn.
- Keep the rendered prefix byte-identical between turns, including tool
  definitions and dates. A timestamp in the system prompt destroys the cache.
- Session affinity or KV-aware routing keeps a session on the replica that has
  its prefix cached. A single-replica benchmark overstates this win.
- Tool-call latency includes the tool; separate model time from tool time in the
  report.

### RAG and long documents

- Prefill at 32-128K dominates. Use chunked prefill and an attention kernel that
  is good at long context.
- Budget KV before accepting the context SLA. Cache size grows linearly with
  sequence length and concurrency, and can dwarf the weights.
- KV capacity limits concurrency. Quantised KV helps only if attention
  throughput does not fall.
- Retrieval quality is part of the gate: a faster server that loses the needle is
  not faster.

### Batch and offline

- Throughput per dollar only. Large batches, no latency SLO, no speculation
  unless it raises aggregate throughput.
- Sort by length or use a length-aware scheduler if the engine supports it, to
  reduce padding and tail effects.
- Check completion time as well as tokens/s: a job that finishes in 3 hours
  beats one that would finish in 4 even at lower peak throughput.

### Many concurrent users

- KV capacity and scheduling. Measure preemption and queue time.
- Goodput under SLO is the metric. Optimise the knee, not the peak.
- Consider KV-aware routing or prefix-aware load balancing across replicas.

### Structured output

- Grammar-constrained decoding adds per-token overhead. Use the engine's fast
  path (xgrammar, outlines, llguidance) and measure tokens to a valid object,
  not just tokens/s.
- A slightly slower server with a higher valid-output rate is faster end to end.

### Multimodal

- The vision encoder and image resize can dominate TTFT. Cap the longest edge.
- Measure image pre-processing separately from prefill.
- A large image can crash a vision encoder; cap and validate.

## Load-test design

- Fixed prompt panel, seeded, so runs are comparable. Use the real input and
  output length distribution; short synthetic prompts say nothing about a
  long-context workload.
- Warm-up requests before the clock starts. Discard cold requests caused by
  lazy kernel selection, JIT and cold caches; report cold start separately.
- At least 3 repetitions per point for an open-loop sweep.
- Sweep concurrency. The curve shape is the result; one point is nearly
  meaningless.
- Report p50, p95, p99 and the maximum. A mean hides the tail that users feel
  and overstates the typical case on a right-skewed distribution.
- Record the client's CPU and connection reuse. A single Python thread with a new
  connection per request is a common false ceiling.
- Keep on-GPU inference time and end-to-end latency separate. Excellent kernel
  time with poor end-to-end latency means network, queueing, routing or client
  work is the problem.
- Prefer an existing harness such as GuideLLM, AIPerf, GenAI-Perf or the
  engine-native bench over a hand-written client. Concurrency and percentile
  accounting are easy to get subtly wrong.
- Use the engine's native bench as a second opinion. If the two disagree by more
  than 20%, suspect the client.

## Queue depth and bounded admission

Alert on queue depth before latency moves. Instrument queue depth, batch size,
cache hit rate, TTFT, inter-token latency, end-to-end latency, GPU utilisation,
cost per token and output quality together.

Bound the queue and shed deliberately. No queue turns a spike into dropped
connections; an unbounded queue turns it into latency nobody can see until it is
too late. A fast, honest rejection beats a request that hangs and then fails.

## Deployment checks after a tuning change

1. Server healthy, model listed, version recorded.
2. One real request from the application path, not only curl.
3. Prefix cache hit rate above zero for repeated prefixes, measured from
   counters over the deployment window.
4. KV usage below 90% at expected concurrency.
5. No preemption or request failures in the log over a 10-minute soak.
6. Latency and goodput match the benchmark within 10%.
7. Queue depth, batch size and cache hit rate are instrumented.
8. Cold-start stages are understood: procurement, image pull, weight load and
   engine startup. Persist caches and artifacts where they help.
9. Rollback command written down and tested.
