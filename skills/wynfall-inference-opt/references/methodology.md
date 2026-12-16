# Measurement methodology

Most "wins" and "regressions" in inference tuning are measurement errors. Each
item below has changed a conclusion in practice.

## Counting

- **Count tokens with the tokenizer or the server's usage stats, never streamed
  chunks.** With speculative decoding an engine emits several tokens per SSE
  chunk; counting chunks under-reported MTP decode.
  - OpenAI-compatible: `"stream_options": {"include_usage": true}`.
  - vLLM: `--enable-force-include-usage` or `continuous_usage_stats`.
  - Re-tokenise the output if the server gives no usage block.
- **Size prompts with the real tokenizer.** Synthetic filler does not tokenize the
  way prose does. A "32K" document built from repeated words can be anywhere from
  half to double its nominal length, so report the server's `prompt_tokens` and
  never the length you intended.
- **Build prompts before the clock starts**, and make them unique per run with a
  random prefix unless you are deliberately measuring a cache hit.
- **Decode tok/s** = completion tokens after the first / time since the first.
- **Prefill tok/s** = prompt tokens / TTFT on a cold, unique prompt. Report cold
  and warm separately; a cache hit is not prefill.
- **Concurrent throughput** = total completion tokens / wall clock from first
  start to last finish. Summed per-stream rates overstate it when streams do not
  overlap. Confirm the server really ran N at once (`num_requests_running`,
  state slots).
- **Goodput** = requests that met the SLO / total time. A request that completes
  late counts as zero, not as throughput.

## Prompts and caching

- Fix the prompt panel, seed it, and keep it across runs. Prompt content changes
  speculative acceptance: random prompts moved acceptance from 2.4 to 3.7 and
  turned c1 comparisons into noise.
- Chat template rendering is part of the prompt. A timestamp, a request id or a
  reordered tool list changes the prefix and destroys the cache.
- A shared engine keeps its prefix cache between runs. Either reset the cache or
  accept that the second run is warm. State which.
- Tokenizer version matters. A tokenizer update changes prompt length and
  therefore every per-token number.

## Noise

Expect +/-5-10% run to run. Sources: thermals and clocks; power source (a laptop
on battery or a balanced profile runs slower); background CPU load (a busy host
costs decode on laptops, badly); prompt content; other tenants on the GPU;
container CPU quota; page cache state.

- Take at least 6 decode samples and use the median.
- Interleave: control, candidate, control. Compare a candidate only with its
  neighbours. The same config can drift by more than the effect you are measuring
  over an hour, so a candidate compared with a control from an hour ago is void.
- **Bootstrap a confidence interval** for any comparison you intend to publish.
  `compare.py` does it. If the interval includes 1.0, the result is noise.
- Discard the first run after a cold boot or a JIT cache miss. First-boot numbers
  are routinely a fraction of steady state.
- Microbenchmarks need interleaved min-of-N timing; clock ramp-up made one kernel
  look 2.5x slower than it was.

## Engine metrics and scrapes

- Scrape `/metrics` at the start and end of each phase, and stamp the sample with
  the run name. A metric read 30 s before the end is not the peak.
- Speculative accept counters often update only when a request completes. A short
  window is a biased sample.
- `gpu_cache_usage_perc` near 1.0 means preemption is likely; the latency tail is
  the symptom, not the cause.
- Queue time is a separate metric from TTFT. If the engine exposes
  `num_requests_waiting`, record it.
- **State the latency convention.** TTFT can include reasoning tokens; some tools
  report TTFO without them. ITL may or may not include the first gap. Never mix
  conventions in one comparison.
- **Compute prefix hit rate from counters.** Logged percentages often cover a
  sliding window or the last N queries. Use hit and query counters over your run.

## Load generation

- Reuse connections and run the client on a different machine or a different
  NUMA node from the server. A single-threaded Python client becomes the ceiling
  around a few hundred tokens per second.
- Open loop (fixed rate, Poisson arrivals) for capacity. Closed loop (fixed
  workers) for config comparison.
- Warm up the server, then measure. Cold start is a separate number.
- Record client CPU during the run. If the client is at 100%, the number is the
  client's, not the server's.
- At high concurrency a single-process client becomes the bottleneck. Prefer a
  multiprocess or asynchronous load generator (for example GuideLLM or AIPerf)
  and keep the simple client for smoke checks.
- Never schedule open-loop load with coarse sleeps on Windows. Use a monotonic
  high-resolution clock and a proper arrival process; timer granularity can
  silently change the offered rate.

## Speculative decoding

- Judge per-step time (ms per verify step) and accepted length separately:
  tok/s = accepted length / step time.
- Higher acceptance can be slower when the draft costs more. A longer, more
  accurate draft that adds verify and draft-forward time can lose end to end
  while winning on acceptance alone.
- Acceptance depends on content, temperature and thinking mode. Report all three
  with the number.
- **Accepted length is not acceptance rate.** Accepted length is tokens emitted
  per verify step; acceptance rate is accepted drafts divided by proposed drafts.
  Some engine counters include the prefill output token. Name the metric you used.
- **Measure speculation at serving concurrency.** A method that wins at c1 can
  lose at c32 or c128 once draft and verify cost is paid per stream.
- A greedy equivalence check can diverge because M=1 and M=k rows use different
  kernels. Compare logits at the divergence point before calling it a bug. A
  top-2 gap of 0.016 nats is numerics.

## Long context

- A fixed decode window can end inside a long prefill. Use a dedicated
  long-context run: a cold request, then a warm same-document request.
- Needles at 50%, 85% and 100% of the window, answered exactly, prove the whole
  context works. Speed alone does not.
- Check the server's real context limit. A silently truncated prompt looks fast
  and answers badly.

## Output sanity

Flag and investigate:

- looping output (repeated n-grams), empty content, repeated single tokens;
- `finish_reason` of `length` when you expected `stop`;
- refusals on benign prompts;
- failed requests, timeouts, retries;
- an idle GPU during a "fast" run;
- prefill inside the decode window;
- KV-bound admission (no new requests admitted during the run).

The fastest "result" in any session is usually degenerate output. Check the text
before the number.

## Memory

- On unified memory (Apple, Intel/AMD iGPU, GB10/Spark class), GPU allocations
  bypass cgroup accounting. A host-memory delta can under-report the real
  footprint by a factor of two or more.
- Sum driver residency (Linux DRM `drm-resident-*` in `/proc/<pid>/fdinfo`,
  deduplicated by `drm-client-id`) plus cgroup anonymous memory. On Windows, use
  the vendor tool (`nvidia-smi`, `xpu-smi`, `rocm-smi`) and process working set.
- Track the peak with a 1-5 s sampler and kill the run at the cap.
- Report whether the number includes the display, the desktop and other tenants.

## Profiling

- Profile with graphs off for a per-kernel breakdown, then remember that graphs
  change launch overhead. Time graph replay itself for the real step time.
- Profile prefill by stage (GEMM, attention, MoE, linear attention, norms and
  rotations) before picking the next lever.
- Debug builds that remove work (for example skipping dequantisation) change code
  generation, so they are not valid lower bounds.
- Read the ISA or assembly when a kernel is "at the limit". Register-region
  moves, spills and serialized tails hide there.
- A per-stage profile that sums to 60% of wall time means the missing 40% is
  launch overhead, scheduling or the sampler.

## Environment

- AC power, performance profile, no other GPU jobs, display idle. Record the
  profile name and restore it at the end.
- Containers: check CPU quota (`cpu.max`), shared memory size (`--shm-size`), and
  whether the GPU is passed through cleanly. A container with a 1-CPU quota makes
  a fast GPU look slow.
- Windows: WDDM adds latency, Defender scans can stall weight load, and
  `time.monotonic()` has historically had coarse resolution there. Use
  `time.perf_counter()` in anything you write, check
  `time.get_clock_info("monotonic").resolution` before trusting timings, and
  cross-check a client-side TTFT against server-reported timings. Prefer Linux
  for datacenter-class numbers, and say which OS produced the result.
- Remote: a proxy timeout (often 600 s) cuts long-context tests. Test against the
  engine directly. Retry on dropped connections, never on timeouts.

## Statistics that survive review

- Report the median, the number of samples and the spread (interquartile range or
  min-max). Not a single number.
- For engine comparisons, report median(B)/median(A) with a bootstrap 95%
  interval, on the same card, the same day, back to back.
- For a regression check, list every gated metric and its delta. A 3% regression
  in p99 is a real cost even when the median improves 10%.
- Correct for multiple comparisons when you try many variants: with 20 candidates
  and no correction, one will look significant by chance. Treat a single
  un-repeated win as a candidate, not a result.
