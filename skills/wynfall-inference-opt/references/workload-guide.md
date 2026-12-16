# Choose the experiment from the workload

Start with one failing objective. A user waiting for the first answer, a queue
that grows during a burst and a model that cannot keep four contexts resident
are three separate problems. Reproduce the symptom before tuning.

| Symptom | Record first | First controlled change | Reject when |
|---|---|---|---|
| Slow first visible answer | Client send, first reasoning token, first visible text, queue and uncached prompt tokens | If queuing dominates, isolate long requests. If prefill dominates, sweep token budget | Decode stalls or useful answer quality falls |
| Slow single stream | Warm steady decode at short and target depth, weight and KV traffic, host gaps | Confirm residency and kernels. Compare eager vs captured graphs, then a compatible draft method | Median time to a correct answer rises at production load |
| Fast solo, slow in a crowd | Offered rate, goodput, p99 TTFT and TPOT, preemptions, client delay | Sweep admission at fixed traffic, then chunk size. Test a second replica if the model fits | Queue grows during steady state or recovery stalls |
| Agent pauses between tools | Session wall time, useful tool turns, stable prefix tokens, cache evictions and routing | Keep instructions and tool schemas stable. Move volatile values after them. Compare cold, same-session and evicted turns | Tool choices, isolation or new-session latency deteriorate |
| Long context fails | Per-rank free memory, real prompt length, reserved output, cache blocks, concurrent retrieval | Reduce needless reservations, check paging and exact prefix sharing, then consider lower precision | Any requested depth or seat loses retrieval, or a cap is unmeasured |
| Offline batch | Completed useful outputs per hour, energy per task, padding and retries | Bucket by length and increase token budget to the throughput knee | Reruns erase savings, long jobs starve or quality drops |
| Slow startup | Download, page faults, load, graph capture, readiness and first successful turn | Compare local staged weights with existing storage, then warm the actual shapes | Warmup hides a slower cold path or starves steady-state KV |

## Design a test that can lose

1. Pin checkpoint, tokenizer, template, engine build, runtime, hardware clocks,
   output limits and sampling. Save the effective backend from logs. When
   comparing models, hold the task constant and use each supported template.
   Compare elapsed time per correct task across tokenizers.
2. Pick a representative trace. Keep the joint distribution of prompt length,
   output length, prefix overlap, modality and burst timing. Separate cold
   unique prefixes from shared-prefix turns. Strip identifiers and secrets.
   The bundled panel cycles single-turn strings. Use a native trace replayer
   for session history, multimodal payloads, cancellations or arrival traces.
3. Sweep concurrency 1, 2, 4 and up to the required load within the memory cap.
   Then replay fixed arrival rates around the first knee. Refine the bracket
   between the last admissible rate and the first miss. Keep one fresh ledger
   per traffic shape. Confirm with a burst followed by recovery and a soak.
4. Use alternating controls around each candidate. Change one lever first,
   then test interacting winners together and remove each in turn. A smaller
   KV dtype can change both batch capacity and attention kernel. Graph capture
   can consume the memory that the smaller KV format saved.
5. Freeze the winner before a fresh holdout run. Show confidence intervals and
   actual request counts. Six run medians are a screening floor. A p99 from
   40 requests mostly describes one slow request. Collect enough independent
   tail observations across bursts and time windows before claiming a p99 SLO.
   Preserve rejected rows, rerun the complete comparison after fixing a
   measurement problem, and keep quality and cost gates separate.

## Know what fits

- **Dense, GQA or MQA.** Use KV heads, bytes per element and real layer count.
  Verify replication at high tensor parallelism. Measure per-device peaks
  during prefill and decode, including graph pools and workspaces.
- **MoE.** Resident expert bytes set fit. Routed bytes and overlap across
  requests set traffic. Profile router skew, slowest rank and exposed all-to-all
  before changing expert placement. Test compact expert weights separately
  from attention, embeddings, router and output head.
- **MLA, sliding, sparse and hybrid state.** Check the actual cached latent,
  full-attention layers, retained window, indexer and recurrent state. Sparse
  reads can still require full storage. Check rollback, branching and state
  resets across mixed lengths when enabling speculation or prefix reuse.
- **Vision and audio language models.** Pin media, preprocessing, image sizes,
  frames and token expansion. Time upload, encode, prefill and decode separately.
  Test cache hits on repeat media and misses on fresh media.
- **Multiple adapters.** Replay the popularity distribution, adapter misses and
  reloads. Verify that the same prefix with different adapters gives the right
  result. Respect cache boundaries between tenants.
- **Unknown architecture or backend.** Identify input and output contract,
  execution provider, supported dtypes, cache layout and available profiler.
  Run a native baseline and check actual dispatch. Leave unsupported bounds
  unknown. Record effective settings with a pinned documentation link.

## When chat tokens are the wrong unit

These routes require the runtime's native runner. Keep the same control,
quality, cost and rollback procedure. The supplied HTTP harness measures
streaming chat only.

| Workload | First experiment | Primary measure and quality check |
|---|---|---|
| Embeddings and rerankers | [TEI](https://github.com/huggingface/text-embeddings-inference) token batching, length buckets, then precision | Documents or pairs/s at p95, recall@k or nDCG on frozen queries, fixed pooling and normalization |
| Speech recognition | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) batch size at fixed beam, VAD and language | Wall/audio duration, time to stable transcript, word error rate on short and long audio |
| Image or video diffusion | [Diffusers](https://huggingface.co/docs/diffusers/optimization/fp16) compile repeated blocks at fixed shapes, then test attention backend | Warm and cold seconds per output, memory, paired seeds and human or task quality at fixed resolution and steps |
| Encoder, classifier or detector | [ONNX Runtime](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) thread pools or [OpenVINO](https://docs.openvino.ai/2025/openvino-workflow/running-inference/optimize-inference/high-level-performance-hints.html) latency vs throughput hints | Items/s and p99 including preprocessing, accuracy or mAP and CPU utilization |
| XLA or TPU | [JetStream](https://github.com/AI-Hypercomputer/JetStream) or supported native runtime, warm representative length buckets | Compile count, padding, device time, host stalls and correct tasks/s |
| Remote API only | Vary client pooling, request size and in-flight limit inside the allowed quota | End-to-end task time, throttles and billed cost. Hardware and kernel ceilings remain unknown |

## Read the bundled results

- `bench.py` measures TTFT from the first nonempty reasoning or content chunk.
  `ttfo_p50_ms` uses visible content on the single-stream panel. TPOT uses
  elapsed time after the first chunk divided by remaining server-reported
  tokens, with a denominator floor of one. It includes stream teardown.
  Multiple tokens can arrive together. Use native tracing for per-token ITL.
- Open loop sends an initial request followed by seeded exponential gaps.
  TTFT and latency include client dispatch lag. Goodput divides nonempty,
  nonlooping completions meeting both thresholds by elapsed time including
  drain. Default thresholds are 2000 ms TTFT and 80 ms TPOT. Under 95% passing
  flags the run. Report the thresholds and request count. A score under these
  timing rules still needs independent task scoring.
- High `client_delay_p95_ms` or `CLIENT_SATURATED` means the driver may limit
  the result. Repeat on a separate client and cross-check an engine-native
  benchmark. The bundled prefill rate is reported prompt tokens divided by
  TTFT. Queueing, template overhead and cache hits can affect it.
- `compare.py` treats each ledger row as one run. It tests named controls
  separately, without checking chronological order. Each target must beat
  every control with a 95% bootstrap interval clear of parity. A median loss
  over the configured band on another compared metric blocks acceptance.
  Schema 3 hashes the request profile. Check build, model, host, clock state,
  declared SLO and trace provenance yourself. A changed profile requires a
  separately labelled task-level comparison.
- The context gate calibrates generated filler against reported usage and
  requires 90% to 100% of each prompt budget after reserving the answer.
  Record the actual counts. To certify an exact boundary, replay a properly
  tokenized request at that boundary with the server template. The concurrent
  gate tests one wave. Monitor memory separately during a sustained soak.
