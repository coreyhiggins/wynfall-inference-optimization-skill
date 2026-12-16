# Engines: what to use, what to turn, how to measure

Checked 2026-12-10. Flag names move between releases. Run `--help` on the build
you actually have before scripting anything, and trust the engine's own metrics
over a blog post. For dated model and engine facts see `docs/MODELS-DEC-2026.md`
in the repository root. Encode mechanisms and the conditions under which they
pay, not bare percentages copied from a vendor table.

## Choosing an engine

| Situation | First choice | Why |
|---|---|---|
| NVIDIA datacenter, maximum throughput, Blackwell | TensorRT-LLM | Deepest FP4/NVFP4, wide EP, disaggregation, compiled graphs |
| Broadest model and hardware coverage, one portable path | vLLM | Largest model zoo, ROCm and Gaudi support, predictable behaviour |
| High prefix reuse, agentic traffic, newest model kernels | SGLang | RadixAttention, strong scheduler, fast model bring-up |
| Single consumer GPU, GGUF, CPU, Metal, Vulkan, SYCL | llama.cpp | Runs almost anywhere, broad quantisation |
| NVIDIA single node, EXL3 at low bitrate, low VRAM | ExLlamaV3 / TabbyAPI | Excellent decode efficiency per byte at 3-4 bpw |
| Apple Silicon | MLX / mlx-lm | Native Metal, unified-memory aware |
| Mobile, WebGPU, edge | MLC-LLM | Compiles to the target |
| Supported Chinese open models, AWQ, CUDA | LMDeploy | Solid TurboMind kernels for its supported set |
| "Just run it" convenience | Ollama | Easy, but a thin tuning surface; not a hill-climb target |

Two engines on one card invalidate both. Pick one, measure it, and compare
engines only back to back on the same day.

## vLLM

**Relevant knobs**

```
--max-model-len                  context ceiling; set to what you serve, not the model max
--max-num-seqs                   concurrency the scheduler will admit
--max-num-batched-tokens         prefill chunk budget; the main prefill/decode trade
--gpu-memory-utilization         fraction used for weights + KV; leave headroom
--kv-cache-dtype fp8|fp8_e5m2    halve KV bytes; measure attention throughput after
--enable-prefix-caching          on by default in V1 for most models; verify hits
--enable-chunked-prefill         on by default in V1; size it with max-num-batched-tokens
--tensor-parallel-size           TP degree
--pipeline-parallel-size         PP degree
--enable-expert-parallel         EP for MoE; check all-to-all cost
--speculative-config             JSON: model, num_speculative_tokens, draft settings
--speculative-config '{"method":"single_forward"}'   self-speculative diffusion models
--safetensors-load-strategy eager  fixes very slow mmap loads
--cuda-graph-sizes               capture exactly the batch sizes you serve
```

**Metrics**: `GET /metrics` (Prometheus). Useful series:
`vllm:num_requests_running`, `vllm:num_requests_waiting`,
`vllm:gpu_cache_usage_perc`, `vllm:prefix_cache_hit_rate`,
`vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`,
`vllm:request_success_total`, `vllm:spec_decode_num_accepted_tokens_total`,
`vllm:spec_decode_num_draft_tokens_total`.

**Native bench**: `vllm bench serve --model ... --num-prompts ... --request-rate ...`.

**Traps**

- Prefix caching can be off for hybrid SSM/GDN models. Confirm a non-zero hit
  rate, not just the flag.
- On unified memory `gpu_memory_utilization` is checked against free host RAM.
- With MTP, one streamed chunk can contain several tokens. Count with usage
  stats, never chunks.
- A stale compile cache from another build silently serves the wrong graph.
- **Do not carry launch strings across 0.34/0.35.** The KV cache allocator changed
  defaults (block size 64, extensible cache sized from free memory), Model Runner
  V1 is gone, and several old flags were removed. Re-run `--help` and re-baseline.
- **`single_forward` speculation is for self-speculative diffusion checkpoints
  only.** It verifies and drafts in one forward pass. Reported gains are
  model- and prompt-specific; measure accepted length and quality before adopting.
- **Unified memory needs explicit caps.** On DGX Spark-class shared-memory boxes,
  published guidance is to cap both memory utilisation and admitted sequences
  rather than trusting defaults.
- **Multiple structured-output backends can now coexist** on one server; verify
  the selected backend per route instead of assuming one global grammar engine.

## SGLang

**Relevant knobs**

```
--tp / --dp                      tensor or data parallel
--ep-size                        expert parallel for MoE
--max-running-requests           concurrency admitted
--chunked-prefill-size           prefill chunk; -1 disables
--max-prefill-tokens             hard cap on a prefill batch
--mem-fraction-static            weights + KV fraction
--kv-cache-dtype                 fp8_e5m2, fp8_e4m3, auto
--speculative-algorithm          EAGLE3, NEXTN, STANDALONE, NGRAM
--speculative-num-steps          draft depth
--speculative-eagle-topk         tree width
--speculative-num-draft-tokens   tokens proposed per step
--max-mamba-cache-size           concurrency cap for hybrid SSM/GDN models
--attention-backend              flashinfer, fa3, triton, xpu
--enable-hierarchical-cache      host/disk KV tiers
--grammar-backend                structured output fast path
```

**Metrics**: `GET /metrics`. Look for `sglang:num_running_reqs`,
`sglang:num_queue_reqs`, `sglang:token_usage`,
`sglang:prompt_tokens_total`, `sglang:generation_tokens_total`,
`sglang:cache_hit_rate`, and spec-decode accept counters.

**Native bench**: `python -m sglang.bench_serving --backend sglang ...`,
plus `sglang.bench_one_batch` for a single-batch kernel sanity check.

**Traps**

- Speculative acceptance counters may only update when a request finishes. A
  short probe sees a biased sample.
- Hybrid models stay at concurrency 1 until `--max-mamba-cache-size` is large
  enough for N requests plus speculative state.
- The XPU backend historically had bugs in verify sampling, GDN wrappers and
  fp8 casts. Pin a known-good plugin version.
- Prefill graph captures above 512 tokens can consume several GB and crash.
- **Unsupported speculation settings now fail at startup.** DFlash/DSpark with a
  draft-step count other than 1 is rejected rather than clamped. Treat multi-step
  block-draft trees as unavailable unless the installed build proves otherwise.
- **SGLang accepted-length counters can inflate the result** because completion
  tokens include the prefill output token on some paths. Cross-check against
  per-step timing and end-to-end tok/s before quoting accepted length.
- Prefix hit percentages in logs can lag or sample a window. Compute the rate
  from query and hit counters over the run instead.

## TensorRT-LLM

**Relevant knobs**

```
--max_batch_size / max_batch_size     engine build ceiling
--max_seq_len / max_seq_len           context ceiling
--max_num_tokens                      tokens per iteration
--kv_cache_free_gpu_memory_fraction   KV pool from free memory
--enable_chunked_prefill              overlap prefill with decode
--speculative_decoding_mode           draft-target, lookahead, MTP, EAGLE
--enable_attention_dp                 attention data parallel for wide EP
```

**Metrics**: Prometheus via `--metrics` on `trtllm-serve`, and `trtllm-bench`
reports TTFT, TPOT, tokens/s and memory itself.

**Native bench**: `trtllm-bench throughput|latency --model ... --dataset ...`.

**Traps**

- Engine builds are shape-specialised. A new context or batch size can force a
  rebuild, and the rebuild can change the best config.
- Quantisation is offline (ModelOpt). Re-quantising at serve time is not a thing.
- More moving parts than vLLM or SGLang; budget time for the build pipeline.
- **Pin the last stable build unless you have tested the release candidate.**
  The 1.4.0rc line documents crash, accuracy and first-request risks around KV
  cache management, suffix speculation and MTP with attention DP. A release
  candidate is a test target, not a serving default.

## llama.cpp

**Relevant knobs**

```
-ngl N                layers on GPU
-c N                  context
-b N / -ub N          logical / physical batch size
-fa on|off|auto       flash attention
-ctk / -ctv           KV cache type (f16, q8_0, q4_0, ...)
--parallel N          concurrent slots
--cont-batching       continuous batching
--cache-reuse N       prompt cache reuse
--model-draft / --draft-max / --draft-min / --draft-p-min   speculation
--spec-type           alternative spec methods where the build has them
--metrics             expose Prometheus
```

**Native bench**: `llama-bench` for pp/tg curves, `llama-perplexity` for quality,
`llama-server` for the real path. Or use `scripts/llamabench.py`, which runs
`llama-bench -o json`, records the exact flags and build, and writes a ledger row
labelled as a kernel-path measurement.

**Traps**

- Quantised KV can be much slower on models with few KV layers.
- `-ngl` all layers is not always fastest: partial offload can beat it when the
  CPU is fast and the GPU is small.
- Draft support can fall below the no-draft baseline on hard prompts.
- **Service mode is a supervisor, not a tuning flag.** Recent builds add a control
  socket and model-memory limits for hot-swapping models. Verify the installed
  build supports it before scripting around it.
- Backend kernel work-group sizes matter; a SYCL copy kernel with work-group 1
  cost 7.8x.

## ExLlamaV3 / TabbyAPI

**Relevant knobs**: `max_batch_size`, `cache_size`, `cache_mode` (Q4/Q6/Q8/FP16),
`tensor_parallel`, `gpu_split`, `max_seq_len`, prompt cache settings.

**Traps**

- On ROCm, HIP graphs have leaked until crash in some versions. Disabling them
  trades a little speed for stability.
- A busy host CPU costs GPU decode on laptops. Idle the host first.
- EXL3 needs a matching exllamav3 build; mismatched kernels fail at load or
  produce garbage.

## MLX / mlx-lm

Convert with `mlx_lm.convert -q` (or 6/8-bit variants). Serve with
`mlx_lm.server`. KV cache options and quantised KV vary by version: check
`mlx_lm.server --help` on the installed build.

**Traps**

- Low-bit KV has produced contradictory results across versions: fewer bytes,
  more latency, higher peak memory. Measure the exact shape you serve.
- The GPU wired-memory limit (`iogpu.wired_limit_mb`) caps usable memory, and
  raising it too far destabilises the machine.

## LMDeploy

`lmdeploy serve api_server --tp N --cache-max-entry-count 0.8 --session-len ...`.
TurboMind kernels are strong for its supported models; outside that set it falls
back to PyTorch and loses its advantage. `lmdeploy benchmark` gives throughput.

## MLC-LLM

Compiles per target. Use it when the deployment target is mobile, WebGPU or a
device without a good native runtime. It is not a competitor to vLLM or SGLang
on feature breadth.

## Ollama

Thin wrapper over llama.cpp with a curated model set. Useful environment
variables: `OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_LOADED_MODELS`, and the model's
`num_ctx`, `num_batch`, `num_gpu`, `flash_attn`, `kv_cache_type`. If a real
hill-climb is needed, run llama.cpp directly: Ollama does not expose the tuning
surface reliably.

## Benchmarks: use two

A single client can be the bottleneck and make you tune the wrong thing.

1. **Engine-native** first: `vllm bench serve`, `sglang.bench_serving`,
   `trtllm-bench`, `llama-bench`, or `scripts/llamabench.py` for a ledger row.
2. **Cross-engine** second: `bench.py` from this skill, or GuideLLM, AIPerf,
   genai-perf, or evalscope when you need a common harness across stacks.
   Prefer GuideLLM or AIPerf for production load; keep the simplest engine tool
   for feature checks and regressions.

Report which harness produced each number. Two harnesses will disagree, and the
disagreement is information: usually token counting, warm-up, or client
concurrency.

## Metrics you should be able to quote

| Metric | Meaning | Good sign |
|---|---|---|
| TTFT p50 / p95 / p99 | time to first token under load, reasoning included unless the tool says TTFO | p99 within 2-3x p50 |
| TTFO p50 / p95 / p99 | time to first output token, reasoning excluded where the tool supports it | report alongside TTFT for thinking models |
| TPOT / ITL p50 / p95 | per-token time after the first; state whether TTFT is included | flat as context grows, until KV pressure |
| Output tok/s | tokens per second per stream | close to the bandwidth ceiling |
| Aggregate tok/s | all streams, wall clock | scales with concurrency to a point |
| Goodput | requests/s that met the SLO pair (for example TTFT and ITL bounds) | the number to optimise for a service |
| Interactivity | tokens/s/user at a stated latency percentile | pair with throughput per GPU; either alone misleads |
| Queue time | time waiting for a slot | under 5% of end-to-end |
| KV cache usage | fraction of the pool used | below ~0.9, or preemption starts |
| Prefix hit rate | cached prompt tokens / total | high for agent and RAG traffic |
| Accepted length | mean tokens per verify step | above ~2 to keep speculation |
| GPU utilisation | SM busy or memory busy | memory-bound decode shows low SM |
| Power / energy per token | watts, joules per 1K tokens | useful for cost and thermal limits |
