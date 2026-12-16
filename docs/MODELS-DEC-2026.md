# Models and engines, as of 10 December 2026

A dated snapshot for the skill, checked against public sources on 2026-12-10.
Vendors move quickly. Re-check the installed build before scripting anything.

## Last 30 days, to 2026-12-10

Community signal (Hacker News, checked 2026-12-10; web and Reddit were
unreachable in the research run, so treat this as partial coverage):

| Signal | Date | What it is | Trust |
|---|---|---|---|
| Qwen4-35B-A3B launch thread | 2026-12-04 | 1,035 points, 254 comments. Community reports: RTX 6000 Max-Q 96 GB, NVFP4 + DFlash2 at 438 tok/s (4 lanes, 1M context), FP8 + DFlash2 at 359 tok/s, vision and video on. Accuracy loss to NVFP4 "within measuring error" per the posters. | Single-machine community claims, not reproduced here. |
| Qwen4-35B on a phone NPU | 2026-12-09 | A from-scratch C engine reported at 20 tok/s on a phone NPU. | Single poster, unverified. |
| Hosted Qwen4 API | 2026-12-09 | A hosted service advertising 1,500 tok/s for Qwen4 35B with an open-source TTFT bench. | Vendor claim. |
| Inkling 2 Mini in vLLM on one GB10 | 2026-11-27 | 101 tok/s reported, with discussion of aggregate throughput under concurrency. | Single-machine blog post. |
| Automated K8s hill-climbing harness | 2026-11-22 | A Show HN harness tuning vLLM and SGLang on a single A100. | Low signal, not reproduced. |
| Agents writing inference engines | 2026-11-24 | A Show HN asking whether agents can beat vLLM with a from-scratch engine in 12 hours. | Anecdote. |

None of these replace a measurement on your machine. They are priors for what to
try: NVFP4 plus a block drafter on Blackwell-class memory, and native bench tools
for TTFT.

## Qwen4

### What exists

**Qwen4-Max** is a hosted, closed-weight model announced 16 November 2026.
Vendor-reported figures (2.4T backbone, 71B active, a large N-gram embedding
table, 1M context, native text/image/video) are **not independently verified**.
There are no weights to serve, so it is out of scope for a local hill-climb.

**Qwen4-35B-A3B** is open weights (Apache-2.0) and is the model that matters for
local serving. From its Hugging Face model card:

| Property | Value |
|---|---|
| Total parameters | 35B main, plus about 20B N-gram embedding and about 2B MTP |
| Active per token | about 3B (the launch blog says about 3.8B; the card and the blog disagree, so treat active counts as approximate) |
| Layers | 40, hidden 2048, vocabulary 248,320 |
| Layer pattern | `10 x (3 x (Gated DeltaNet -> MoE) -> 1 x (Qwen Sparse Attention -> MoE))` |
| Gated DeltaNet | 32 V heads, 16 QK heads, head dim 128, fixed-size recurrent state |
| Qwen Sparse Attention | 16 Q heads, 2 KV heads, head dim 256, RoPE 64, MQA indexer, budget 512 blocks / 2,048 tokens |
| MoE | 256 routed experts, top-8, plus 1 shared expert, expert intermediate 512 |
| Gated residual | 4 branches, rank 256 |
| Native context | 1,048,576 |
| Attention type | **Not MLA.** GDN linear state plus block-sparse GQA. |
| Speculation | one MTP layer, trained for multiple steps; the module was revised for speed on 2026-12-07 with main weights unchanged |
| Reasoning effort | `xhigh|high|low|off`, default `high`; pin this in the brief, because reasoning tokens change TTFT, cost and perceived speed |

The inference consequence is the shape, not the brand:

- Only the 10 QSA layers hold a KV cache. The other 30 hold a fixed-size state.
- A query reads a capped set of blocks, so the token cap (2,048) belongs in the
  ceiling arithmetic, separate from the stored context.
- A large N-gram embedding table stays resident. It belongs in the memory
  subtraction, not in per-token reads. Offloading it (SSD/CPU) is a lever, not a
  free win.

Set `sparse_attn_token_cap: 2048`, `indexer_bytes_per_token`, `attn_layers: 10`
and `extra_resident_gb` in the model JSON and `ceiling.py` handles all three.

### Formats that exist

- Official BF16 and FP8 checkpoints on the Hub.
- SGLang's cookbook lists BF16, FP8 and NVFP4 recipes for Qwen4.
- GGUF builds exist from community publishers (`ggml-org` and Unsloth dynamic
  mixes, including MLX 4-bit builds). File size is not resident memory.
- Qwen3.8-Flash-Next (26 Aug 2026) is the same architecture family at a larger
  scale (125B main, about 51B N-gram, 6B active). Anything validated on it
  transfers to Qwen4-35B-A3B.

### Engine support, by confidence

| Engine | Qwen4-35B-A3B status on 2026-12-10 |
|---|---|
| vLLM | Verified. Day-0 images exist; v0.35.0 ships Qwen4Exp FP8 QSA kernels. Recipe uses `--kv-cache-dtype nvfp4` and `--attention-config.indexer_kv_dtype fp8`. |
| SGLang | Verified recipe and a `qwen4` image. Whether v1.0.0 contains the support, or a PR build is still needed, is **unverified**. |
| llama.cpp | Merged; MTP shipping. Rolling `b####` builds. |
| Ollama | Announced in v0.40.21 on the llama.cpp backend. No documented MTP flag. |
| ExLlamaV3 / TabbyAPI | Community model cards claim 1.7.0+; the official v1.7.1 notes do not mention Qwen4. **Unverified.** |
| MLX-LM | `qwen4_exp` merged; Qwen4 MoE proper was still open PRs on 2026-12-07. `pip install mlx-lm` rejects it today. |
| TensorRT-LLM | Supports the architecture family (Qwen3.8-Flash-Next on Blackwell in 1.3.0); Qwen4-35B-A3B is not named in the 1.3.0 notes. **Unverified.** |
| LMDeploy, MLC-LLM | No evidence of Qwen4 support. |

### Not real as of 2026-12-10

- **Qwen4-27B: no official existence.** Trackers confirm Qwen has only said more
  open sizes are "on its way", with no names or dates. Treat every Qwen4-27B
  number as a rumour.
- Qwen4-Flash and Qwen4-Plus: no release date.
- Leak-era diagrams from October 2026 (1.2T / 96B active, 64 experts) do not
  match any shipped model. Discard them.

## Engines

Versions verified from GitHub release APIs on 2026-12-10.

| Engine | Latest | Notes |
|---|---|---|
| vLLM | v0.35.0 (8 Dec 2026) | Qwen4Exp kernels; MTP via `--speculative-config`; `nvfp4` KV; `prefill_context_kv_only`; dual-batch overlap under pure TP; configurable `--async-scheduling-depth` |
| SGLang | v1.0.0 (4 Dec 2026) | MTP via `NEXTN`; DFlash/DFlash2 across backends including ROCm; unified memory pool for hybrid models; breakable prefill CUDA graphs |
| TensorRT-LLM | v1.3.0 (20 Nov 2026), v1.4.0rc6 (9 Dec) | Broadest drafter menu: DSpark, DFlash, suffix automaton, PARD, EAGLE-3 dynamic trees, EAGLE 3.1, speculative with LoRA, acceptance-based auto-disable, standalone MTP checkpoints. The rc still carries KV-manager crash, suffix-accuracy and first-request MTP risks, so pin 1.3.0 for serving. |
| llama.cpp | b13170+ (10-11 Dec 2026) rolling builds | EAGLE-3, MTP, DFlash-class, n-gram families; service mode with a control socket and model memory limits; MoE cache work. No stable semantic release was verified. |
| ExLlamaV3 | v1.7.2 (9 Dec 2026) | DFlash2 for looped models; faster autotune. Qwen4 support was added in the 1.7.0 line per release notes. TabbyAPI main tracks it. |
| MLX-LM | v0.32.2 (16 Oct 2026) | Qwen4 MoE not in the pip build |
| LMDeploy | v0.18.0 (28 Sep 2026) | nothing newer |
| MLC-LLM | nightly wheels only | no release objects |
| Ollama | v0.40.21 (4 Dec 2026) | Qwen4-35B-A3B announced; inherits llama.cpp tuning surface only partially |

### Speculative decoding in December 2026

- **MTP** is the default for models that ship a co-trained head (Qwen4 drafts 3
  tokens per step in the vLLM recipe; SGLang's `NEXTN` recipe is 3 steps, top-k 1,
  4 draft tokens).
- **EAGLE-3** remains the strongest general-purpose drafter with a matching head.
- **DFlash / DFlash2** draft a block of K tokens in one forward pass, conditioned
  on target hidden features injected as KV. Published claims of >6x lossless are
  paper results; treat them as priors, not promises.
- **DSpark, DSpine, suffix-automaton and PARD** drafters exist in TensorRT-LLM
  1.3.0 and vLLM 0.35.0. Compatibility is narrower than MTP.
- **n-gram / suffix / prompt lookup** still wins on copied text, code boilerplate
  and tool-heavy replay, and still loses on free prose.
- **Self-speculative diffusion** (`single_forward` in vLLM) is a separate method
  for diffusion checkpoints: one forward pass verifies the current block and
  drafts the next. Reported gains are checkpoint- and prompt-specific; encode
  the mechanism and the quality gate, not the headline multiplier.
- **No bare percentages in the skill.** Encode mechanisms and the conditions
  under which they pay (concurrency, context, precision, batch), because vendor
  multipliers do not transfer across hosts.

The operational rule that survived every benchmark: **speculation is a
low-concurrency optimisation.** Published Qwen4 measurements show MTP *off*
beating MTP *on* at concurrency 128, because draft overhead stopped paying.
`ceiling.py` charges draft cost per stream for exactly this reason.

### KV cache

- **NVFP4 KV** gives roughly 3.3-3.4x capacity over BF16 where kernels exist.
  It is also the most quality-sensitive format in this list: one 2026 test found
  a 5.5-point MRCR drop at 128K on a model not trained for it. Qwen4 is the
  exception because it was trained with an NVFP4 KV cache. Gate every other model.
- **FP8 KV** is about 1.9x capacity with the smallest measured quality cost, and
  it is the default production compromise on Hopper and newer.
- **MXFP4** matches NVFP4 on bits and loses on accuracy in NVIDIA's published
  long-context test (about 77.8% vs 81.9% MMLU with the KV cache quantized).
  Prefer NVFP4 wherever the kernel exists.
- **INT8 / q8_0 KV** is mostly a llama.cpp and LMDeploy story.
- **SGLang 1.0's unified memory pool** replaces the fixed KV/state split for
  hybrid Mamba/GDN models. For a Qwen4-shaped model that is a first-order lever:
  the state pool and the KV pool stop fighting over a hard-coded fraction.
- **Host-resident tables are a capacity lever, not a free win.** Large N-gram,
  PLE and Engram-style tables can live partly on host memory, but resident size
  still counts against the machine. A 1M-context claim that needs multiple
  288 GB accelerators plus host tables is not a single-card recipe.

### Prefix caching and scheduling

- vLLM prefix caching is on by default in the V1 engine.
- SGLang's RadixAttention wins when traffic actually shares prefixes (agents,
  RAG behind a fixed system prompt, tree search). Measure the hit rate; do not
  assume it.
- TensorRT-LLM 1.3.0 added conversation-affinity routing for disaggregation and
  prefix caching for Mamba hybrids.
- All four large NVIDIA engines ship chunked prefill, CUDA graphs and
  disaggregated prefill/decode. Disaggregation still pays only when the two
  phases saturate different resources.
- **SGLang v1.0 fails fast on unsupported speculation settings.** A block drafter
  with more than one draft step is rejected at startup instead of being silently
  clamped. Do not assume multi-step DFlash/DSpark trees there.
- **vLLM launch strings from before 0.34/0.35 are suspect.** Allocator defaults,
  block size and removed flags changed. Drop stale `gpu_memory_utilization`
  assumptions, re-run `--help`, and re-baseline.

## Hardware, December 2026

| Family | Native formats that matter | Caveat |
|---|---|---|
| NVIDIA Ampere (SM80) | INT8, BF16; **no FP8 tensor cores, no FP4** | FP8 KV buys capacity, not throughput. INT4 wins when bandwidth bound. |
| NVIDIA Ada (SM89) | FP8, INT8 | NVFP4 KV kernels exist via FlashInfer sparse attention. |
| NVIDIA Hopper (SM90) | FP8 minimum tensor-core precision; **no FP4** | FlashAttention-3. NVFP4 checkpoints need a weight-only Marlin path. |
| NVIDIA Blackwell (SM100/SM10x, SM120) | NVFP4, MXFP4, FP8 | Deepest path is TensorRT-LLM; vLLM and SGLang follow per release. B300 is 288 GB HBM3e. |
| NVIDIA Rubin (SM107) | preview | TensorRT-LLM 1.3.0 adds preview support. Shipping specs are unverified. |
| AMD MI300X/MI325X (gfx942) | FP8, BF16; **no FP4** | 192-256 GB HBM. Different software target from gfx950. |
| AMD MI350X/MI355X (gfx950) | MXFP4, MXFP6, FP8 | FP4 exists but the ROCm kernel stack is behind CUDA's. |
| Intel Arc / Xe | INT4/INT8 emphasis | XPU wheels exist in vLLM 0.35.0. Vendor 2x/4x claims are unverified. No Qwen4 evidence. |
| Intel Gaudi | FP8 | Out-of-tree vLLM plugin; speculative decoding experimental. |
| Apple Silicon (M5 family) | MLX 4/6/8-bit | Every published Qwen4 Apple number is single-tester and mutually contradictory. |
| CPU-only | GGUF K-quants, llama.cpp | AVX2/AVX512; bandwidth, not FLOPs, decides decode. |

## Quantization, December 2026

| Format | Where it is real | Note |
|---|---|---|
| NVFP4 | Blackwell, TensorRT-LLM deepest | E2M1 values, 16-element blocks, FP8 E4M3 scale. Best FP4 accuracy where kernels exist. |
| MXFP4 | Blackwell, MI350 class, native MXFP4 models | E2M1, 32-element blocks, E8M0 scale. Requantizing a BF16 model is not equivalent to native training. |
| FP8 E4M3 | Hopper, Ada, Blackwell, MI300+ | Safest lossy step for weights and KV. |
| INT8 | KV side in llama.cpp/LMDeploy; W8A8 where calibrated | Prefer per-channel or block scales. |
| AWQ / GPTQ | vLLM via `llm-compressor`, TensorRT-LLM | AutoAWQ is deprecated; the maintained path is `llm-compressor` W4A16. |
| EXL3 | ExLlamaV3 | QTIP-derived, fractional bitrates (3.75/4.0/6.0 bpw), `-hq` promotes attention layers, separate head/vision widths, 2-8 bit KV. |
| GGUF | llama.cpp everywhere | K-quants are the baseline; i-quants and TQ types improve quality per byte but are backend sensitive. Compare exact files. |
| MLX 4/6/8-bit | Apple | Group-wise affine. KV quantization results are inconsistent across versions. |

Quality practice that holds up: pin a small deterministic smoke check (for
example GSM8K at temperature 0), then gate any weight or KV format change on
RULER 32K/128K, MRCR and a task panel. Weight quantization and KV quantization
fail differently, so gate them separately.

## Measurement, December 2026

- **Percentiles, not means.** TTFT, ITL/TPOT, end-to-end latency at p50/p95/p99.
- **State the ITL convention.** AIPerf excludes TTFT from ITL; LLMPerf includes it
  as the first gap. Identical timings produce different ITL in different tools.
  Likewise, TTFT may include reasoning tokens while TTFO excludes them. Name the
  convention in every report.
- **Goodput under SLO** is the operational metric: count only requests meeting
  the TTFT and ITL bounds. Raw throughput with half the fleet breaching SLO is a
  vanity number.
- **Accepted length** alongside every speculative claim, measured at your
  concurrency, not the vendor's. Accepted length is tokens per verify step;
  acceptance rate is accepted drafts over proposed drafts. Some counters include
  the prefill output token, so cross-check with per-step time.
- **Prefix hit rate** measured per workload, never assumed from a flag. Compute
  it from query and hit counters over the measured window.
- **Energy per token** from sampled power (DCGM/pynvml, `nvidia-smi`, `rocm-smi`,
  `powermetrics`), never from TDP.
- **Pin the workload shape**: streaming on, a minimum output length, `ignore_eos`
  where the tool supports it, or models stop early and nothing is reproducible.
- **Windows timing**: use `time.perf_counter()`. `time.monotonic()` has
  historically mapped to a coarse tick (about 15.6 ms) on Windows, which destroys
  per-token timing. Check `time.get_clock_info("monotonic").resolution` on your
  interpreter rather than trusting either behaviour.
- Prefer **AIPerf** or **GuideLLM** for production load generation. Both avoid
  making a single Python client the ceiling. Use the engine-native bench as a
  second opinion and for regression checks.
- Keep on-GPU time and end-to-end latency separate. The gap is diagnostic:
  excellent kernel time with poor end-to-end means queueing, routing, network or
  client work owns the problem.
- Treat compiled artifacts as host-specific. Tensor plans, CUDA graphs and
  kernel caches must be rebuilt when the GPU or configuration changes.

## What could not be verified

1. Qwen4-Max internals (closed weights, vendor-asserted numbers).
2. Qwen4-35B-A3B active parameter count: the card says about 3B, the launch blog
   says about 3.8B.
3. Whether SGLang v1.0.0 contains Qwen4 support or a PR build is still required.
4. TensorRT-LLM support for Qwen4-35B-A3B specifically.
5. llama.cpp service-mode scheduling semantics; only the feature surface is
   confirmed.
6. Every Apple Silicon Qwen4 throughput figure.
7. Rubin shipping specifications beyond preview support.
8. Any Intel Arc/Xe3 or Gaudi 3 Qwen4 result.
9. Vendor throughput multipliers on Rubin, GB300 and datacenter MoE serving.
10. Whether the 7 Dec Qwen4 MTP revision materially changed acceptance length.

## Sources

Checked 2026-12-10. Primary first, then the rest.

- Qwen4-35B-A3B model card: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Qwen4-Max announcement: https://qwen.ai/blog?id=qwen4-max
- vLLM Qwen4 post, 2026-12-04:
  https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md
- vLLM single-forward diffusion post, 2026-12-10:
  https://vllm.ai/blog/2026-12-10-zaya1.5-8b-diffusion
- vLLM Rubin serving post, 2026-12-10:
  https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin
- AMD DeepSeek-V4.1-Flash 1M context on MI355X, 2026-12-09:
  https://www.amd.com/en/blogs/2026/deepseek-v4-1-flash-1m-context-on-amd-instinct-mi355x-gpus.html
- TensorRT-LLM v1.4.0rc6 release and known issues, 2026-12-09:
  https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc6
- llama.cpp service mode:
  https://github.com/ggml-org/llama.cpp/pull/31489
- SGLang Qwen4 cookbook: https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B
- vLLM docs: https://docs.vllm.ai/en/latest/usage/v1_guide
- SGLang server arguments: https://docs.sglang.io/advanced_features/server_arguments.html
- TensorRT-LLM overview and quantization:
  https://nvidia.github.io/TensorRT-LLM/overview.html
- llama.cpp speculative decoding:
  https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
- ExLlamaV3: https://github.com/turboderp-org/exllamav3
- MLX-LM: https://github.com/ml-explore/mlx-lm
- LMDeploy releases: https://github.com/InternLM/lmdeploy/releases
- NVIDIA NVFP4 KV cache blog:
  https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache
- AIPerf: https://developer.nvidia.com/blog/benchmarking-llm-inference-at-scale-with-aiperf
- GenAI-Perf:
  https://developer.nvidia.com/blog/llm-performance-benchmarking-measuring-nvidia-nim-performance-with-genai-perf
- PEP 418 (clocks): https://peps.python.org/pep-0418
- DFlash paper: https://arxiv.org/abs/2602.06036
- Learn Inference (interactive companion to *Inference Engineering*):
  https://learn-inference.com/
- Engine releases: github.com/vllm-project/vllm, sgl-project/sglang,
  NVIDIA/TensorRT-LLM, ggml-org/llama.cpp, turboderp-org/exllamav3,
  ml-explore/mlx-lm, InternLM/lmdeploy, ollama/ollama.

Where a number above is a vendor benchmark, it is labelled as such. Nothing in
this file replaces a measurement on your own machine.
