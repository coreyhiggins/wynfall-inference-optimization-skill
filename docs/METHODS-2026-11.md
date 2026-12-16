# Methods, as of 30 November 2026

A dated survey of what is actually deployed, what is experimental, and what a
tuning session should expect. Versions move; re-check against the build you have.

This file exists so the skill does not quietly carry 2025 assumptions into 2026
hardware.

## What changed since mid-2025

1. **Speculation is no longer one feature.** EAGLE-3, native MTP, DFlash-class
   drafters and n-gram lookup have different overheads, compatibility and failure
   modes. "2x from speculative decoding" is not a portable expectation.
2. **FP8 KV is mainstream.** FP4 weights and FP4 KV are practical mainly on
   NVIDIA Blackwell and selected kernels, and are model-specific.
3. **MLA and DSA are architecture properties, not flags.** A generic attention
   tuning pass does nothing for them; getting the KV arithmetic right matters
   more than any scheduler knob.
4. **Prefix caching became a first-order production lever** for agent and RAG
   traffic. Cache identity and cache thrashing are the new failure modes.
5. **AMD ROCm reached credible parity for vLLM speculation and FP8 serving**, but
   not feature-for-feature CUDA parity.
6. **Low-bit KV is not automatically faster.** Several backends show fewer bytes,
   more latency, or higher peak memory.
7. **Serving tools split into engine-native and cross-engine.** A single client
   is now often the bottleneck before the GPU is.
8. **Disaggregated prefill/decode moved from research to supported but
   situational.** KV transfer cost decides whether it wins.

## Engine matrix

| Engine | Speculation | KV and caching | Parallelism | Best at |
|---|---|---|---|---|
| **vLLM** (V1, late 2026 builds) | draft model, n-gram, suffix, MTP, EAGLE/EAGLE-3 | paged KV, prefix caching, chunked prefill, FP8 KV, CUDA graphs, `torch.compile` | TP, PP, EP, disaggregation, async scheduling | broadest coverage, portable baseline, ROCm and Gaudi |
| **SGLang** | EAGLE-2/3, MTP, standalone draft, Medusa-class, n-gram | RadixAttention, HiCache tiers, FP8 KV, chunked prefill, FlashInfer/FA backends | TP, DP attention, EP/wide EP, overlap scheduler, PD disaggregation | prefix-heavy and agentic traffic, newest model kernels |
| **TensorRT-LLM** (1.3.x) | EAGLE, EAGLE-3, MTP, n-gram, draft-target | paged KV, FP8 and NVFP4 KV, full graphs, chunked prefill | TP, PP, EP/wide EP, DBO, disaggregation, Dynamo | maximum NVIDIA throughput, Blackwell FP4, DeepSeek-class MoE |
| **llama.cpp** | MTP, EAGLE-3, DFlash-class, n-gram, suffix | GGUF K/i-quants, KV q2-q8, prompt cache | continuous batching, tensor split, CPU offload | portability: CPU, Metal, Vulkan, SYCL, ROCm |
| **ExLlamaV3 / TabbyAPI** | model-specific drafts, speculative paths | EXL3, 2-8 bit cache quant | dynamic batching, TP, some EP | low-VRAM NVIDIA decode at 3-4 bpw |
| **MLX / mlx-lm** | separate draft model | 2-8 bit weights, prefix and rotating cache, optional low-bit KV | single machine, unified memory | Apple Silicon |
| **LMDeploy** | draft, MTP, EAGLE paths | paged KV, prefix cache, 4/8-bit KV policy | TP, graphs | supported models on CUDA |
| **MLC-LLM** | draft for selected targets | compiled kernels | single device | mobile, WebGPU, edge |
| **Ollama** | inherited from llama.cpp, not fully exposed | GGUF, basic caching | limited | convenience, not hill-climbing |

Documentation claims, not guarantees. Check the installed version's `--help` and
startup log before planning around a feature.

## Speculative decoding: what the numbers actually look like

Report **mean accepted length** and **milliseconds per verify step**, not only an
acceptance percentage. Tokens per second is accepted length divided by step time.

| Method | Reported result | Caveat |
|---|---|---|
| EAGLE-3, Llama 3.1 8B, L4 | acceptance 0.742, about 2.15x vs 1.89x for EAGLE | vLLM regression fixture, 2025-11 |
| EAGLE-3, Llama 3.1 8B, H100 | 158 to 373 tok/s, 2.36x | SGLang's own benchmark |
| MTP, co-trained head | 1.3-2.5x when the head is good | head compute is real; weak beyond depth 1 on some models |
| n-gram / prompt lookup, Llama 3.3 | mean accepted length 1.41, 0.88x speedup | excellent on copied text and code, bad on free prose |
| AMD MI300X study | up to 2.31x end to end | varies by model, rate, draft length and task |
| DFlash-class drafters | competitive on code and structured text | narrower compatibility and kernel maturity |

Operational rules that survive the hype:

- Disable speculation when mean accepted length is below about 2.
- Sweep draft length per concurrency: longer wins at c1, shorter wins at c16.
- Prune the draft head's vocabulary. The target still verifies against the full
  vocabulary, so output is unchanged, and the draft read shrinks several-fold.
- Keep sampling on the GPU; a CPU sampler can add milliseconds per step.

## Quantisation in production

| Format | Where it is real | Notes |
|---|---|---|
| FP8 E4M3 | Hopper, Ada, Blackwell, MI300+ | safest lossy step for weights, activations and KV |
| NVFP4 | Blackwell, TensorRT-LLM first | block scaling, native kernels, 4-8% decode over MXFP4 in one 2026 B200 measurement |
| MXFP4 | Blackwell and models trained for it | requantising BF16 to MXFP4 is not equivalent to native training |
| AWQ / GPTQ 4-bit | most GPUs | strong at group 128, needs calibration data |
| EXL3 | NVIDIA via ExLlamaV3 | sensitivity-aware mixed precision, 5-15% quality-at-bitrate over EXL2 in community results |
| GGUF K-quants | llama.cpp everywhere | compatibility baseline; i-quants can improve quality per byte but are backend sensitive |
| MLX 4/6/8-bit | Apple | quantised KV results are inconsistent across versions |

The pattern that holds across all of them: **quantise the bulk, protect the
sensitive parts, and gate on tasks, not perplexity alone.** A 0.2% NLL increase
with a broken tool call is a regression.

## KV cache reduction

| Technique | Status | When it applies |
|---|---|---|
| Paged KV | production everywhere | always |
| Prefix / radix caching | production everywhere | repeated system prompts, multi-turn, agents |
| MLA absorption | production for MLA models | DeepSeek-class architectures; a non-absorbed path throws away the advantage |
| DSA (sparse attention indexer) | a model architecture, not a flag | DeepSeek V3.2-class checkpoints and their kernels |
| FP8 / INT8 KV | production | bandwidth or capacity bound, with an attention-throughput check |
| 4-bit KV | experimental | capacity emergencies, with task gates |
| Eviction and compression (SnapKV, H2O, Quest, RocketKV) | research to early production | task-specific; paper speedups (for example RocketKV's reported 3.7x decode) do not transfer for free |
| CPU / NVMe offload | production for capacity, not speed | latency-tolerant batch, or very fast interconnect with overlap |
| Disaggregated KV transfer | supported, situational | prefill and decode have different bottlenecks and the fabric is fast |

The one rule that saves the most wrong turns: **quantised KV can reduce bytes and
still reduce throughput.** Measure step time, not just memory.

## Attention and prefill kernels

- **FlashAttention-3** remains the Hopper baseline.
- **FlashAttention-4** is a Blackwell-oriented 2026 path. The paper reports up to
  1.3x over cuDNN SDPA on B200 for its workloads; that is a kernel result, not an
  end-to-end serving number.
- **FlashInfer, cuDNN SDPA, AITER (AMD), oneDNN fused SDPA (Intel)** are all worth
  benchmarking at your exact shape and context. Kernel choice can move long-context
  prefill 7-20%.
- **Chunked prefill** trades prefill throughput against decode stalls for other
  users. Sweep 512 through 16,384 and watch ITL p99.
- **Grouped MoE GEMMs** are usually the largest prefill gap: expert rows per chunk
  are small, so efficiency is 15-35% of peak. Padding buckets and decoded-weight
  reuse are the levers.

## Parallelism

- **TP** when the model fits across a node and interconnect is fast. NVLink
  generation matters more than card count.
- **EP / wide EP** for large MoE. Attention data parallel plus expert parallel
  usually beats plain TP once the model exceeds one device.
- **PP** when memory forces it or interconnect is weak, accepting bubbles.
- **DP** for independent replicas and throughput.
- **Dual-batch overlap and async scheduling** help most at small batch and high
  request rate; they can be neutral or negative when the GPU is saturated.
- **Disaggregated prefill/decode** is worth testing when prompt and generation
  phases saturate different resources. Measure end to end including KV transfer.

## Measurement tools in 2026

| Tool | Use |
|---|---|
| `vllm bench serve` | engine-native load test |
| `sglang.bench_serving` | engine-native load test |
| `trtllm-bench` | engine-native throughput and latency |
| `llama-bench` | prefill and decode curves for GGUF |
| GuideLLM | cross-engine load generation with SLOs |
| AIPerf | multiprocess successor to genai-perf, avoids client bottleneck |
| genai-perf | NVIDIA's older standard, still useful |
| EvalScope | quality plus performance |
| MLPerf Inference | externally credible datacenter comparisons |

Use two: engine-native first, then a common harness. When they disagree by more
than 20%, suspect token counting, warm-up or the client.

## Claims to distrust

- A speedup published without the baseline, the prompt panel, the temperature and
  the concurrency.
- "2x from speculation" without accepted length.
- "Lossless" quantisation without a task panel.
- Headline FP4, DSA or RocketKV numbers from a single model and shape.
- Prefill numbers measured on a warm prefix cache.
- Throughput measured with a single-threaded Python client.
- Any comparison across different days, drivers or power profiles.

## Sources

Primary documentation and reports consulted for this survey:

- vLLM: <https://docs.vllm.ai/en/latest/usage/v1_guide>, speculative decoding and
  quantised KV pages.
- SGLang: <https://docs.sglang.ai/advanced_features/speculative_decoding.html>,
  server arguments, quantised KV.
- TensorRT-LLM: <https://nvidia.github.io/TensorRT-LLM/overview.html>,
  quantisation and DeepSeek-on-Blackwell technical blog.
- llama.cpp speculative decoding:
  <https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md>.
- ExLlamaV3: <https://github.com/turboderp-org/exllamav3>.
- MLX LM: <https://github.com/ml-explore/mlx-lm>.
- LMDeploy releases: <https://github.com/InternLM/lmdeploy/releases>.
- Habana vLLM FAQ:
  <https://docs.habana.ai/en/latest/PyTorch/Inference_on_PyTorch/vLLM_Inference/vLLM_FAQs.html>.
- AMD ROCm speculative decoding study:
  <https://rocm.blogs.amd.com/software-tools-optimization/speculative-decoding---deep-dive/README.html>.
- FlashAttention-4 paper, MLSys 2026 proceedings.
- DSA technical report: <https://arxiv.org/abs/2512.02556>.
- RocketKV: <https://github.com/NVlabs/RocketKV>, <https://arxiv.org/abs/2502.14051>.
- vLLM EAGLE-3 regression fixture: <https://github.com/vllm-project/vllm/issues/28135>.
- AIPerf: NVIDIA developer blog on benchmarking LLM inference at scale.
- GenAI-Perf:
  <https://developer.nvidia.com/blog/llm-performance-benchmarking-measuring-nvidia-nim-performance-with-genai-perf>.

Where a number above is a vendor benchmark, it is labelled as such. Nothing in
this file replaces a measurement on your own machine.
