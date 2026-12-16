# Engine and hardware gotchas

Found the hard way. Versions matter; re-check on newer releases.

## General

- **A second engine on the same GPU, or a stray benchmark still running, silently
  halves results or crashes both.** Lock the GPU (`queue.sh`, `queue.ps1`).
- **Correlate "device lost" crashes with the kernel log before blaming code.**
  PCIe link drops (AER replay timeouts, then link down) present as device-lost
  crashes and can also disturb other devices on the same root complex. Check
  `dmesg` first.
- **Forced container stops during a long prefill** caused an Intel Xe GPU page
  fault. Always abort, drain, then stop with a timeout.
- **Very large images can crash vision encoders.** Cap the longest edge.
- **Gateway or proxy timeouts** (often 600 s) cut off long-context tests. Test
  against the engine directly. Retry only on dropped connections, never on
  timeouts.
- **Shells and agents:** `pkill -f pattern` can kill the shell that runs it, and
  `pgrep -f` can wait on itself. Kill by PID.
- **Agent restarts** kill child processes. Detach long jobs (`setsid nohup ... &`
  or a scheduled task) and make them resumable.
- **A warm cache is not a faster kernel.** Check the cache hit metric before
  attributing a TTFT win.
- **Copying a full launch command between machines** carries context you cannot
  see: driver version, GPU count, model revision, env vars, cache dirs. Diff it
  mechanically.

## vLLM

- Prefix caching may be off by default for hybrid (SSM/GDN) models. Enable it and
  check `cached_tokens` or `vllm:prefix_cache_hit_rate`.
- On Intel XPU, only `FULL_DECODE_ONLY` graphs worked. Piecewise capture failed
  with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, and dynamic per-batch draft length
  forces piecewise graphs.
- With MTP, streaming sends several tokens per chunk. Use usage stats for token
  counts.
- mmap loading can be very slow; use `--safetensors-load-strategy eager`.
- On unified memory, `gpu_memory_utilization` is compared against free host RAM,
  and values near 0.985 are refused.
- `--max-num-batched-tokens` below the model's max prompt length silently forces
  chunking. That is fine, but it changes TTFT; set it deliberately.
- A stale `~/.cache/vllm` or `VLLM_CACHE_ROOT` from another build can produce a
  slow or wrong first run. Give each build its own cache dir.
- V1 speculative config is a JSON object. A V0-style `--speculative-model` may be
  accepted and ignored depending on version. Verify with the engine's startup log
  that speculation is active.
- **Launch strings rot between minor releases.** Allocator defaults, block sizes
  and removed flags change the meaning of a copied command. Re-run `--help`,
  re-baseline, and diff the effective config before comparing numbers.
- **Prefix hit rates from logs can mislead.** Prefer the ratio of query and hit
  counters over your measured window.
- **Self-speculative diffusion models need their own method flag.** A standard
  MTP/EAGLE config on such a checkpoint is the wrong lever; use the engine's
  single-forward mode and gate quality separately.

## SGLang

- **Speculative-decoding acceptance counters** update only when a request
  finishes, and some engines count the prefill output token in completion tokens.
  A short probe is therefore biased, and a copied accepted-length figure can be
  inflated. Cross-check with per-step time and end-to-end tok/s.
- **Hybrid models need `--max-mamba-cache-size`** large enough for N requests plus
  speculative state. Otherwise concurrency silently stays at 1. A value of 4 was
  too small for even one request with speculation.
- **The XPU backend (0.5.x) had several bugs, patched in a plugin:** verify was
  greedy-only at any temperature; a stale GDN wrapper; CUDA-only guards on mamba
  scatter; missing fp8 descale in extend; an fp8 Q cast in decode.
- Prefill graphs are not supported by the XPU attention backend.
- `--num-continuous-decode-steps` had no effect with speculative decoding on.
- Shared-expert fusion is only enabled for some backends.
- Large prefill-graph captures (2,048 tokens) used 6.3 GB and crashed; capture up
  to 256-512.
- **Unsupported speculation settings fail at startup in current SGLang.** Block
  drafters with a draft-step count other than 1 are rejected rather than clamped.
  Read the startup log; a silent fallback is no longer the failure mode.
- RadixAttention can thrash on diverse prompts: a high prefix hit rate needs
  actual prefix sharing, not just long prompts.

## TensorRT-LLM

- Engines are built for a maximum batch and sequence length. Exceeding either
  fails at runtime or forces a rebuild.
- Rebuilds are expensive and can change the best config. Version-control the
  build command, not just the engine file.
- FP4/NVFP4 support is model and kernel specific. Check the model's support
  matrix before planning a quantisation win.
- `trtllm-serve` exposes Prometheus only when metrics are enabled. Turn them on
  before the run, not after.
- **Do not production-pin a release candidate.** Recent rc notes list KV-manager,
  suffix-speculation accuracy and first-request MTP risks. Test the rc, serve the
  stable build.

## llama.cpp / GGML

- Quantised KV (q8_0) can be much slower on models with few KV layers.
- MTP/draft support can fall below the no-draft baseline on hard prompts.
- Check work-group sizes in backend kernels: a work-group of 1 in a SYCL copy
  kernel has cost several-fold.
- `-ngl` all layers is not always fastest on a small GPU with a fast CPU. Partial
  offload trades decode speed for memory headroom; measured on an RTX 4070 Ti
  (llama.cpp build 13077, 2026-12-10) `-ngl 30` moved decode from 78.4 to
  10.0 tok/s and prefill from 937.4 to 411.3 tok/s. Pin the split before tuning
  anything else.
- Prompt cache reuse can produce different tokens after a restart if the cache
  is restored with a different context shift setting.
- `llama-bench` measures raw pp/tg; `llama-server` has batching and cache
  behaviour. Quote which one produced the number. `scripts/llamabench.py` records
  the flags and build so the distinction survives in the ledger.
- **Service mode semantics are build-specific.** A control socket and model
  memory limits exist in recent builds; confirm support in `--help` before
  scripting hot-swap logic around them.

## ExLlama / TabbyAPI

- On ROCm, HIP graphs have leaked until crash in some versions. If decode
  destabilises over time, disable graphs and re-measure before blaming the model.
- A busy host CPU costs GPU decode on laptops, severely. Idle the host or move
  the benchmark to a quiet machine.
- EXL3 requires a matching exllamav3 build. A mismatched kernel fails at load or
  produces garbage rather than an error.
- `cache_mode` changes both memory and attention speed; Q4 is not automatically
  better than Q6.

## MLX / mlx-lm

- Quantised KV results are contradictory across versions: fewer bytes can mean
  more latency and higher peak memory. Measure the shape you serve.
- `iogpu.wired_limit_mb` caps GPU-wired memory. Too high destabilises the OS.
- The first generation after load is slower. Warm up.

## Ollama and LMDeploy

- Ollama does not expose the full llama.cpp tuning surface. For a real
  hill-climb, run llama.cpp directly.
- LMDeploy's TurboMind kernels are strong for supported models and fall back to
  PyTorch for the rest. Check which path was selected.

## NVIDIA

- Ampere has no FP8 units; INT4 (AWQ/GPTQ/EXL) wins when bandwidth bound.
- MIG slices change effective memory and bandwidth. Record the slice.
- ECC on reduces usable memory slightly.
- Two processes sharing a card through time-slicing invalidate each other's
  measurements. Check the compute-apps list.
- On Windows, WDDM and hardware-accelerated GPU scheduling add latency and
  variance. Prefer Linux for numbers you intend to publish.

## AMD

- FP4/FP8 support depends on generation and kernel. Do not assume CUDA parity.
- HIP graphs have leaked or crashed in some versions. Disable and re-measure.
- RCCL topology matters. Check `rocm-smi --showtopo` before promising TP scaling.
- VRAM reporting can differ from allocatable memory; leave more headroom.

## Intel

- **Intel Xe (Arc), PyTorch XPU:** `torch.topk` segfaulted on wide inputs (above
  about 2-8K). Use staged top-k or Gumbel-max with `multinomial`.
- Split-K partial stores need uncached stores plus a clean fence on Xe3.
- `UR_RESULT_ERROR_OUT_OF_RESOURCES` means too-large or piecewise graphs.
- **Integrated GPUs and other unified-memory devices:** GPU memory is invisible
  to cgroups; see `methodology.md`. Battery and power profiles move results
  8-10%.
- Over-allocating device memory can livelock the machine; keep at least 1.5 GB
  free.

## Apple

- Bandwidth-poor chips (base M-series) lose with deep speculation.
- The GPU wired-memory limit caps usable memory.
- Battery and thermal state change results mid-run. Use AC and a steady state.

## CPU

- Threads = physical cores, not logical. Hyperthreads usually hurt decode.
- NUMA placement matters more than thread count on multi-socket machines.
- llama.cpp is the practical engine; speculation rarely pays.

## Containers and OS

- `--shm-size` too small breaks some attention and dataloader paths.
- A CPU quota of 1 core makes a fast GPU look broken.
- Page cache state changes weight load time by an order of magnitude. Report
  cold and warm startup separately.
- On Windows, Defender can scan multi-GB weight files during load. Exclude the
  model directory or accept the slow first start.
- Docker on macOS cannot use the Metal GPU. Do not benchmark Apple Silicon inside
  a Linux container.
