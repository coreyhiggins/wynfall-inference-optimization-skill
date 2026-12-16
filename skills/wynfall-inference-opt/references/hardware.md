# GPU field guide

Use one row per observed accelerator or partition. First identify the slow phase.
A fast matrix multiply does not predict interactive latency, and marketing
bandwidth cannot tell you where the weights actually live.

## Establish the device boundary

From the skill directory, start with an inventory. This reads system and driver
metadata and skips tensor allocation. Keep the output local.

```sh
python3 scripts/probe.py --no-bench --out inventory.json
```

Record the board or SoC, runtime target (SM, gfx or equivalent), memory type,
driver, engine revision, quantization, serving rank, visibility mask, NUMA node,
peer links, power source and other tenants. Record any virtual GPU or partition.
Capture actual free memory with the server loaded. Compare peak residency during
prefill, steady decode, eviction, draft verification and simultaneous long turns.

On an idle device approved for synthetic work, use the matching PyTorch build.
The copy test alone allocates two 512 MiB buffers. Run once per visible ordinal.
Use `cuda` for NVIDIA and PyTorch ROCm, `xpu` for Intel, `mps` for Apple.

```sh
python3 scripts/probe.py --torch-device cuda --torch-index 0 --out hardware.json
python3 scripts/ceiling.py model.json hardware.json --device 0 --cap-gib 20
```

The second command illustrates a 20 GiB budget. Substitute the allowed budget
and check the printed name. `--device` selects the zero-based **observation in
the JSON list**, independent of the runtime ordinal. Check for
`bandwidth_source: measured`, the dtype and any diagnostic notes. Duplicate
model names can produce a separate runtime observation. Never add overlapping
observations together. A failed probe can leave estimates or missing values.
Use measured overrides only for the selected device and precision. A partition
can have different limits than its parent. With a sharded model, use per-rank
weights, KV placement and reserves, then verify the slowest rank in a trace.

## Identify the bottleneck

| What changes | First discriminating test | Evidence to collect |
|---|---|---|
| Cold first request only | Restart a disposable replica with and without a compatible compile cache. Separate disk load, compile, capture and first inference. | Time to ready, time to first result, storage reads, graph memory |
| First token rises with prompt length | Compare equal token counts, cold prefixes, warm prefixes and interleaved short decodes. Sweep one prefill budget. | Queue vs execution, cache hits, prompt tokens/s, p99 inter-token gaps |
| Slow decode even at short context | Hold output count and cache depth fixed. Compare resident layers against offload and one supported lower-bit weight kernel. | Device reads, transfer stalls, dequantization time, quality |
| Decode falls off at long context | Compare fixed generation at short, median and near-limit cache depths. Repeat at target concurrency. | KV bytes, block churn, attention time, retrieval accuracy and eviction |
| Idle gaps between short kernels | Capture host dispatch, tokenization and transfers. Compare eager with a small set of captured shapes. | CPU queue, graph hits, fallbacks and reserved bytes |
| Good solo speed, poor load | Run the [load sweep](capacity.md) and replay bursts. Shorten large prefill chunks or change admission one at a time. | Actual arrivals, queue, preemptions, client delay, drain and goodput |
| Scaling stalls | Compare one device, replicas and sharding at the same total traffic and quality. | Rank skew, collective duration, link utilization, useful tasks per GPU-hour |

Use a timeline first. Profile the few kernels responsible for elapsed time.
Replay and counter collection perturb latency. Validate every change in an
uninstrumented repeat. A high utilization percentage alone cannot distinguish
memory traffic, useful computation, synchronization and wasted work.

## Consumer and workstation GPUs

- **GeForce, RTX and older CUDA cards.** Use `nvidia-smi topo -m` and
  `nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version,power.draw,clocks.sm,temperature.gpu --format=csv`
  where supported. Record desktop vs laptop, display use, actual link width,
  OS and cooling. Test a fully resident baseline first. If one layer spills,
  compare a smaller weight format against a shorter KV allocation at the
  required context. Keep a quality reference. On older cards verify compiled
  targets, supported dtypes and a fallback kernel before attempting a build.
- **Multiple consumer cards.** Check peer access inside the actual container.
  Compare two independent workers if each fits. For one large model compare
  layer splitting with tensor splitting. In [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)
  check the current backend, Flash Attention, model and KV restrictions before
  changing split mode. Layer placement affects KV residency. Repeated tensor
  exchanges can dominate PCIe. Watch both boards during long prefill.
- **Radeon and Ryzen.** Match the exact gfx target, OS, runtime and framework
  to the [AMD compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)
  and its Radeon/Ryzen links. Confirm the attention and GEMM paths actually
  selected. Compare a supported native path with a portable backend on the same
  quantized artifact when possible. Treat integrated GPU allocation as shared.
  [PyTorch on HIP](https://docs.pytorch.org/docs/2.15/notes/hip.html) uses the
  CUDA namespace. Do not infer NVIDIA from a CUDA device string.
- **Intel Arc, integrated graphics and Max.** Check `xpu-smi discovery -j` when
  available and [PyTorch XPU support](https://docs.pytorch.org/docs/2.15/notes/get_start_xpu.html).
  Separate discrete local memory from shared system RAM. Test native XPU,
  OpenVINO or a supported SYCL/Vulkan runner with identical tokenization.
  Count host fallbacks, compilation and transfer time. Only enable graphs
  after checking memory growth across realistic shapes.
- **Apple silicon.** Use `system_profiler SPDisplaysDataType` and
  `sysctl -n hw.memsize`. Compare prompt processing and generation separately
  with [MLX LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/BENCHMARKS.md)
  (`mlx_lm.benchmark --model /path/to/model -p 2048 -g 128`) and a matched
  Metal build. Record different conversions as different candidates. Check
  memory pressure and swap during a sustained run. Use [Metal counters](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)
  to investigate slow passes. Retest without capture.

## Data center and multi-node

**NVIDIA.** Check the [compute capability table](https://developer.nvidia.com/cuda/gpus).
GB200/B200 (10.0), GB300/B300 (10.3), RTX 50 series (12.0) and GB10 (12.1)
need separate compatibility checks even when the architecture name matches.
For Ampere or Hopper, compare a known supported precision with one optimized
path. Verify stored weights, activation and KV dtypes, scale layout, actual
kernel symbols and fallback warnings. A model loading successfully does not
prove native low-precision execution. Use the [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
for memory and compute counters. Record MIG profile, power cap and co-tenancy.

**AMD Instinct.** Capture `rocm-smi --showtopo` where available and the
[compute and memory partition modes](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/conceptual/cdna/compute-memory-partition.html)
on MI300/MI350 systems. Compare like partitions. Inspect kernels and copies
using [rocprofv3](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html).
Compare automatic dispatch with one supported attention or expert backend.
For routed models record per-rank expert counts and RCCL all-to-all time.

**Fabric and placement.** Verify NUMA affinity, NIC locality and transport
inside the job. Check whether traffic traverses host memory. Measure all-reduce,
all-to-all and point-to-point at observed payload sizes. Compare tensor
parallelism inside each fast link group with pipeline stages between groups,
expert parallelism for skewed routing and replicas for independent work.
Use the [vLLM parallelism guide](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)
to confirm the installed mode. Disaggregating prefill and decode adds KV handoff,
queueing and extra machines. Count these in end-to-end latency and cost.

## Other hardware and power budgets

- **CPU, Arm and hybrid offload.** Record ISA, thread placement, memory channels
  and socket locality. Sweep physical cores, then SMT, separately for prompt and
  generation. Repeat with local and interleaved memory where appropriate. If the
  model exceeds device memory, sweep offloaded layers at fixed KV depth.
- **Unified memory, laptops and mini PCs.** Include OS, display, CPU and GPU in
  one budget. Avoid double-counting shared mappings. Track pressure, paging and
  sustained clocks. Compare AC to AC and battery to battery. Do not change power
  limits, wiring limits or partition settings as part of discovery.
- **Gaudi, TPU, NPU, mobile or unrecognized device.** Use the vendor profiler and
  a supported runner. Record compiler target, shape buckets, transfers, host
  fallbacks and numerical parity. Start with a tiny known answer and inspect
  the execution plan. Missing counters stay unknown. See the [native workload
  tests](workload-guide.md#when-chat-tokens-are-the-wrong-unit).
- **Efficiency.** Record energy at a declared boundary (board, host or cluster).
  Integrate watts over elapsed seconds including drain, sum across devices and
  divide by successful tasks. Compare cold and sustained results separately.
  Keep idle baseline, power policy, cost period and included components explicit.
