# Hardware playbooks

The same model and engine behave differently on each family. Find the row that
matches the target, apply its checks first, and use its bandwidth efficiency
priors in the ceiling.

`probe.py` fills the numbers. Where it cannot measure, it writes
`"source": "estimated"`. Never present an estimate as a measurement.

## Reading a device correctly

Record, for every accelerator:

- name, architecture generation, compute capability or gfx target;
- memory size and type (HBM2e/HBM3/HBM3e/GDDR6X/GDDR7/LPDDR5X, unified or discrete);
- **measured** copy bandwidth, not the spec number;
- peak BF16/FP16 and the format-native peak (FP8, FP4, INT8);
- driver and runtime version, power limit, current clocks under load;
- link topology to peers (NVLink generation, PCIe generation and width, xGMI);
- whether it is shared with a display or other tenants.

## NVIDIA

| Generation | Native formats | Notes |
|---|---|---|
| Ampere (A100, 3090, A10) | BF16, TF32, INT8; **no FP8** | INT4 (AWQ/GPTQ/EXL) wins when bandwidth bound. 3090 has no NVLink bridge by default; PCIe only. |
| Ada (4090, L40S, 6000 Ada) | FP8, INT4 | Strong FP8; 4090 has 24 GiB and no P2P, so TP over PCIe is weak. |
| Hopper (H100/H200, H20) | FP8 minimum tensor-core precision; no FP4 | FlashAttention-3, TMA, good FP8 KV. NVFP4 checkpoints need a weight-only path. |
| Blackwell (B200/GB200, B300, RTX PRO 6000, GB10) | NVFP4, MXFP4, FP8 | NVFP4 weights and KV where kernels support it. TensorRT-LLM has the deepest path; vLLM and SGLang catch up per release. |
| Rubin (SM107) | preview | TensorRT-LLM 1.3.0 adds preview support. Shipping specifications are unverified. |

Checks:

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu --format=csv
nvidia-smi topo -m
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

- **Clock throttling** shows up as a slow second run. Compare `clocks.sm` at the
  start and end of a 60 s load. If it drops more than 10%, fix cooling or the
  power limit before tuning anything.
- **MPS / time-slicing** shares a card between processes. Any other tenant
  invalidates a benchmark. Check the process list, not just your own container.
- **ECC and MIG** change effective memory and bandwidth. Record whether MIG is
  on and how many slices.
- **WDDM on Windows** adds latency and can move memory. Benchmark from a
  container or WSL2 on Linux where possible; if not, say so in the report.
- **Hardware-accelerated GPU scheduling** and driver power management can add
  5-10% variance on desktop cards. Pin the power profile.

Multi-GPU rules of thumb:

- TP scales until interconnect becomes the limit. NVLink generation matters more
  than the number of cards.
- On PCIe-only boxes, prefer DP (independent replicas) or PP over TP for
  throughput; TP across PCIe often loses to a single card.
- For MoE, EP plus attention DP is usually better than plain TP once the model
  exceeds one card.
- Check NUMA: `numactl --hardware`, then pin the process to the node that owns
  the GPU and NIC.

## AMD (ROCm)

Supported generations in 2026 include MI300X/MI325X and MI350 series, plus
RDNA3/RDNA4 consumer cards with partial support.

```bash
rocm-smi --showproductname --showmeminfo vram --showtemp --showpower
rocm-smi --showtopo
amd-smi monitor
```

- **FP4 and FP8 availability is generation and kernel dependent.** MI300X and
  MI325X have no FP4 rows; MI350X/MI355X do (MXFP4/MXFP6). Do not assume CUDA
  parity. Verify the kernel exists before planning around it.
- **AITER / FlashInfer / TileLang paths** can be much faster than the default
  Triton path. Check which attention backend the engine selected.
- **HIP graphs** have leaked or crashed in some versions. If decode is unstable,
  disable graphs and re-measure before blaming the model.
- **RCCL topology** matters. MI300X class systems often use xGMI; PCIe-only
  consumer cards behave like NVIDIA PCIe for TP.
- **VRAM reporting** can differ from what the allocator can use. Leave more
  headroom than you would on NVIDIA.

## Intel

### Arc GPUs (Xe, Xe2, Xe3)

```bash
xpu-smi dump -d 0 -m 0,1,2,3     # util, memory, clocks, power
clinfo | head -40
```

- **Unified memory accounting**: GPU allocations bypass cgroups. Use
  `drm-resident-*` in `/proc/<pid>/fdinfo`, deduplicated by `drm-client-id`,
  plus anonymous memory.
- **Graphs**: XPU graph capture can hit `UR_RESULT_ERROR_OUT_OF_RESOURCES` with
  large or piecewise captures. Start with full decode-only graphs, small sizes.
- **`torch.topk`** has segfaulted on wide inputs. Use a staged top-k or
  Gumbel-max with `multinomial` in custom sampling paths.
- **Split-K stores** on Xe3 need L1-uncached stores and a cache-clean fence.
  Without them, results are silently wrong at some M.
- **PCIe link drops** have caused "device lost" crashes. Check `dmesg` for AER
  replay timeouts before blaming the kernel.
- Keep at least 1.5 GB free; over-allocation can livelock the machine.

### Gaudi

- The vLLM fork is the practical path. Speculative decoding is experimental and
  not at CUDA parity.
- FP8 weights and KV are supported with INC calibration.
- Single-node HPU TP only; no broad multi-node EP story.

## Apple Silicon

```bash
system_profiler SPDisplaysDataType
sysctl -n hw.memsize
sudo powermetrics --samplers gpu_power -i 1000 -n 5
```

- Unified memory: the GPU and CPU share one pool. `iogpu.wired_limit_mb` caps
  what the GPU can wire. Raise it carefully; too high destabilises the machine.
- Bandwidth is the hard limit. Base M-series chips lose with deep speculation;
  Max/Ultra have enough bandwidth to pay for a draft.
- MLX is the native path. llama.cpp with Metal is the portable path.
- The machine must be on AC and not thermally throttled. A MacBook Air will
  change its answer mid-run.
- Measure with `powermetrics` or `asitop`; battery-only runs are invalid for
  comparisons.

## CPU only

- llama.cpp is the realistic engine. Threads = physical cores, not logical.
- Memory bandwidth, not FLOPs, decides decode. A dual-channel DDR5 desktop is
  roughly 60-90 GB/s; a server with 8 or 12 channels is far better.
- Use the largest quantisation that fits: Q4_K_M is usually the sweet spot,
  Q8_0 if bandwidth allows.
- NUMA: `numactl --interleave=all` can beat local allocation for a model larger
  than one node.
- Do not expect speculation to help on CPU; the draft costs the same memory
  bandwidth as the target.

## Unified-memory laptops and mini PCs

This covers Intel/AMD iGPU, Apple, GB10-class and Strix Halo-class devices.

- `MemAvailable` and cgroup counters under-report GPU residency by 2x or more.
  Sum driver residency plus anonymous memory.
- The memory cap includes the OS and the display. Budget 4-8 GB for the desktop.
- Thermal headroom is small. A 30 s burst can be 20% faster than a 5-minute
  steady state. Measure the steady state for anything you publish.
- Power profile and battery state move results 8-10%. Refuse to run on battery.

## Multi-node

- Check the fabric before the model: InfiniBand vs RoCE vs Ethernet, and whether
  GPUDirect/RDMA is actually in use.
- Tensor parallel across nodes is almost never right. Use PP or EP with
  disaggregated prefill/decode.
- Time a collective (all-reduce, all-to-all) at the message sizes the model
  uses. A slow collective will look like a slow kernel.
- Container networking can silently disable RDMA. Verify inside the container.

## Power, thermals and clocks

- Pin the power profile and report it. On Linux, `powerprofilesctl set
  performance`; on Windows, `powercfg /setactive SCHEME_MIN` or the vendor tool.
- Record the power limit and temperature at the start and end of every run.
- A run that throttles is not a comparison. Discard it, or report both the burst
  and steady-state number.
- For cost, sample power during the run: `nvidia-smi --query-gpu=power.draw
  --format=csv -l 1`, `rocm-smi --showpower`, or `powermetrics`. Joules per
  1K output tokens is the honest efficiency metric.
