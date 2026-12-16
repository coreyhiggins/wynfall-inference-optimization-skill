# Host profiles: GH200, Forge-class, and the next machine

A skill that only works on the machine it was tuned on is a diary, not a skill.
Record the host once, in `host-profile.json`, and let every later decision read
from it. The profile belongs in the experiment directory and, for a permanent
host, in version control next to its recipe.

## The profile

```json
{
  "host": "name-or-id",
  "accelerators": [
    {
      "vendor": "nvidia|amd|intel|apple|cpu",
      "model": "GH200 NVL|RTX 4090|MI355X|Arc Pro B70|Apple M-series",
      "count": 1,
      "memory_gib_each": 96,
      "memory_type": "HBM3e|GDDR7|unified|DDR5",
      "measured_bandwidth_gbs": null,
      "measured_peak_tflops": null,
      "native_formats": ["BF16", "FP8", "NVFP4"],
      "interconnect": "NVLink-C2C|NVLink|PCIe 5.0 x16|xGMI|unified"
    }
  ],
  "cpu": {
    "model": "",
    "physical_cores": null,
    "ram_gib": null,
    "numa_nodes": null,
    "pinned_for_inference": false
  },
  "storage": {"model_path": "", "free_gib": null, "page_cache_warm": null},
  "power": {"on_ac": true, "profile": "", "power_limit_w": null},
  "runtime": {
    "os": "",
    "driver": "",
    "cuda": "",
    "rocm": "",
    "engines_available": ["vllm", "llamacpp"],
    "containers": true
  },
  "workload": {
    "primary": "chat|coding-agent|rag|batch|structured|multimodal",
    "prompt_tokens_p50": null,
    "prompt_tokens_p95": null,
    "output_tokens_p50": null,
    "concurrency_p50": null,
    "concurrency_peak": null,
    "prefix_reuse": "low|medium|high|unknown",
    "tools": false,
    "thinking": false
  },
  "policy": {
    "priority": ["intelligence", "speed", "context", "concurrency", "cost"],
    "quality_floor": "",
    "context_floor_tokens": null,
    "lossy_trades_allowed": [],
    "change_appetite": "config|engine-swap|fork|kernel",
    "time_budget_minutes": null,
    "rollback": ""
  },
  "measured_at": "2026-12-10T00:00:00"
}
```

`probe.py` fills the hardware half. The workload and policy halves come from the
user or from traffic data. If a field is unknown, leave it `null`; a fabricated
profile is worse than an incomplete one.

## Host archetypes

Use these as starting hypotheses. Confirm every line on the actual machine.

### GH200-class unified Hopper

- One large Hopper GPU with CPU-coherent unified memory and a fast CPU-GPU link.
- FP8 is native; FP4 is not. Do not plan around NVFP4 weights.
- Unified memory means host RAM is part of the serving budget and also the
  fallback when VRAM pressure rises. Measure driver residency, not cgroup
  counters alone.
- Attractive for: large single-model serving, high-context sessions, CPU offload
  of experts or tables, and engines with a mature Hopper path. Decide host-tier
  placement by fetch-versus-recompute, not by capacity alone.
- Watch: MPS/time-slicing tenants, power caps, and whether the engine treats the
  device as discrete or unified when sizing KV.

### Forge-class multi-GPU workstation

- Multiple consumer or prosumer discrete GPUs, often PCIe-connected, with a
  strong host CPU and large RAM.
- PCIe TP is usually weak. Independent replicas (DP) or expert parallelism tend
  to beat tensor parallelism across PCIe. Default to one model per GPU and scale
  by replication unless the model genuinely does not fit.
- Attractive for: throughput by replication, one model per GPU, mixed
  experimentation (one GPU for the candidate, one for the control).
- Watch: which GPU owns which NUMA node, PCIe topology and lane width, per-GPU
  power and thermals, and other tenants on the host CPU. The host can ruin
  latency before the GPU does.

### Single large discrete GPU

- The common case: one 24-96 GiB card.
- Bandwidth and native formats decide the quantisation choice. Ampere has no FP8
  tensor cores; Blackwell has the deepest FP4 path.
- Attractive for: the widest engine support and the simplest correctness story.

### Unified-memory laptop or mini PC

- Apple Silicon, Intel/AMD iGPU, GB10-class or Strix Halo-class devices.
- Memory is shared with the OS. Bandwidth is the ceiling and thermals are the
  tax. Speculation often loses on low-bandwidth parts.
- Attractive for: portability and privacy, not datacenter throughput.

### Multi-node

- Tensor parallelism across nodes is almost never right. Use pipeline/expert
  parallelism or disaggregated prefill/decode, and time the collectives first.

## What changes per host

| Decision | Driven by |
|---|---|
| Quantisation format | native units, measured bandwidth, VRAM headroom |
| Offload split | GPU memory vs bandwidth vs CPU speed |
| Parallelism | interconnect generation and topology |
| KV dtype | memory pressure, attention kernel support, quality gate |
| Speculation | bytes per token, accepted length, concurrency |
| Context served | KV bytes per token, state size, resident tables |
| Engine choice | kernel maturity for this GPU + model pair, not brand preference |

## Carrying a recipe to a new host

1. Copy the experiment directory and the best config.
2. Re-probe. Never reuse bandwidth, FLOPs or memory numbers from another host.
3. Recompute the ceiling. Some flags will now be wrong (formats the new card
   cannot execute, parallelism the interconnect cannot support).
4. Re-baseline before changing anything. A config that was best on host A is a
   hypothesis on host B.
5. Re-run the gates. Quality results do not transfer across quantisation or
   kernel changes.
6. Record what had to change and why. That diff is the portability map for the
   next host.

## Naming

Name recipes by host and workload, not by flag:

`gh200-qwen4-coding-agent-intelligence-first.json`

A reader should be able to tell, without opening the file, which machine and
which objective produced it.
