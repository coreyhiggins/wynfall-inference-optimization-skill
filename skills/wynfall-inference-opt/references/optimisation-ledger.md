# The optimisation ledger: name the currency you are spending

Every inference technique is a purchase. Before applying one, state which
currency it spends and which budget it relieves. No combination leaves the bill
empty.

This framing comes from the interactive guide at
https://learn-inference.com/ (a companion to *Inference Engineering* by Philip
Kiely, site by Zaid Mukaddam), checked 2026-12-11. The rules below are rewritten
for this skill; illustrative figures on that site are teaching aids, not
measurements, and are not copied here.

## The five currencies

| Currency | Spent when you use | Relieved when you use |
|---|---|---|
| **Latency** | larger batches, longer drafts, cold caches, extra hops | streaming, prefix reuse, smaller/faster models |
| **Throughput** | isolation, strict per-request SLOs, disaggregation hops | batching, speculation, better kernels |
| **Memory** | larger batch, longer context, bigger cache pools | quantisation, KV compression, offload tiers |
| **Intelligence** | aggressive weight/KV quantisation, eviction, truncation | higher precision, larger context, better retrieval |
| **Complexity / carry cost** | forks, custom kernels, multi-engine stacks, autoscaling policy | upstream builds, one engine, simple admission rules |

A decision card names the spend explicitly:

```text
Technique: FP8 KV cache
Spends: intelligence risk (unknown until gated), kernel-change risk
Buys: about 2x KV capacity, predicted +8-18% decode
Proof: needle retrieval, tool panel, interleaved A/B
Rollback: BF16 KV config
```

## Rules worth encoding

### 1. Classify the workload before touching a knob

Write down who waits, what one user action becomes, whether it is online or
offline, and the single number to make small. Chat optimises TTFT and perceived
speed. Agents optimise total tokens and latency per task. Voice optimises the
whole chain. Embeddings optimise throughput first. Batch scoring optimises cost
per item. The named metric, at a percentile, is what every later change is
scored against.

### 2. Roofline first

Compute the ridge point from the precision you will actually run: dense FLOPS
divided by effective memory bandwidth. Work below the ridge is memory-bound;
compute work buys nothing there. Decode at batch 1 is memory-bound on every
shipping GPU. Prefill at a few thousand tokens is usually compute-bound.

Use spec-sheet numbers only as a starting hypothesis. Published FLOPS often
assume structured sparsity. Measure achieved bandwidth and GEMM on the host.

### 3. Derive the latency floor before promising an SLO

Approximate bytes per decode step from the checkpoint, then divide by effective
bandwidth. If the floor already misses the target, the fix is fewer bytes
(quantisation, smaller active model, speculation with real acceptance) or more
bandwidth (a different host or parallelism that genuinely sums bandwidth), not
scheduler tuning.

### 4. Model choice is an optimisation lever

Hold hardware and engine constant and a smaller model that still passes your
evals is usually faster and cheaper by more than any flag. Engines also support
architectures unevenly. An unusual model can lose access to the fast kernels,
quantisation paths and speculators available to mainstream shapes. Score model
candidates on eval pass, speed, context and cost per token together.

### 5. Quantise in risk order

Weights first, activations second, KV cache last. Weights are static. Activations
vary with input and carry outliers. KV errors compound into every later token.
As precision falls, granularity must get finer: per-tensor, then per-block, then
the finer microscaling blocks used by 4-bit formats. Gate every step on a local
eval baseline, not public benchmarks alone.

### 6. Batch to the knee, not the maximum

Sweep concurrency against p50/p95/p99 latency for the real length mix. Pick the
point just before latency climbs steeply. Too little batching wastes the GPU;
too much queues inside the replica where an autoscaler cannot see it.

### 7. Match the fix to the phase that owns the SLO

- TTFT problems are usually prefill problems: prefix reuse, chunk sizing,
  attention kernels, tokenisation and admission.
- Perceived speed problems are usually decode problems: bytes per token,
  attention kernels, speculation and sampler overhead.
- Streaming changes perceived latency without changing the model. It is often
  the cheapest real win for interactive products.

### 8. Lay prompts out for the cache

Prefix reuse needs an exact match from position zero. Put stable material
first: system prompt, then documents, then the changing question. A timestamp
or request id at the top destroys reuse for every request. Treat cache hit rate
as a first-class serving metric.

Fetch-versus-recompute decides the cache tier. A cached prefix is worth using
when fetching it is faster than recomputing prefill. Every gigabyte spent on
cached KV is a gigabyte not available for concurrent requests, so price the
trade explicitly. Tiers, in order: device memory, host memory, then disk or
network only when latency allows.

### 9. Budget long context as a cache problem

KV size grows linearly with context length and concurrency. Compute it before
accepting a long-context SLA. Mitigations include KV quantisation, cold-block
offload, sliding-window or sparse-attention architectures, and bounding the
cache by construction. Retrieval quality is part of the gate.

### 10. Speculation is a latency tool that can lower throughput

Measure draft cost, acceptance rate, accepted length and end-to-end speedup at
the serving concurrency. Long drafts pay less than expected because one
rejection discards everything after it. If measured speedup is at or below 1,
turn it off. Cheap n-gram or lookup speculation is the first try for verbatim-
heavy work such as code editing, quoted summarisation and fixed-schema output.

### 11. Choose parallelism by the fast link on this host

Tensor parallelism splits weights and pays an all-reduce at layer boundaries.
It can sum bandwidth across devices, but only over a fast interconnect. Expert
parallelism pays token-sized all-to-all and is exposed to expert imbalance.
Pipeline parallelism trades bubbles for reach. The wrong dimension can be
slower than not splitting at all. Measure interconnect utilisation and total
latency, not just scaling efficiency.

### 12. Disaggregate only above a real scale threshold

Prefill is compute-hungry; decode is bandwidth-hungry. Long prompts with short
answers benefit most from separation. Below scale, the network hop, KV transfer
and two-pool scaling usually lose. Instrument prefill queue depth as the first
degradation signal.

### 13. Price utilisation honestly

Cost per token is GPU hourly rate divided by achieved throughput and duty
cycle. A GPU busy 30% of the day costs roughly three times per token at the
same price and tuning. Report cost from measured throughput and measured
utilisation, not from a price sheet.

### 14. Alert on queue depth

Queue depth rises before latency does. Instrument queue depth, batch size,
cache hit rate, TTFT, inter-token latency, end-to-end latency, GPU utilisation,
cost per token and output quality together. A mean hides the tail users feel;
use percentiles.

### 15. Treat cold start as four separate costs

Procurement, image pull, weight load and engine startup are different problems
with different fixes: local weight cache, smaller image, persisted compile and
graph caches, and pinned artifacts. If capacity cannot be added quickly, the
system must over-provision, so cold start governs the scaling policy even on a
single host.

### 16. Queue somewhere, bound it, shed deliberately

No queue turns a spike into dropped connections. An unbounded queue turns it
into invisible latency. A bounded queue with explicit shed behaviour fails
faster and more honestly than a request that hangs and then times out.

## Host implications

### GH200-class unified memory

- Host RAM across a fast CPU-GPU link changes what is worth offloading. Cold KV,
  LoRA adapters and expert tiers can live in host memory when fetch beats
  recompute.
- Capacity stops being the only ceiling; achieved bandwidth becomes the limit.
  Keep the per-token latency floor computed from the bandwidth the model
  actually reads through.
- Reserve KV headroom explicitly, especially for long context and high batch.
  Measure driver residency; do not trust a single allocator counter.

### Forge-class multi-GPU PCIe workstations

- Consumer and prosumer PCIe cards without NVLink should default to independent
  replicas, one model per GPU, with data parallelism across cards.
- Use tensor parallelism only when the model does not fit and a measured
  all-reduce cost still wins end to end.
- Pipeline or expert parallelism is plausible only after checking PCIe lane
  width, NUMA placement and host CPU/RAM/disk behaviour.
- For batch-1 decode, quantisation is a precondition rather than an
  optimisation because decode is bandwidth-bound by definition.
- Do not port fractional-GPU advice to cards that do not support it.

### Future or unknown hosts

Run four checks before tuning:

1. Ridge point at the target precision.
2. Interconnect bandwidth in the correct unit, and whether it is node-local or
   fabric-wide.
3. Engine and kernel support for the exact model architecture.
4. Form factor: the same GPU name can hide different memory, bandwidth and
   software support.

New silicon usually takes time to reach broad engine support. Reserve judgement
until the workload is benchmarked on the box.

## What not to copy

- Vendor rack domains, fractional-GPU partitioning, hosted runtimes and
  roadmap claims are not portable tuning rules.
- Precision features assume the SKU exposes them. Probe first.
- Engine rankings move with architecture and release. Benchmark on your model.
- Illustrative numbers teach shapes of arguments. They are not expected values
  for any host.
- Public benchmarks shortlist models. Local evals decide what ships.

## Source

- Learn Inference: https://learn-inference.com/
- Companion book: *Inference Engineering* by Philip Kiely (Baseten)
- Chapters most relevant here: prerequisites/about-your-app,
  prerequisites/model-selection, prerequisites/latency-throughput,
  models/bottlenecks, techniques/quantization,
  techniques/speculative-decoding, techniques/caching,
  techniques/parallelism, techniques/disaggregation,
  production/autoscaling, production/testing-deployment,
  production/client-code.
