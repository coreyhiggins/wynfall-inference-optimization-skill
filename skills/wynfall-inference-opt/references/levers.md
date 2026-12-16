# Levers, ordered by payoff, with evidence

Tags:

- **[G]** general, seen on more than one stack.
- **[S: stack]** seen on one stack. Check whether it applies to yours.
- **[D]** documented engine behaviour or a published result, not measured by us.

The numbers below come from real hill-climbs. Treat them as priors for what to
try first, never as promises for your machine.

Try the ladder in order. Skipping to speculation or kernel work before the free
config levers is the most common way to waste a day.

---

## L1. Free configuration

- **[G] Persist every JIT, compile and autotune cache across restarts**: SYCL,
  NEO, Triton, Inductor, DeepGEMM, FlashInfer, `~/.cache`, and the engine's own
  compile dir.
- **[D] Measured on an RTX 4070 Ti, llama.cpp build 13077, 2026-12-10:**
  persisting caches removed most startup after the first run. Always record cold
  and warm startup separately, and give each build its own cache dir so a stale
  cache from another build is not used.
- **[S: vLLM] `mmap` weight loading can be extremely slow on some filesystems.**
  Check the load rate in the startup log; `--safetensors-load-strategy eager` and
  a warm page cache are the usual fixes.
- **[G] One compile worker on memory-tight machines**
  (`TORCHINDUCTOR_COMPILE_THREADS=1`). Compile workers held about 6 GiB of
  transient memory.
- **[G] Enable prefix caching explicitly and prove it.** Send the same long prompt
  twice and confirm the second TTFT collapses. Some engines disable it silently
  for hybrid models. Check the metric (`gpu_prefix_cache_hit_rate` or
  `cached_tokens`) is above zero.
- **[G] Set `max_num_seqs` / `max_running_requests` to the concurrency you were
  asked for, not the default.** A default of 256 on a laptop makes every stream
  slower and breaks the memory cap.
- **[G] Tokeniser and chat template overhead is real at short prompts.** Count
  the time before the first token arrives from the engine, then compare with the
  client-visible TTFT. Rendering a large system prompt per turn is a common
  avoidable cost; cache the rendered prefix.

## L2. Memory and KV layout

- **[G] Size the KV pool to N x context deliberately, then prove it with a
  concurrent full-length soak.** Report the pool in tokens and the soak result;
  never advertise streams the scheduler will not admit.
- **[G] For hybrid SSM/GDN/Mamba models, state slots and page size cap
  concurrency, not KV tokens.**
  - `--max-mamba-cache-size` must be large enough for N requests plus speculative
    state, or hybrid-model concurrency silently stays at 1.
  - Block rounding wastes KV. Prefer the engine's exact block size over a round
    number; a few percent of pool can be several extra streams at full context.
- **[G] KV dtype is a trade, not a free win.**
  - FP8 KV halves KV bytes, but some attention kernels lose throughput when they
    have to dequantize every block. If prefill drops after enabling it, look for a
    block-dequantize-then-attend path (dequantize to FP16 with an LSE merge) before
    giving up on the format.
  - On a hybrid model with KV in only a minority of layers, quantized KV can be a
    net loss: the per-step dequant cost is paid on every token while the memory
    saving is small. Measure step time, not just footprint.
  - [D] Low-bit KV on MLX has contradictory published results: some versions
    reduced bytes and increased latency or peak memory. Measure per shape.
  - [D] NVFP4 KV gives about 3.3x capacity over BF16 where kernels exist, and is
    the most quality-sensitive format in this list. Qwen4 was trained for it;
    most other models were not. Gate on RULER/MRCR at your real contexts.
- **[G] Leave headroom.** Over-allocating device memory can livelock some
  drivers; keep at least 1.5-2 GB free beyond weights, KV and runtime. vLLM on
  unified memory compares `gpu_memory_utilization` against free host RAM, and
  values near 0.985 are refused.
- **[G] Memory outside the framework allocator causes OOMs**: a library
  scratchpad, a new primitive per shape, allocator fragmentation. Route
  scratchpads through the allocator, bucket shapes, and try
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **[D] Measured on an RTX 4070 Ti, llama.cpp build 13077, 2026-12-10, via
  `llamabench.py`:** full GPU offload with FlashAttention gave 937.4 tok/s
  prefill and 78.4 tok/s decode; partial offload (`-ngl 30`) gave 411.3 tok/s
  prefill and 10.0 tok/s decode; full offload with FlashAttention off gave
  539.9 tok/s prefill and 65.9 tok/s decode. Partial offload is a prefill/decode
  trade, not a free memory win, and the attention backend can be worth more than
  every scheduler knob combined. Pin the offload split before tuning anything
  else.
- **[G] MLA models: check the engine is using the absorbed path.** A non-absorbed
  MLA implementation materialises per-head K/V and loses the entire memory and
  bandwidth advantage. The KV metric should show roughly
  `layers x (rank + rope)` bytes per token, not `layers x heads x dim`.

## L3. Batching, scheduling and prefill

- **[G] Chunk size trades prefill throughput against decode stalls for other
  users.** Sweep it; there is no universal best.
  - [D] Sweep 512, 1,024, 2,048, 4,096, 8,192 and 16,384, measuring ITL p99 and
    TTFT p95 at the same time. A chunk that maximises prefill tok/s usually
    maximises decode stalls too.
- **[G] CUDA/XPU graphs are usually the single largest c1 win after caching.**
  Capture sizes should cover the batch sizes you actually serve. Capturing many
  sizes costs memory and can fragment performance.
- **[G] Async scheduling and dual-batch overlap are worth testing on Hopper and
  newer.** [D] They overlap the next batch's CPU work with the current batch's
  GPU work. Payoff is largest at small batch and high request rates; it can be
  neutral or negative when the GPU is already saturated.
- **[S: SGLang] Prefill graphs are expensive.** Start with small captures
  (256-512 tokens) and raise carefully; a large capture can consume gigabytes
  and destabilise the server.
- **[G] Disaggregated prefill/decode only pays when the two phases have
  different bottlenecks.** [D] KV transfer bandwidth and routing overhead erase
  the gain on a single node with a fast GPU. Measure end to end, not per phase.

## L4. Precision

- **[G] Fewer bytes per weight when bandwidth bound.** Pick a format the
  hardware decodes natively: on an RTX 3090, AWQ-INT4 beat FP8 because Ampere
  has no FP8 units.
- **[D] FP8 is the safest production default** where the hardware has native
  units: weights, activations and KV. E4M3 for precision, E5M2 when range
  matters.
- **[D] NVFP4 is the important Blackwell format**, with block scaling and native
  tensor-core kernels. It is not a universal INT4 replacement: calibration and
  kernel support decide the result. NVIDIA's long-context test puts NVFP4 KV
  ahead of MXFP4 KV on accuracy at the same bit width.
- **[D] MXFP4 is native for models trained with it (GPT-OSS class).** Requantising
  a BF16 model to MXFP4 is not equivalent, and naive W4A4 requantisation can lose
  much more accuracy than NVFP4 on the same model.
- **[D] EXL3 is sensitivity-aware mixed precision.** It allocates more bits to
  sensitive layers and fewer to bulk experts; community results are commonly
  5-15% quality-at-bitrate over EXL2, but there is no standard cross-engine suite.
- **[D] GGUF K-quants remain the compatibility baseline.** i-quants can improve
  quality per byte, especially with an importance matrix, but are backend
  sensitive and not automatically faster. Compare the exact files and kernels.
- **[D] Int8/FP8 prefill GEMMs are a labelled lossy trade.** In a rotated domain,
  per-row scales can suffice and decode can stay bit-exact while prefill speeds
  up. Treat it as a quality trade, gate it, and label the config.
- **[G] Quality gate every precision change.** Perplexity alone misses
  instruction-following and tool-call regressions. Use at least a 20-task panel
  plus the gates in `gate.py`.

## L5. Speculative decoding

- **[G] Measure per-step time and accepted length separately.** tok/s =
  accepted length / step time. Higher acceptance can be slower when the draft is
  expensive; a longer draft that accepts more can still lose end to end.
- **[G] Prune the draft LM head's vocabulary.** The target still verifies against
  the full vocabulary, so output is unchanged, while the draft's per-step read
  shrinks several-fold. Find the token blocks your workload actually emits and
  keep the head to those.
- **[G] The best draft length depends on concurrency and context.** Sweep it at
  every concurrency you serve. Longer drafts win at c1 and lose at high
  concurrency, where draft and verify cost is paid per stream.
- **[G] Some MTP heads are weak beyond depth 1.** Measure acceptance per depth
  before sweeping; a head that accepts poorly at depth 2 is worse than one draft.
- **[G] On bandwidth-poor devices or hard prompts, speculation can lose.** The
  draft reads the same memory the target needs. If accepted length is low, the
  draft is pure overhead; disable it and say so.
- **[G] Verify must use decode-style attention.** Sending k-query verifies to the
  prefill kernel can make step time grow with context. Run each verify row as a
  decode query and compare per-step time, not only tok/s.
- **[G] Keep sampling on the GPU.** A CPU sampler adds milliseconds per step at
  c1, which is exactly where speculation should be paying.
- **[D] Method choice by workload.**
  - Co-trained MTP: best when the checkpoint has it, cheap to try, head overhead
    is real.
  - EAGLE-3: strongest general drafter when a matching head exists; published
    acceptance ~0.74 on Llama 3.1 8B in vLLM's regression suite, with about 2.1x
    speedup on L4.
  - n-gram / suffix / prompt lookup: excellent for copied text, code boilerplate
    and tool-heavy replay, weak on free prose; a 2026 summary measured 1.41 mean
    accepted length and 0.88x speedup on Llama 3.3 for n-gram.
  - Draft model: portable, costs a second model's bytes and memory.
  - DFlash / DFlash2 / DSpark-class block drafters: draft a block in one forward
    pass conditioned on target hidden features. Strong on predictable code,
    narrower compatibility. Prefer them only after MTP/EAGLE-3 have plateaued.
- **[D] Disable speculation when mean accepted length falls below about 2.** After
  that the verify and draft overhead usually exceeds the gain.

## L6. Parallelism

- **TP first** when the model fits across a node and interconnect is fast.
- **EP / wide EP for large MoE** when all-to-all bandwidth and expert imbalance
  are the limit. Wide EP spreads experts across more devices and reduces per-GPU
  memory, at the cost of all-to-all traffic.
- **PP when memory forces it or interconnect is weak.** Accept pipeline bubbles.
- **DP for independent replicas** when the model and its KV fit per replica and
  you want throughput rather than a bigger model.
- **Check the topology before believing a scaling number.** PCIe vs NVLink,
  NUMA node, and which CPU cores drive which NIC all move results by more than
  most config changes. Use `nvidia-smi topo -m`, `rocm-smi --showtopo`, and
  `numactl --hardware`.
- **[G] Per-GPU balance is a metric.** One device at 100% and the rest at 60% is
  a sharding or expert-routing problem, not a kernel problem.

## L7. Kernel work (only after L1-L6 plateau)

- Write a bit-exact or tight-tolerance test against the old kernel at every row
  count M you serve. A kernel that is faster on one row count can be silently
  wrong on another.
  - Use four levels: weights bit-identical, each layer vs fp64, graph vs eager,
    model KL.
- Read the ISA. Register-region moves, spills and serialized tails hide there;
  a layout fix can halve a projection kernel without touching the algorithm.
- Check memory-model fences on new GPU generations. Split-K partial stores on
  some Xe parts needed uncached stores plus a cache-clean fence; without them,
  results were wrong at some M.
- Thread and tile counts tuned for a bigger card are wrong on a smaller one.
  Sweep them per card; do not carry numbers across GPU generations.
- Under graphs, fusing small kernels rarely helps. If correct fusions give 0%,
  the time is inside the big kernels; stop fusing and profile those.
- Measured and rejected on some Intel Xe stacks (try with care elsewhere): fused
  single-kernel linear (serialized tail); software pipelining or prefetch
  (register spills); lookup-table codebooks (slower than ALU decode); LSC
  prefetch (noise); async scheduling (no gain).

---

## What not to do

- Do not copy a launch command from a different GPU generation and expect the
  same result. FP8 on Ampere, FP4 on anything without native support, and
  `--enable-chunked-prefill` sizes tuned for a datacenter card all misfire.
- Do not tune `max_num_batched_tokens` before you know whether you are
  prefill-bound or decode-bound.
- Do not add speculation to fix a slow prefill. It cannot help.
- Do not chase a ceiling with kernels when the gap is quantisation bytes.
- Do not accept a win that only appears in one run, or only on one prompt.
