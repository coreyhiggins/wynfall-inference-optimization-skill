# Playbooks: time-boxed recipes

Each playbook is a concrete sequence. Run the commands from the experiment
directory. Replace names and URLs with the real ones.

Every playbook ends the same way: a table, a limit, and what was not verified.

---

## 1. The 30-minute quick win

For "make it faster" with no target. Do not touch kernels or speculation.

```bash
python3 scripts/probe.py --out hardware.json
python3 scripts/server_probe.py --base-url http://127.0.0.1:8000 --out server.json
python3 scripts/bench.py run configs/base.json --reps 6          # baseline
```

Then, in order:

1. **Prefix caching on and proven.** Set the flag for the engine, send the same
   4K prompt twice, confirm the second TTFT collapses.
2. **Graphs on.** CUDA/XPU graph capture for decode. Re-run. This is often 2x c1
   on its own.
3. **Persist compile caches.** Restart twice and compare startup. If the second
   start is not much faster, fix the cache dir.
4. **Right-size `max_num_seqs` and the KV pool** to the requested concurrency.
5. **Sweep the obvious:** `max_num_batched_tokens` or `chunked-prefill-size` over
   1K, 2K, 4K, 8K.

Accept only wins that beat both neighbouring controls. Report the ceiling and the
remaining gap; do not start L5.

Expected outcome: 1.2-2x c1, large TTFT win on repeated prefixes, or a clear
statement that the server is already near its bound.

---

## 2. Agentic coding server

Long system prompts, tool definitions, many turns, high prefix reuse.

```bash
python3 scripts/bench.py run configs/base.json --workload agent --concurrency 1,4 --reps 6
```

Targets in priority order: TTFT p95 on the real prompt length, prefix cache hit
rate, c1 decode, tool-call round-trip latency.

Steps:

1. Make the rendered prefix byte-identical across turns. Remove timestamps,
   request ids and reordered tool lists.
2. Enable prefix caching and confirm the hit rate is above 60% on turn 2+.
3. Size the KV pool for the session concurrency, not the user count.
4. Sweep chunked prefill for TTFT p95, not throughput.
5. Only then try speculation. Code has high acceptance, but verify the draft does
   not inflate TTFT.

Gate: tool call succeeds, quotes the code, and the second turn is much faster
than the first.

---

## 3. Long-context RAG

32K-128K prompts, retrieval accuracy matters.

```bash
python3 scripts/bench.py run configs/base.json --prefill 4096,32768,131072 --long 131072
python3 scripts/gate.py --config configs/base.json --context 131072 --write-baseline reference.json
```

Steps:

1. Confirm the engine's real max context equals what you serve. Silent truncation
   looks like speed.
2. Sweep chunk sizes at the service latency target.
3. Compare attention backends at the actual context length, not at 4K.
4. Try KV quantisation only after recording baseline needle results. Re-run the
   needles; if retrieval drops, reject it regardless of speed.
5. Size the KV pool for N concurrent full-length requests and soak it.

Gate: needles at 50%, 85% and 100%, all exact, plus 4/4 in the soak.

---

## 4. Multi-GPU MoE

Large MoE on 4-8 devices.

Steps:

1. Record topology: NVLink/xGMI vs PCIe, NUMA, NIC placement.
2. Baseline TP. Then attention-DP plus EP. Compare at the same concurrency.
3. Check per-GPU utilisation and memory balance. One device at 100% and others at
   60% means the sharding or routing is wrong.
4. Time the collectives at the model's message sizes.
5. Only then tune chunk size, max sequences and graphs.
6. Consider disaggregated prefill/decode last; measure end to end including KV
   transfer.

Gate: all devices loaded, no OOM at target concurrency, p99 TTFT within SLO.

---

## 5. Laptop or unified-memory mini PC

One device, shared memory, thermal limits.

Steps:

1. AC power, performance profile, display idle.
2. Measure real bandwidth with `probe.py`. The spec sheet is fiction.
3. Compute the ceiling before trying 100 tok/s.
4. Keep 1.5-4 GB free for the desktop; the memory cap includes the OS.
5. Try graphs, then a smaller quantisation, then a pruned draft head.
6. Measure steady state over 5 minutes, not a 20 s burst.

Expect: speculation often loses on base M-series and low-bandwidth iGPUs. Say so
with the acceptance number.

---

## 6. CPU only

1. Threads = physical cores. Test one thread fewer as well.
2. Largest quantisation that fits, usually Q4_K_M.
3. `--numa interleave` on multi-socket.
4. Batch size and context are the main knobs; graphs and speculation rarely pay.
5. Report tokens per second per watt if the machine is always on.

---

## 7. Batch and offline

1. No latency SLO. Optimise tokens per dollar and total completion time.
2. Maximise batch and sequence budget within memory.
3. Disable speculation unless aggregate throughput improves.
4. Sort or bucket by length if the engine supports it.
5. Measure the whole job, including load and teardown.

---

## 8. Blackwell with NVFP4

1. Confirm the engine build and kernels support NVFP4 for this model.
2. Compare BF16, FP8 and NVFP4 weights at the same concurrency.
3. Add NVFP4 KV only if the attention kernel supports it and quality gates pass.
4. Enable wide EP for MoE and check all-to-all cost.
5. Try full-graph capture and disaggregation only after the simpler levers
   plateau.

Do not assume the biggest headline number applies to your model. Measure.

---

## 9. AMD ROCm

1. Record the GPU, ROCm version and kernel paths the engine selected.
2. Check whether FP8 is actually used, not just requested.
3. Disable HIP graphs if decode is unstable, re-measure, then re-enable on a
   fixed version.
4. Compare AITER/FlashInfer/Triton attention backends at your context length.
5. Check `rocm-smi --showtopo` before promising TP scaling.

---

## 10. Apple Silicon with MLX

1. Convert to 4-bit and 6-bit, compare quality and speed.
2. Try 8-bit KV or rotating cache only if the version supports it and the shape
   improves.
3. Measure on AC, warm, with the display on the same state.
4. Report wired memory, not just process RSS.

---

## 11. Audit an existing config

No changes. Answer four questions:

1. What is the theoretical ceiling on this hardware?
2. What is the config actually achieving?
3. Which levers are unset or set wrongly for this hardware?
4. What is the single highest-value change, and what would it be worth?

Use `server_probe.py`, `probe.py`, `ceiling.py` and a short `bench.py` run. Do not
run the full ladder.

---

## 12. "How many users fit?"

1. KV bytes per token from the model config.
2. Usable memory under the cap after weights, state and runtime.
3. Max full-length streams.
4. Soak at that concurrency with full-length requests.
5. Open-loop sweep to find the goodput knee.
6. Answer as "N requests/s at SLO X for this prompt mix, with 25% headroom".

If the answer is "one", say one and explain why.

---

## 13. GH200-class unified Hopper

1. Record the host profile first: unified memory, native formats, interconnect,
   host RAM and power limits. Do not assume a discrete-GPU memory model.
2. Measure bandwidth, GEMM and CPU-GPU transfer cost. FP8 is native; FP4 is not.
3. Compute capacity with host RAM included and driver residency measured.
4. Compare a memory-resident configuration against a CPU-offload tier only
   after the resident baseline is gated.
5. Gate intelligence and retrieval at the served context, not at 4K.

Outcome: a recipe that states whether the win came from unified memory, format
choice, offload, or scheduling.

---

## 14. Forge-class multi-GPU workstation

1. Record PCIe topology, NUMA placement, per-GPU memory and host CPU capacity.
2. Baseline one model per GPU (data parallel) before tensor parallelism.
3. If a spare GPU exists, keep it as the control device for interleaved A/B.
4. Compare TP, EP and DP at the same concurrency and prompt mix.
5. Check per-GPU utilisation balance. An idle or saturated device is a topology
   or routing problem before it is a kernel problem.

Outcome: a topology-backed choice, not a copied multi-GPU launch string.

---

## 15. Speed, intelligence and context trade-off review

1. Build the Pareto options from ceilings and prior measurements.
2. Label every number measured, predicted, published or unknown.
3. Render a decision card with `scripts/recommend.py`.
4. Grill only the questions that change the choice: priority, quality floor,
   context floor, loss budget, change appetite, budget and rollback.
5. Measure the chosen option. Do not measure every option unless the decision
   is genuinely close and the budget allows it.

Outcome: the user chooses the objective, the agent proves the result.

---

## 16. Fork or kernel review

1. Confirm config levers have plateaued and the remaining gap is profiled.
2. Write `FORK.md` using `references/forks-and-kernels.md`.
3. Check upstream first: flag, nightly, PR, supported plugin, then minimal fork.
4. Present the fork decision card before editing engine code.
5. Patch one thing, test every served shape, interleave against upstream, and
   prove clean-build equivalence.

Outcome: either a narrow, rebased-able patch with a rollback, or a clear
statement that upstream is the right place to stay.
