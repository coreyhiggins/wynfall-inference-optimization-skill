# Computing theoretical ceilings

A ceiling estimates performance under explicit assumptions about bytes moved,
operations performed and efficiency. A measured result above the estimate is a
reason to recheck those assumptions, cache reuse and the token counts.

Use the [GPU field guide](hardware.md) to select the device and precision.
Record whether each input came from a measurement, a specification or a guess.

- **Bandwidth.** The PyTorch probe repeatedly copies 512 MiB on one device.
  The read and write together account for 1 GiB of traffic per copy.
- **Compute.** The probe measures square GEMMs at 4096 and 8192. The best
  result is a short-run reference. Check sustained performance with real
  shapes and the deployed dtype. FP16 results are recorded separately.
- **Efficiency.** Use the following starting assumptions for a sensitivity
  analysis. Replace them with observations once the target is available.

| Quantity | Practical value |
|---|---|
| Decode bandwidth efficiency | 0.60-0.90 of measured copy bandwidth |
| Prefill MFU, dense | 0.40-0.60 of measured BF16/FP16 peak |
| Prefill MFU, MoE at small batch | 0.15-0.35, because expert GEMMs have few rows |
| Prefill with FP8/INT8 tensor cores | measure the selected kernel, including conversion and scaling costs |
| Attention kernel efficiency | 0.4-0.7 of the GEMM roofline at long context |

## 1. Decode is a bandwidth problem

One target forward pass reads:

```
B_step = dense_weight_bytes                       # attention/linear-attention, shared experts, router, norms
       + expert_bytes * fraction_experts_hit      # MoE: only routed experts are read
       + lm_head_bytes                            # 10-25% of total on large vocabularies; 0 if tied and reused
       + kv_bytes_per_token * context             # grows with context; dominates at long context
       + state_bytes * 2                          # SSM/GDN/Mamba state read + write, if hybrid
       + draft_bytes                              # only when speculating
```

**Expert fraction.** For one row with top-k of n experts, `k/n`. For a batch of
`R` rows (R = concurrency x (drafts + 1) verify rows):

```
fraction_experts_hit = 1 - (1 - k/n)^R          # expected distinct experts / n
```

This overestimates when `R * k` approaches `n`; clamp at `min(1, R*k/n * 1.1)`.

**KV bytes per token.** Use the architecture, not a guess:

```
MHA/GQA:  kv_bytes_per_token = n_kv_layers * 2 * n_kv_heads * head_dim * bytes_per_elem
MLA:      kv_bytes_per_token = n_kv_layers * (kv_lora_rank + qk_rope_head_dim) * bytes_per_elem
Hybrid:   sum over layers that actually keep KV; linear-attention layers keep state instead
```

The factor 2 is K and V. MLA stores one compressed latent plus the rope part, so
the naive `heads x dim` formula overstates it by 10-30x. Get this right or every
capacity number you produce is wrong.

**Decode rate**:

```
tokens_per_second = bandwidth_effective / B_step        # one stream, no speculation
```

**With speculative decoding.** Let `d` be the number of drafts, `a` the mean
accepted length (1 + accepted drafts), and `k` the draft's own per-step read:

```
B_verify = dense + lm_head + expert_bytes * fraction(R = concurrency*(d+1)) + kv_read * (concurrency)
B_draft  = concurrency * d * (draft_layer_bytes + draft_head_bytes)
rate     = bandwidth_effective * concurrency * a / (B_verify + B_draft)
```

Two consequences that people get wrong:

- The draft head is often the largest part of the draft cost. Pruning its
  vocabulary to the 256-512 most used token blocks can cut draft bytes 8x and
  buys more than an extra draft.
- A draft that accepts 15% at depth 2 is worse than one draft. Measure acceptance
  **per depth** before choosing.

**Batch decode** reads the dense weights once for all streams, so aggregate
throughput rises with concurrency until the expert union or the per-stream KV
read dominates. That is why c8 can be 3-5x c1 on one card, and why the same
config can be flat on another.

- **Sparse attention (QSA/DSA class):** a query reads a capped set of blocks, not
  the whole window. Put the cap in `sparse_attn_token_cap`; the stored KV still
  grows with context, but the per-query read does not. The indexer state is a
  separate per-token cost (`indexer_bytes_per_token`). Include only additional
  resident bytes here. Set this to zero if you already counted them in KV.
  The estimate assumes capped indexer reads. If the indexer scans the full
  context, model that traffic separately. The fixed `state_gb` is per stream.

## 2. Prefill is a compute problem

```python
flops_per_token(L) = 2 * active_linear_params
                   + 2 * full_attn_layers * n_heads * head_dim * min(L, sparse_cap or L)
                   + extra (linear attention, MoE routing, vision encoder)
prefill_tokens_per_second(L) = mfu * peak_flops / flops_per_token(L)
```

- `active_linear_params` counts the routed experts for one token (top-k / n of
  expert params), plus shared experts, router, embeddings that participate.
- The attention term grows linearly in `L` for dense attention, which is why
  256K prefill is far more expensive per token than 32K on the same model. With
  sparse attention it stops growing once `L` passes the cap.
- The attention term uses `n_heads`, not `n_kv_heads`. The cache is small on GQA;
  the compute is not.
- FP8/INT8 tensor cores double the peak only for the GEMMs that use them. The
  attention part usually stays BF16/FP16.

**MoE prefill reality.** At a chunk of 2K tokens across 256 experts with top-8, an
expert sees ~64 rows on average and many see almost none. GEMM efficiency drops
to 15-35% of peak. This, not the roofline, is usually the largest gap between the
ceiling and reality. Grouping, padding to a few row buckets and reusing decoded
weights are the levers.

## 3. Capacity is a subtraction

```
usable_bytes = memory_cap
             - weight_bytes
             - always_resident_tables (a large N-gram embedding table, for example)
             - runtime_overhead (CUDA context, graphs, workspace, 1.5-3 GiB typical)
             - state_bytes (hybrid models, all slots)
             - draft_bytes (if speculating)
max_streams  = usable_bytes / (kv_bytes_per_token * required_context)
```

For a KV pool shared across lengths, use total token capacity, not streams:
`max_tokens = usable_bytes / kv_bytes_per_token`. Then a soak test proves the
scheduler really admits N at full length. Engines frequently fail this because
of block rounding, per-request overhead or state slots.

On unified memory, subtract driver residency that cgroups cannot see. `mem.sh` and
`mem.ps1` handle the common cases.

## 4. Startup and TTFT have floors

```
startup_floor = weight_bytes / disk_or_page_cache_speed + allocation + graph capture
ttft_floor    = tokenise + queue + one forward pass (weight read at that context) + first sample
```

- Persisted JIT, autotune and graph caches routinely take startup from minutes to
  under a minute. If they are not persisted, that is the first lever, always.
- Short-prompt TTFT is dominated by scheduling, tokenisation, chat template
  rendering and sampler overhead before kernels matter. Profile the whole path.
- A warm prefix cache removes almost all prefill. A fast second turn is a cache
  hit, not a faster kernel, so report cold and warm separately.

### Speculative memory reservation

A depth sweep predicts traffic. It cannot tell how much additional memory a
drafter keeps resident. Capacity defaults to the target alone. For a separate
drafter set `--draft-reserve-gib` for incremental weights and fixed workspace,
and set `draft_kv_bytes_per_token` in the model JSON for incremental cache
storage per retained target token. For a fixed-size draft window, reserve its
peak over the requested streams in the fixed budget instead. Count shared
weights once. Re-run with the drafter off, then verify both peaks at load.

## 5. Worked example: a sparse-attention hybrid MoE on one H100-class card

Planning figures, not a measurement. The point is where the terms go, and which
ones dominate.

Model shape: 40 layers. 30 are Gated DeltaNet, which keep a fixed-size recurrent
state and no KV. 10 are Qwen Sparse Attention, which keep KV and read a capped
set of blocks per query. 256 routed experts, top-8, plus one shared expert.

| Component | Value |
|---|---:|
| KV layers | 10 (not 40) |
| KV heads per layer | 2, head dim 256 |
| KV at FP8 (1 byte) | 10 x 2 x 2 x 256 = 10,240 B/token |
| Tokens read per query | capped at 2,048, whatever the stored context |
| Always-resident table | about 20 GB of N-gram embedding, not read in full per step |

Consequences that a naive formula gets wrong:

- **Capacity.** At 256K context one stream stores 10,240 x 262,144 = 2.5 GiB of
  KV plus 0.5 GiB of indexer storage. Twelve streams need 36 GiB. The table and the weights come off the top
  first, so the usable pool is what remains after both.
- **Decode bandwidth.** Per token you read the routed experts, the dense parts
  and the LM head, plus KV for at most 2,048 tokens per stream and the fixed
  GDN state. Context length barely moves the decode ceiling, which is the whole
  point of sparse attention.
- **Prefill.** The attention term stops growing once the prompt passes the cap.
  The linear (GEMM) term still dominates, so prefill is compute bound and MoE
  row efficiency is the gap to chase.
- **Speculation.** A co-trained MTP head is in the checkpoint. At c1 it pays; at
  high concurrency the draft cost is charged per stream and can lose. The
  ceiling script shows both rows so the crossover is visible before you run it.

On a 12 GB consumer card this checkpoint plus its table does not fit at all.
`ceiling.py` reports that as "weights exceed the cap" rather than inventing a
capacity. That is the correct answer, and it is worth having before a download.

## 6. Worked arithmetic: MLA model, FP8, 8 devices

Illustrative only, with round numbers, to show where the terms go.

- 61 layers, 128 heads, head_dim 128, MLA rank 512 + rope 64, FP8 KV (1 byte).
- KV per token = 61 x (512 + 64) = 35,136 B, about 35 KB. A naive
  `2 x 128 x 128` per layer would say 2 MB per token, roughly 60x too high.
- 262,144 tokens per stream = 8.58 GiB. Eight streams use 68.63 GiB.
- Weights at FP8: total params / 1e9 GB. At 671B that is 671 GB, which does not
  fit 8 x 80 GB after KV and runtime. At FP4 (roughly 0.55 bytes per weight
  including scales) it is about 370 GB and does.
- Decode: active params 37B at FP4 is about 20 GB read per token. At 3.2 TB/s
  effective HBM per device with expert parallelism spreading the read, the
  bandwidth bound is in the low hundreds of tok/s for one stream. If a measured
  result lands in that range, the model is confirmed and the remaining gap is
  kernel efficiency, not configuration.

If your arithmetic puts a target out of reach, say so before spending a day on
configs.

## 7. Reporting ceilings

- Give the number, the efficiency assumption and the measurement it came from.
- Give a range when efficiency is uncertain, and say which end you used.
- Mark estimates as estimates. `probe.py` writes `source: measured|estimated`
  next to every hardware number.
- Recompute after any change that moves bytes per token (quantisation, KV dtype,
  context, draft pruning). A stale ceiling is worse than none.
