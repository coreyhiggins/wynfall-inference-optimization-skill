# Quantisation: choosing a format and judging the trade

Quantisation is the highest-leverage lever on a bandwidth-bound model and the
easiest way to ship something subtly broken. Decide the format from the hardware,
then prove the quality cost with a task panel, not with perplexity alone.

## Approximate bytes per weight

Use the checkpoint's real tensor sizes when you have them (`model_inspect.py`
does this). The ratios below are for planning only.

| Format | Bytes per weight | Native on | Notes |
|---|---:|---|---|
| BF16 / FP16 | 2.0 | everything | reference quality |
| FP8 E4M3 | 1.0 | Hopper, Ada, Blackwell, MI300+ | weights, activations, KV; safest production default |
| INT8 W8A8 | 1.0 | Ampere+, many accelerators | needs calibration or SmoothQuant-style scaling |
| NVFP4 | ~0.55 | Blackwell | block scaling, native tensor cores, best FP4 accuracy on NVIDIA |
| MXFP4 | ~0.53 | Blackwell, some others | native for models trained with it; requantising is not equivalent |
| AWQ / GPTQ 4-bit | ~0.55 | most GPUs | strong at 4-bit group 128, needs calibration data |
| EXL3 3.0 bpw | ~0.40 | NVIDIA (ExLlamaV3) | mixed precision by sensitivity, excellent VRAM efficiency |
| EXL3 4.0 bpw | ~0.52 | NVIDIA (ExLlamaV3) | usually the quality/size sweet spot on 24 GiB |
| GGUF Q4_K_M | ~0.59 | llama.cpp, CPU, Metal, Vulkan | compatibility default |
| GGUF Q5_K_M | ~0.71 | as above | small quality gain over Q4 at 20% more bytes |
| GGUF Q6_K | ~0.82 | as above | close to lossless for most models |
| GGUF Q8_0 | ~1.06 | as above | near-lossless, useful as a reference |
| MLX 4-bit | ~0.55 | Apple | affine group quantisation, MLX-specific |
| MLX 6-bit | ~0.75 | Apple | often better than 4-bit for small models |
| MLX 8-bit | ~1.0 | Apple | near-lossless |

Always add scales, zeros and alignment overhead. A "4-bit" checkpoint is rarely
exactly half of BF16.

## Choosing a format

```
Is the hardware bandwidth bound on decode?          -> lower bytes wins, if native kernels exist
Does the card have native FP8?                      -> FP8 first, it is the safest lossy step
Blackwell and NVFP4 kernels are available?          -> try NVFP4 weights, then KV
Ampere or older, no FP8?                            -> INT4 (AWQ/GPTQ/EXL3) beats FP8
Apple?                                              -> MLX 4/6/8-bit
CPU or mixed backends?                              -> GGUF K-quant
Need lossless?                                      -> BF16/FP16, or Q8/FP8 with a quality gate
```

Rules that hold across stacks:

- **Quantise the bulk, protect the sensitive parts.** Attention projections,
  embeddings and the LM head are more sensitive than bulk MoE experts. EXL3 and
  modern AWQ pipelines already do this; hand-rolled scripts often do not.
- **Do not quantise the LM head to 4-bit just because it is large.** It is read
  every step and it is accuracy critical. 6-bit or 8-bit is often the right call.
- **Activation outliers are the real problem at 4-bit.** Rotation-based methods
  (Hadamard, QuaRot, SpinQuant style) plus per-row scales make W4A4 usable. Plain
  min-max W4A4 usually is not.
- **Calibration data matters more than the algorithm name.** Use data that looks
  like the workload: code for a coding model, chat for a chat model, long
  documents if you serve long context. 128-512 samples is typical, more is not
  always better.
- **Match the kernel to the format.** A quantised checkpoint served by a fallback
  kernel can be slower than BF16. Check the engine log for the selected GEMM and
  attention kernels.

## KV cache quantisation

Separate decision from weight quantisation, with a separate risk.

| KV dtype | Bytes per element | Effect |
|---|---:|---|
| FP16 / BF16 | 2.0 | reference |
| FP8 E4M3 / E5M2 | 1.0 | usually small quality cost, halves capacity pressure |
| INT8 per-token/per-channel | 1.0 | similar, needs scales |
| Q8_0 GGUF | ~1.06 | near-lossless, sometimes slower |
| Q4/Q6 GGUF | 0.5-0.75 | visible quality cost on long context |

- Halving KV bytes does not always halve attention time. Some kernels lose 30-50%
  throughput at FP8 and need block dequantisation plus an LSE merge to recover.
- Accuracy damage concentrates in long-context retrieval and exact copying.
  Gate with a needle test at depth and a copy task, not a short chat.
- On hybrid models KV quantisation can be a net loss if it slows every step.
  Measure step time, not just memory.

## Quality gates for a quantised model

Do these in order, and stop at the first failure:

1. **Load and generate.** No NaNs, no `!!!` token streams, no repeated single
   tokens. A broken dequant often shows as garbage within 20 tokens.
2. **Exact copy.** Ask the model to repeat a 200-token random string. Quantised
   attention often fails here first.
3. **Greedy equivalence vs BF16.** Compare the first 32 tokens on 20 prompts.
   Different kernels legitimately diverge; logit gaps under ~0.02 nats at the
   divergence point are numerics, not a bug.
4. **Task panel.** At least 20 prompts covering instruction following, code,
   reasoning, tool calling and long-context retrieval. Score pass/fail, not
   vibes.
5. **Perplexity or NLL** on a held-out set, as a secondary signal. A 1-2% NLL
   increase with no task regression is usually acceptable; a 0.2% increase with a
   broken tool call is not.
6. **Long context.** Needle at 50%, 85% and 100% of the served window.

Record the panel, the scoring rule and the baseline outputs with the result. A
quality claim without a panel is not a claim.

## Traps

- **Tied embeddings.** Quantising the input embedding and reusing it as the LM
  head can double the damage. Check the config.
- **Expert imbalance.** With top-k routing, a few experts are read constantly.
  Quantising those at the same bitrate as cold experts is a false economy. EXL3
  handles this by sensitivity; manual pipelines do not.
- **Group size.** 128 is standard for 4-bit. Smaller groups improve quality and
  cost bytes and kernel time. Measure both.
- **Perplexity lies about tools.** A model can keep its NLL and lose structured
  output or tool-call syntax. Gate the behaviour you actually serve.
- **Quantisation and speculation interact.** A lower-bit draft model is cheaper,
  but a weaker draft accepts less. Measure accepted length, not draft size.
- **"Lossless" in a model card usually means "small NLL delta".** Treat any
  quantisation as lossy until your own panel says otherwise, and label it.
