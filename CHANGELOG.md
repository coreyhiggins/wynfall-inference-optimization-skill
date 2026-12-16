# Changelog

## 2.6.0 - 2026-12-16

- Require an equivalence reference by default. Compare exact visible answers
  and report which cases changed. Capture hashes without storing raw answers.
- Accept custom greedy panels with optional expected answers. Reject changed
  prompts, generation settings, wrong answers and unfinished responses.
- Document how to verify actual prompt reuse when a recurrent model cannot
  rewind to an earlier prefix.

## 2.5.0 - 2026-12-16

- Select a specific accelerator for bandwidth and compute estimates. Preserve
  mixed inventories, label ROCm correctly and keep FP16 separate from BF16.
  Multi-device inventories now require an explicit `ceiling.py --device INDEX`.
- Replay independent arrival schedules. Analyze repeated offered loads offline
  with `capacity.py`, checking tail latency, goodput, client delay and drain.
  Track time to visible text and the longest pause per response. Both can be
  gated separately. Old ledgers remain readable for comparisons. Capacity
  needs fresh runs.
- Add a device and profiler guide with consumer, workstation, data center and
  shared-memory experiments. Cover multi-turn load replay and MoE caching.
- Publish from the standalone Wynfall repository at the existing URL. Keep
  the original history, MIT notices and v2.4.0 downloads.

## 2.4.0 - 2026-12-15

- Bring the installer, Python toolkit and tuning guides to the public fork.
  Support 13 harnesses including Wynfall Desktop and Code. Public bootstraps
  require no GitHub credentials. Preserve edited native installs on update.
- Add workload-specific experiments, native runner guidance and a dated
  research review with links to lab results and engine release notes.
- Replay sanitized prompt panels. Track first visible output independently
  of reasoning, include client queue delay and drain in load tests, and
  calculate speculative acceptance from counter deltas per draft round.
- Compare each control independently, require six runs per label, include
  goodput and tail latency, reject incomplete or flagged evidence, and report
  medians for named pairs. Start fresh ledgers for schema 3.
- Correct bandwidth units, tied embeddings, model efficiency overrides and
  per-stream state in capacity estimates. Account for indexer storage and
  optional draft weight and cache reservations.
- Verify model identity, actual context usage and visible answers. Use
  [the upgrade guide](docs/UPGRADING.md) for older installs and ledgers.

Earlier versions below describe the toolkit before this public port.

## 2.3.0 - 2026-12-11

### Added

- **Host profiles** (`references/host-profiles.md`): a machine-readable profile
  for accelerators, interconnect, memory, runtime, workload and policy, with
  GH200-class unified Hopper and Forge-class multi-GPU archetypes. Recipes move
  by re-probing and re-baselining, never by copying numbers.
- **Decision gates** (`references/decision-gates.md`) and **`recommend.py`**:
  quantified cards covering speed, intelligence, context, cost and risk, with
  every number labelled measured, predicted, published or unknown. Material
  lossy, fork, kernel, spend and restart choices stop for the user's decision.
- **Fork route** (`references/forks-and-kernels.md`): when a fork is justified,
  what to patch first, a `FORK.md` template, patch discipline, upstream-first
  order, carry-cost and abandon conditions.
- **Playbooks 13-16**: GH200-class, Forge-class, speed/intelligence/context
  trade-off review, and fork/kernel review.
- **Dec 10-11 engine facts**: vLLM `single_forward` diffusion speculation and
  unified-memory caps, SGLang fail-fast speculation settings, TensorRT-LLM rc
  risks, llama.cpp service mode, ExLlamaV3 1.7.2, TTFT/TTFO and accepted-length
  conventions.
- **Optimisation ledger** (`references/optimisation-ledger.md`): name the
  currency every technique spends, classify the workload before tuning,
  roofline-first diagnosis, quantise in risk order, batch to the knee, cache
  tier by fetch-versus-recompute, and queue-depth alerting. Distilled from
  https://learn-inference.com/ and rewritten for this skill; its illustrative
  numbers are not copied as expected values.

### Changed

- The skill now optimises speed, intelligence and context together. A faster
  config that loses task quality, retrieval or served context is a trade
  requiring a decision card, not a silent win.
- Version and date stamps updated to 2.3.0 / 2026-12-11.

## 2.2.0 - 2026-12-10

### Added

- **`llamabench.py`**: wraps `llama-bench` JSON into a ledger row with the exact
  flags, build, model file size and a hash of the first 64 MiB. Compares GGUF
  files, quants, offload splits and KV cache types without pretending to be a
  server benchmark. Every row prints a warning that it is a kernel-path number.
- **Last-30-days refresh** (`docs/MODELS-DEC-2026.md`): Qwen4-35B-A3B on
  2026-12-04 got 1,035 Hacker News points; community reports put NVFP4 + DFlash2
  at 438 tok/s and FP8 + DFlash2 at 359 tok/s on an RTX 6000 Max-Q 96 GB. Both
  are single-machine community claims, labelled as such. Also recorded: a
  from-scratch C engine running Qwen4-35B at 20 tok/s on a phone NPU, a 1,500
  tok/s hosted Qwen4 API with an open TTFT bench, and a vLLM run getting
  101 tok/s from Inkling 2 Mini on one GB10. None of these replace a measurement
  on your machine.
- **Measured local sweep through the wrapper** (RTX 4070 Ti, llama.cpp build
  13077, Inkling-2-Mini Q2_K_XL): full offload + FlashAttention on 937.4 tok/s
  prefill and 78.4 tok/s decode; FlashAttention off 539.9 / 65.9; partial offload
  (`-ngl 30`) 411.3 / 10.0. These supersede the quick runs recorded in 2.1.0.

### Fixed

- `llamabench.py` parses the build 13077 JSON schema (`avg_ts`, `n_prompt`,
  `n_gen`, `samples_ts`) instead of the older markdown table fields.

## 2.1.0 - 2026-12-08

### Added

- **Own identity.** The skill folder, frontmatter name and installed directory are
  now `wynfall-inference-opt`. The installer migrates a 2.0.0 install in place and
  removes the legacy folder, unlinking a junction rather than deleting the folder
  behind it.
- **`model_inspect.py --gguf`**: reads one local GGUF file (metadata, tensor types,
  exact bytes from tensor offsets) and produces the same model JSON as the
  safetensors path, including quantization and the full-attention layer count from
  `full_attention_interval`.
- **Sparse attention in `ceiling.py`**: `sparse_attn_token_cap` caps the tokens a
  query reads, `indexer_bytes_per_token` charges indexer state per token, and
  `extra_resident_gb` holds always-resident tables such as a large N-gram embedding.
- **Qwen4 coverage** in `docs/MODELS-DEC-2026.md`: the open 35B-A3B shape (GDN plus
  QSA, 10 KV layers, 2,048-token budget, native MTP), which engines support it and
  which do not, and what is still unverified as of 2026-12-08.
- **December 2026 engine facts**: vLLM 0.35.0, SGLang 1.0.0, TensorRT-LLM 1.3.0,
  ExLlamaV3 1.7.1, llama.cpp b13082, MLX-LM 0.32.2, LMDeploy 0.18.0, Ollama
  0.40.21. DFlash/DSpark-class drafters, NVFP4 KV, SGLang's unified memory pool,
  and the rule that speculation is a low-concurrency optimisation.
- **Measured local sweep** (RTX 4070 Ti, llama.cpp build 13077): full offload with
  FlashAttention 937.4 tok/s prefill and 78.4 tok/s decode; partial offload
  411.3 tok/s prefill and 10.0 tok/s decode; FlashAttention off 539.9 tok/s prefill.

### Changed

- Copied numbers from other machines removed from `levers.md`, `methodology.md`,
  `gotchas.md`, `engines.md` and `ceilings.md`. Lessons stay; figures now come from
  a dated measurement on a named box or a labelled published result.
- The worked ceiling example is now a sparse-attention hybrid MoE, which is the
  shape that breaks the naive formulas.
- `doctor` reports legacy manifest rows and asks for an `update`.

### Fixed

- GGUF array metadata: the element type precedes the count in the file. Reading the
  count first desynchronised the header.
- `ceiling.py` capacity output no longer crashes when weights exceed the cap.

## 2.0.0 - 2026-11-30

A rebuild of the skill around a wider hardware, model, engine and harness
surface. The method is the same: ceiling first, one change at a time, controls on
both sides, gates before publishing.

### Added

- **Cross-platform installer** for Claude Code, Codex CLI, OpenCode, Wynfall
  Desktop and Code, Cursor, Copilot CLI, Gemini CLI, Windsurf, Cline, Roo Code,
  Continue.dev and Aider.
  User or project scope, manifest-based update and uninstall, `doctor` and
  `list`, dry run.
- **`probe.py`**: measures copy bandwidth and BF16 GEMM, detects NVIDIA, AMD,
  Intel, Apple and CPU, reports power source, and marks every value as measured
  or estimated.
- **`model_inspect.py`**: reads local or Hub safetensors headers and config to
  produce exact component bytes, active parameters and KV bytes per token,
  including MLA and hybrid attention.
- **`server_probe.py`**: discovers engine, version, quantisation, context,
  parallelism, speculative settings and Prometheus series from a live endpoint.
- **Feasibility verdicts** in `ceiling.py`: a target is checked against the
  practical ceiling and reported with the arithmetic.
- **`gate.py`**: load, chat, reasoning, tools, structured output, context at
  50/85/100%, greedy equivalence, concurrent soak, speed floor, plus a secret
  scan.
- **`compare.py`**: bootstrap median ratio with a 95% confidence interval and a
  per-metric regression table.
- **`report.py`**: ledger to Markdown or HTML, with deltas, cost per million
  tokens and trust notes.
- **`queue.ps1` and `mem.ps1`**: Windows-native serialized queue and memory
  probe, with a real file lock.
- **References**: `engines.md`, `hardware.md`, `quantization.md`, `serving.md`,
  `playbooks.md`, and a dated `docs/METHODS-2026-11.md` survey with sources.
- **Bench additions**: workload panels (chat, code, agent, rag, batch, json,
  longdoc), open-loop goodput with Poisson arrivals, TTFT/TPOT/latency
  percentiles, power sampling, Prometheus snapshots, output hashes and a
  `TOKENS_EST` flag when usage stats are missing.

### Changed

- Ceiling arithmetic now covers MLA latent KV, hybrid attention layers and the
  per-stream KV read at concurrency. The v1 formula over-counted MLA KV by 10-60x.
- Prefill ceiling adds an attention term linear in context.
- Decode ceiling applies a bandwidth efficiency factor and reports the practical
  number, not only the theoretical one.
- `bench.py` accepts a list for `concurrency`, a `workload`, `slo` and
  `memory.pid`.
- `mem.sh` gained `--pid` and cgroup v2 support.
- `queue.sh` gained a detached mode and a portable lock fallback.
- The report rules require a named harness per number, and separate cold and warm
  prefill.
- Acceptance now requires a statistical win on the target metric, not merely
  "not worse".

### Fixed

- Speculative acceptance is no longer inferred from a single request.
- A missing usage block is flagged instead of silently under-counting tokens.
- A run on battery is refused by default rather than reported as comparable.
- Unsupported capabilities in `gate.py` are `skip`, never `pass`.

### Inherited

The method, the original prose and the first versions of `bench.py`,
`ceiling.py`, `queue.sh` and `mem.sh` come from
[inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill)
by Sybil Solutions contributors, MIT licensed. See `NOTICE`.
