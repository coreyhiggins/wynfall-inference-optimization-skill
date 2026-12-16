# Prompt: run an inference hill-climb

Paste the block below as the task for an agent with shell access on the machine
that serves the model. Fill in the `<...>` fields and delete lines that do not
apply.

If your harness loads skills, you can paste only the Target section and say "use
the wynfall-inference-opt skill".

---

You are optimising the serving performance of a local LLM on this machine. Use
the `wynfall-inference-opt` skill. If your harness does not load skills, read
`skills/wynfall-inference-opt/SKILL.md` now, and read its `references/` files
when the skill points to them. Follow its ground rules exactly.

## Target

- **Model:** `<name / repo @ revision>`, quantisation `<EXL3 4bpw / GGUF Q4_K_M / AWQ / FP8 / NVFP4 / MLX 4-bit>`
- **Engine:** `<vLLM / SGLang / TensorRT-LLM / llama.cpp / TabbyAPI / MLX / LMDeploy>`
- **Current launch:** `<command, or "the server on http://127.0.0.1:8000">`
- **Hardware:** `<GPU(s), memory size, unified or discrete, interconnect>`
- **Workload:** `<chat / coding agent / RAG / batch / structured output / multimodal>`
- **Objectives and directions, in priority order:** `<c1 decode, cN aggregate, prefill at 4K/32K/256K, TTFT p95, goodput, cost per 1M tokens>`
- **Hard constraints:**
  - memory cap `<e.g. 46 GiB for the whole stack>`;
  - context `<e.g. 262,144 tokens>` that must stay stable;
  - concurrency `<N>` users at full context;
  - quality `<lossless only | labelled lossy trades allowed, e.g. int8 prefill>`;
  - deadline `<e.g. 4 hours>`.
- **Stretch goal:** `<e.g. "100 tok/s c1">`. Check it against the ceiling and say
  plainly if it is above the physics.

## How to run the work

Choose the runner and quality metric from `references/workload-guide.md`.
Verify newer release notes using `references/research-2026-12-15.md`.
Resolve the scripts from the installed skill directory. Write results to a
separate experiment directory. Stay within the authorized test budget.

1. **Set up and measure.**
   - Create the experiment directory: `PLAN.md`, `THEORY.md`, `configs/`,
     `ledger.jsonl`, `best-config.json`, `brief.json`.
   - `python3 scripts/probe.py --out hardware.json`
   - `python3 scripts/server_probe.py --base-url <url> --out server.json`
   - `python3 scripts/model_inspect.py --hf <repo> --out model.json`
   - `python3 scripts/ceiling.py model.json hardware.json --brief brief.json`
   - Write the ceilings into `THEORY.md`, then run the baseline with
     `scripts/bench.py run configs/base.json`.
2. **Loop.**
   - Pick the lever with the largest expected gain, using the ladder in
     `SKILL.md` and the evidence in `references/levers.md`.
   - Make exactly one change in a new config, derived from the current best.
   - Repeat `scripts/queue.sh before cand after` six times with distinct control names.
     Confirm the server really changes. Use a fresh ledger per traffic shape.
   - Decide with `scripts/compare.py`. Accept only a statistical win that
     regresses nothing in the gated set.
   - Log the numbers and the reason in `PLAN.md`, including failures. Never
     rerun a rejected experiment without a new reason.
3. **Gate every new best.**
   - `python3 scripts/gate.py --config configs/best.json --context <ctx> --soak <N> --out gates.json`
   - Long-context needles at 50%, 85% and 100%.
   - Greedy equivalence if the change claims to be lossless.
   - A concurrent full-length soak if the KV pool is sized for N users.
4. **Safety, always.**
   - One GPU job at a time.
   - AC power and a fixed performance profile.
   - Memory watchdog on, cap enforced.
   - Drain before stopping a server. Never force-kill mid-batch.
   - Detach long queues so they survive a restart.
5. **Credentials.** If a sudo password or token is needed, ask once through the
   harness's secret mechanism. Never print it, commit it, or put its path in a
   published artifact.
6. **Cadence.** If told "don't stop", keep looping. At a plateau, write a STATUS
   section and move to profiling and kernel work. Otherwise hand back.
7. **Afterwards.** Restore the best server on its usual port unless the user
   asked for the GPU to be freed. Restore any power profile you changed.

## How to report

Start with this table, every time:

| Metric | Baseline | Now | Ceiling | How measured |
|---|---:|---:|---:|---|
| c1 decode tok/s | | | | median of N, thinking on/off, fixed panel |
| cN aggregate tok/s | | | | wall clock, N streams |
| Prefill 4K / 32K / long | | | | cold unique prompt, prompt_tokens / TTFT |
| TTFT p50 / p95 | | | | closed or open loop, say which |
| KV capacity | | | | tokens, and N x context proven by soak |
| Startup | | | | launch to healthy, cold and warm |
| Peak memory | | | | driver residency + anon, vs cap |
| Cost per 1M tokens | | | | GPU $/h divided by throughput |

Then:

- **What got the gains**, one line each, with the measured effect.
- **What limits further gains**, with evidence: profile numbers, accepted length
  by depth, percentage of ceiling.
- **Known limitations**, for example decode stalls during a long prefill.
- **System state you changed**: power profile, containers, ports, uncommitted
  code, branches that must not be deleted.
- **What you did not verify.**

Rules: medians not best runs, label single runs, name the harness behind every
number, never publish a cache-hit prefill as prefill.

## When the user says "take it down" or "free the GPU"

1. Abort and drain requests.
2. Stop the server with a timeout.
3. Confirm no model process remains and the GPU is idle.
4. Stop any loop.
5. Mention any power profile or setting still changed.
