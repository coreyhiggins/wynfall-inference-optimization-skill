# Wynfall Inference Optimization

**A performance engineering skill for coding agents.** Find out why a model is slow, test the smallest change that could fix it, and keep the result only if quality, context and latency still hold.

[Install](#install) · [First benchmark](#first-benchmark) · [GPU field guide](skills/wynfall-inference-opt/references/hardware.md) · [Capacity tests](#how-much-traffic-can-i-serve) · [Research](skills/wynfall-inference-opt/references/research-2026-12-15.md) · [Releases](https://github.com/coreyhiggins/wynfall-inference-optimization-skill/releases)

> My model fits on one GPU. Why does splitting it across two make chat slower? Compare the split with two replicas at the same traffic and answer quality.

Wynfall gives your agent a way to investigate that question. It inventories the machine, estimates what fits, measures the running server and compares repeated trials. You get the evidence for each change and a way back to the baseline.

| Your goal | Start here | What to measure |
|---|---|---|
| Faster chat | [Hardware and memory](skills/wynfall-inference-opt/references/hardware.md) | First visible answer, sustained decode, peak memory |
| More concurrent users | [Load sweep](skills/wynfall-inference-opt/references/capacity.md) | Requests per second meeting your latency limits at peak load |
| Faster coding agents | [Workload guide](skills/wynfall-inference-opt/references/workload-guide.md) | Correct tool turns per minute, cold and cached sessions |
| A model that fits | [Capacity math](skills/wynfall-inference-opt/references/ceilings.md) | Per-device headroom and simultaneous retrieval near the context limit |
| A better engine or quant | [Engines](skills/wynfall-inference-opt/references/engines.md) · [Quantization](skills/wynfall-inference-opt/references/quantization.md) | Time per correct task, actual kernel, precision and cost |
| A custom kernel | [Fork and kernel review](skills/wynfall-inference-opt/references/forks-and-kernels.md) | Profiled bottleneck, numerical agreement, clean rebuild and rollback |

## Install

Use Node.js 18+ with npm and Git. The installer runs directly from this public GitHub repository. No account or inference server is required.

```sh
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --harness wynfall
```

For **Wynfall Desktop and Code**, open **Settings > Skills**, review `wynfall-inference-opt` and approve the folder. Review it again when its contents change. The installer honors `WYNFALL_HOME`. Project skills also require a trusted workspace.

```sh
# Preview the user-level destinations
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --all --dry-run

# Choose clients or install to all 11 user-level destinations
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --harness claude,codex,opencode,wynfall
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --all

# Run from the project root for project-only clients
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --project --harness continue,aider
```

| Integration | Harness IDs |
|---|---|
| Full skill folder | `wynfall`, `claude`, `codex`, `agents`, `opencode`, `cursor`, `copilot`, `gemini` |
| Rule pointing to the installed skill | `windsurf`, `cline`, `roo` |
| Project rule only | `continue`, `aider` |

[All 13 install paths and client instructions](docs/HARNESSES.md). Start Aider with `aider --read CONVENTIONS.md`. Rule files point at a local copy. Review paths before committing project rules.

### Update, verify or remove

```sh
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill update
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill doctor
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill list
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill where
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill uninstall
```

`update` and `uninstall` act on recorded locations. Check `list` first. Local edits to native skills are kept unless you specify `--force`. Back up edits before forcing a replacement. If you copied `inference-optimisation` manually, follow the [upgrade guide](docs/UPGRADING.md).

<details>
<summary>Install from a checkout, Bash, PowerShell or a manual copy</summary>

```sh
git clone https://github.com/coreyhiggins/wynfall-inference-optimization-skill.git
cd wynfall-inference-optimization-skill
node bin/install.mjs install --harness wynfall
```

For a repeatable install, check out a reviewed commit first. To update a checkout on main, pull with `git pull --ff-only` and run `node bin/install.mjs update`. The [Bash](install.sh) and [PowerShell](install.ps1) bootstraps fetch a fresh copy into a temporary folder.

```sh
bash install.sh install --harness claude
bash install.sh update
```

```powershell
.\install.ps1 -InstallArgs @("install", "--harness", "wynfall")
.\install.ps1 -InstallArgs @("update")
```

Without Node, copy the entire [skill folder](skills/wynfall-inference-opt) to a native skill directory. Manual copies are self-managed. Any agent with file access can follow [PROMPT.md](PROMPT.md).

</details>

## Ask your agent

> Use wynfall-inference-opt to find the highest sustainable request rate for four coding sessions at 32K context. Keep p95 first token under 1 s and p95 time per output token under 50 ms. Preserve tool accuracy. Start with a read-only inventory and show me the cheapest test of your bottleneck diagnosis.

The [skill](skills/wynfall-inference-opt/SKILL.md) estimates a performance ceiling, changes one thing at a time, compares against repeated controls and checks quality. The report covers the limiting resource, rejected trials, rollback steps and anything still unverified.

## First benchmark

From a checkout, use Python 3.9+ with the standard library. On Windows use `py -3` or your Python executable in place of `python3`. This offline example uses illustrative hardware and model inputs. It does no inference.

```sh
python3 skills/wynfall-inference-opt/scripts/ceiling.py skills/wynfall-inference-opt/examples/ceiling-qwen4-35b-a3b-h100.json --cap-gib 80
```

For an authorized test server, copy the [small example](skills/wynfall-inference-opt/examples/config-existing-server.json) to `base.json`. Set `model` to the served ID and `base_url` to the server root without `/v1`. Check context and request limits. Use a fresh experiment directory, adjusting the script paths as needed.

```sh
python3 skills/wynfall-inference-opt/scripts/server_probe.py --base-url http://127.0.0.1:8000 --out server.json
python3 skills/wynfall-inference-opt/scripts/bench.py run base.json --reps 6
python3 skills/wynfall-inference-opt/scripts/bench.py show
```

The probe reads metadata. The benchmark sends requests and appends to `ledger.jsonl`. It expects an unauthenticated, streaming OpenAI-compatible chat endpoint with token usage. Use a trusted local endpoint. Review configs before running them. Some examples launch or stop a dedicated server. `manual_start` lists a foreground command to run separately.

### Compare two configurations

1. Pick one traffic profile. To use your own single-turn inputs, add `"prompts_file": "panel.json"` to both configs. Put a JSON array of sanitized strings beside each config. Include source documents for RAG.
2. Create `candidate.json` with one real server change. Check the active backend each time. Changing a label cannot reconfigure a running server.
3. Start a fresh ledger. Repeat the three runs below at least six times, switching the active server as needed. Each run has several internal samples. The comparison uses independent **runs**.

```sh
python3 skills/wynfall-inference-opt/scripts/bench.py run base.json --label before --request-rate 2 --duration 60
python3 skills/wynfall-inference-opt/scripts/bench.py run candidate.json --label trial --request-rate 2 --duration 60
python3 skills/wynfall-inference-opt/scripts/bench.py run base.json --label after --request-rate 2 --duration 60
```

```sh
python3 skills/wynfall-inference-opt/scripts/compare.py --candidate trial --controls before,after --target open_loop.ttft_p95_ms
python3 skills/wynfall-inference-opt/scripts/report.py --baseline before --candidate trial --out REPORT.md
```

### Did the answers change?

Capture a reference while the original server is running. After switching to the candidate, replay the same prompts. Substitute the context and concurrency your workload needs.

```sh
python3 skills/wynfall-inference-opt/scripts/gate.py --config base.json --context 32768 --write-baseline reference.json --out control.json
python3 skills/wynfall-inference-opt/scripts/gate.py --config candidate.json --context 32768 --baseline-file reference.json --soak 4 --out gates.json
```

Check `parity_verified` in the candidate report. The [quality guide](skills/wynfall-inference-opt/references/quality-parity.md) shows how to bring your own exact-answer panel, test prefix caching and distinguish a faster response from a shorter or incorrect one.

Scale these examples to the approved budget. For capacity, sweep rates and compare `open_loop.goodput_rps` at matched loads. For solo speed target `c1_decode`. The comparison rejects missing targets, failed runs, incompatible request profiles and regressions beyond the configured band. Exit 2 means investigate. A win still needs task evaluation, memory verification and a sustained soak. [How to interpret the results](skills/wynfall-inference-opt/references/workload-guide.md#read-the-bundled-results).

## How much traffic can I serve?

Suppose every run at 2 and 4 requests/s stays within the latency budget, but 8 misses it. **4 requests/s passed. Test 6 next.** This example illustrates the decision. Your hardware and traffic determine the numbers.

Follow the [sweep guide](skills/wynfall-inference-opt/references/capacity.md) to collect runs. Freeze one config, use different `--arrival-seed` values for repeats and reuse that set at each rate. Analyze the complete ledger offline.

```sh
python3 skills/wynfall-inference-opt/scripts/capacity.py --ledger ledger.jsonl --label sweep --rates 2,4,8
```

The result includes actual arrivals, useful requests per second, worst per-run tail latency, client delay and time to finish outstanding work. Missing rates, an overloaded client or a pass above a miss make the sweep inconclusive. Confirm any candidate with sustained traffic and a task-quality check.

**Fast tokens can still feel slow.** For chat, [set limits on visible output and pauses](skills/wynfall-inference-opt/references/capacity.md#visible-output-and-pauses). The benchmark distinguishes the first reasoning token from the first visible text and measures the longest gap between visible chunks in each response.

## Which GPU is the bottleneck?

```sh
python3 skills/wynfall-inference-opt/scripts/probe.py --no-bench --out inventory.json
```

Start here for a read-only inventory. Follow the [GPU field guide](skills/wynfall-inference-opt/references/hardware.md) to measure a selected device, check memory headroom and isolate compute, memory, transfer or queuing time. On mixed machines `ceiling.py --device INDEX` uses one observation at a time. Leave unknowns blank until you can measure them.

## Coverage and limits

The guides cover dense and mixture-of-experts transformers, MLA, hybrid and sparse attention, multimodal inputs, local and distributed serving. They include NVIDIA, AMD, Intel, Apple silicon, CPU, unified memory and multi-node trade-offs. Engine notes cover vLLM, SGLang, TensorRT-LLM, llama.cpp, MLX, ExLlamaV3/TabbyAPI, LMDeploy, MLC and Ollama. Verify support on the installed build.

- [Scripts](skills/wynfall-inference-opt/scripts) include host and server probes, safetensors and GGUF inspection, a `llama-bench` wrapper, streaming benchmarks, acceptance checks, comparison and reporting.
- [Native runner guidance](skills/wynfall-inference-opt/references/workload-guide.md#when-chat-tokens-are-the-wrong-unit) covers embeddings, rerankers, speech, diffusion, classifiers and TPU workloads. These need their own runners and quality metrics.
- [Research through Dec 16, 2026](skills/wynfall-inference-opt/references/research-2026-12-15.md) turns release notes, lab results and arXiv papers into experiments. Earlier snapshots cover [methods](docs/METHODS-2026-11.md) and [models](docs/MODELS-DEC-2026.md).

## Verify a checkout

```sh
node --test tests/install.test.mjs
python3 tests/test_scripts.py
```

Tests use temporary install roots, generated checkpoints and a loopback mock server. Measure hardware performance on the target host.

## Maintainer and license

Maintained by [Corey Higgins](https://github.com/coreyhiggins) at Wynfall Studios. [MIT license](LICENSE) · [Attribution](NOTICE)
