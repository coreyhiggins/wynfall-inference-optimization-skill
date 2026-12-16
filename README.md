# Wynfall Inference Optimization

Find the fastest configuration that still passes your workload. This agent skill and benchmark toolkit measures how long users wait, how much traffic a server can sustain, and what happens to quality and context as you tune it.

[Install](#install) · [First benchmark](#first-benchmark) · [Workload guide](skills/wynfall-inference-opt/references/workload-guide.md) · [December research](skills/wynfall-inference-opt/references/research-2026-12-15.md) · [Changelog](CHANGELOG.md)

| Your goal | Start here | What to measure |
|---|---|---|
| Faster chat | [Hardware and memory](skills/wynfall-inference-opt/references/hardware.md) | First visible answer, sustained decode, peak memory |
| More concurrent users | [Serving](skills/wynfall-inference-opt/references/serving.md) | Requests per second meeting both latency limits at peak load |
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
python3 skills/wynfall-inference-opt/scripts/gate.py --config candidate.json --context 32768 --soak 4 --out gates.json
```

Scale these examples to the approved budget. For capacity, sweep rates and compare `open_loop.goodput_rps` at matched loads. For solo speed target `c1_decode`. The comparison rejects missing targets, failed runs, incompatible request profiles and regressions beyond the configured band. Exit 2 means investigate. A win still needs task evaluation, memory verification and a sustained soak. [How to interpret the results](skills/wynfall-inference-opt/references/workload-guide.md#read-the-bundled-results).

## Coverage and limits

The guides cover dense and mixture-of-experts transformers, MLA, hybrid and sparse attention, multimodal inputs, local and distributed serving. They include NVIDIA, AMD, Intel, Apple silicon, CPU, unified memory and multi-node trade-offs. Engine notes cover vLLM, SGLang, TensorRT-LLM, llama.cpp, MLX, ExLlamaV3/TabbyAPI, LMDeploy, MLC and Ollama. Verify support on the installed build.

- [Scripts](skills/wynfall-inference-opt/scripts) include host and server probes, safetensors and GGUF inspection, a `llama-bench` wrapper, streaming benchmarks, acceptance checks, comparison and reporting.
- [Native runner guidance](skills/wynfall-inference-opt/references/workload-guide.md#when-chat-tokens-are-the-wrong-unit) covers embeddings, rerankers, speech, diffusion, classifiers and TPU workloads. These need their own runners and quality metrics.
- [Research through Dec 15, 2026](skills/wynfall-inference-opt/references/research-2026-12-15.md) links release notes, lab results and papers to experiments. Earlier snapshots cover [methods](docs/METHODS-2026-11.md) and [models](docs/MODELS-DEC-2026.md).

## Verify a checkout

```sh
node --test tests/install.test.mjs
python3 tests/test_scripts.py
```

Tests use temporary install roots, generated checkpoints and a loopback mock server. Measure hardware performance on the target host.

## License

[MIT](LICENSE). Based on [inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) by Sybil Solutions contributors. See [NOTICE](NOTICE) for attribution.
