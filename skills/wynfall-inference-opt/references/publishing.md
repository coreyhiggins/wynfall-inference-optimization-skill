# Qualifying and publishing a tuned recipe

A tuned config is only useful if someone else can rebuild it and get the same
result. The order below is deliberate: land the code, pin it, build it clean,
gate it, prove it matches, then publish.

## 1. Land the code

- Commit kernel and engine-plugin changes to a branch of a repository. A
  published build must fetch a pinned commit, never a local patch or a dirty
  tree.
- Put data files the config needs (draft vocabularies, calibration sets, configs)
  in the recipe source and copy them into the image.
- Include the benchmark inputs: the prompt panel, the needle document generator
  seed, and the tool schema.
- For a fork, include `FORK.md`: problem, hypothesis, scope, upstream check,
  gates, carry cost, abandon condition and rollback.

## 2. Pin and build cleanly

Pin everything:

- the base image by digest;
- the engine and kernel source by commit;
- every fork patch by commit, with the upstream base commit stated;
- Python packages by version (fail the build if `pip freeze` differs);
- weights by repository revision;
- CUDA/ROCm/oneAPI runtime and driver.

Build from a clean checkout of the exact recipe commit and keep the build log.
Build every library with the same flags you benchmarked. Never load two builds of
the same op library in one process.

## 3. Write the launch exactly as benchmarked

- Copy the environment and arguments from the best config, then diff them
  mechanically. Change nothing "while you're there".
- Make advertised numbers true. If a registry derives KV capacity as
  `ctx x seqs (+ margin)`, set the engine's pool to that value and note any
  difference from what you soak-tested.
- Include the exact environment variables that matter (`VLLM_CACHE_ROOT`,
  `PYTORCH_CUDA_ALLOC_CONF`, `NCCL_*`, `TORCHINDUCTOR_COMPILE_THREADS`).

## 4. Acceptance gates

Run all of them on the clean build. `gate.py` automates the first eight.

1. **Load**: server healthy, `/v1/models` lists the model.
2. **Chat**: a short answer with a `stop` finish reason.
3. **Reasoning**: thinking separated from content, with the correct answer.
4. **Tools**: a full round trip. The model calls the tool, receives the result,
   and quotes a code from it.
5. **Structured**: JSON parses and matches the schema.
6. **Context**: a needle at about 85% of the window, answered exactly.
7. **Equivalence**: greedy output hash equal to baseline, if lossless is claimed.
8. **Speed**: single-user decode over the first 30 s after the first token, no
   output cap, counted with the server tokenizer, above a floor.
9. **Soak**: N concurrent full-length requests, all succeed, peak memory under
   the cap, if the recipe advertises N users at full context.
10. **Vision**, if the model has it.
11. **Intelligence panel**, for any quantisation, KV, speculation, sampling or
    kernel change: fixed task panel, tool reliability, structured validity and
    retrieval at depth, compared with baseline.

Gate the same config more than once if acceptance ramps up (some draft methods
warm up). Never publish a "validated" result from a single wave. Record peak
memory as driver residency plus anonymous memory on unified-memory devices.

## 5. Prove the published build equals the best

Run the harness back to back on the clean build and the hill-climb best image,
against interleaved controls. They should match within noise. If they do not,
find the difference before publishing: a cache dir, an env var, a dependency
version, a different kernel selection.

## 6. Publish

- Branch from the current main. Squash-merged repositories do not contain your
  old branch history.
- Keep any branch that holds a pinned build commit alive. Deleting it breaks
  reproducibility unless the commit is also reachable from main or a PR ref.
- Commit the evidence bundle:
  - the gate run JSON;
  - the rendered launch command and its hash;
  - build and server logs;
  - memory samples;
  - the vision and tool responses;
  - the experiment log (`PLAN.md`, `THEORY.md`, ledger).
- Grep the bundle for secrets, credential-file paths, tokens, personal emails and
  home-directory usernames before pushing. `gate.py --scan-secrets` does a basic
  pass, but read it yourself.
- State in the README which numbers come from the gates and which from the
  hill-climb harness, and how each was measured.
- For a fork, publish the patch diff or a link to it, the upstream base commit,
  the rebase cadence and the abandon condition. Report upstream and forked
  numbers side by side from the same measurement session.

## 7. Results card or poster (optional)

- Use medians, not best runs, and show honest `was X -> now Y (+Z%)` deltas.
- Label cold vs warm, and single runs vs medians.
- If you have a house template, change only the values. Render headless:

```bash
chromium --headless=new --force-device-scale-factor=2 \
  --window-size=1024,574 --screenshot=out.png file://$PWD/card.html
```

## 8. What not to publish

- A number from a machine you no longer control.
- A config that only works with an unpinned local patch.
- A "lossless" claim without an equivalence run.
- A throughput number measured with a client that was the bottleneck.
- Anything containing a token, a private hostname or a home directory path.
