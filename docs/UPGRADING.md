# Upgrade to 2.6.0

Equivalence now requires a reference by default. Capture one on the original
server with `--write-baseline reference.json` and replay it with `--baseline-file
reference.json`. Baseline files hold digests and the model ID. Historical
`--baseline-hash` values retain the older normalized comparison only. See
[quality checks](../skills/wynfall-inference-opt/references/quality-parity.md).

The public package keeps the skill ID `wynfall-inference-opt`. It reads the same
installer manifest as previous managed versions. GitHub supplies the package
each time you use npx. A local checkout runs its own checked-out version.

## Managed installs

```sh
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill list
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill update --dry-run
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill update
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill doctor
```

Run from the project root for a project installed outside your home directory.
A dry run previews destinations. The actual update checks paths and local edits.
Keep a backup of customizations. An edited native skill is skipped and remains
recorded for the next attempt. After saving your changes you can replace a
single copy with `install --harness claude --force`, substituting the right ID
and adding `--project` when appropriate. Avoid forcing an update across all
locations to repair one copy.

The installer replaces a recorded, unchanged `inference-optimisation` folder
when migrating a 2.0 install. It leaves manual copies, modified legacy folders
and legacy links for review. In Wynfall, review the changed folder in Settings
> Skills before using it.

## Manual copies and the original public fork

Run `install` once for each desired scope. A manual copy has no manifest.

```sh
npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --harness claude,wynfall
```

Confirm the new skill loads, then move the old `inference-optimisation` folder
outside the harness scan root. Keep any edits and experiment files. Update
scripts that referenced `skills/inference-optimisation` to use
`skills/wynfall-inference-opt`.

## Benchmark compatibility

The repository is now standalone at the same URL. Existing Git remotes and
managed installations can keep their paths. On a multi-GPU machine, regenerate
the inventory and select an observation with `ceiling.py --device INDEX`.
The index is the position in `accelerators`. Check the name and memory budget.

For load sweeps, create a fresh ledger with distinct `--arrival-seed` values
and one unchanged config. The [capacity guide](../skills/wynfall-inference-opt/references/capacity.md)
explains new fields and optional visibility limits. Use `ttft_ms`, `tpot_ms`,
`ttfo_ms` and `max_gap_ms` for load SLOs. The CLI rejects unknown keys to
prevent accidental runs without the intended limits.

Keep old ledgers for historical reports. Start a fresh ledger for new trials.
Schema 3 records the request profile, first visible output and open-loop
measurements including client delay and drain time. Old and new throughput
numbers may differ even on the same host.

- Use a distinct name for each control. Collect six independent runs per
  name before using `compare.py`. The `--reps` setting controls samples
  *within* each run.
- For RAG or long documents, provide `prompts_file` relative to the config.
  Each string should include the source text and question.
- Set the exact served model ID for `gate.py`. Check actual prompt counts.
  Retrieval at a short length cannot establish full-window capacity.
- Recompute model fit for each device and rerun the quality gates. Run
  foreground examples separately before measuring an existing server.
