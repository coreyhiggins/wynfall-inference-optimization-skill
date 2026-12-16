# Forking an engine, responsibly

Sometimes the best setup for a host and model does not exist upstream. A
scheduler assumption, a missing kernel path, an attention backend that will not
engage, or a quantised format with no fast kernel can cap speed well below the
ceiling. That is when a fork earns its keep.

A fork is a maintenance commitment, not a one-off patch. Treat it that way.

## When a fork is justified

All of these should be true:

1. **The gap is real.** The best config is still materially below its practical
   ceiling, and the binding limit is profiled, not guessed.
2. **Config is exhausted.** The ladder has been climbed to the relevant level and
   three consecutive levers landed inside noise, or a needed capability does not
   exist upstream at all.
3. **The target is narrow.** The patch serves this host, model or workload. A
   general-purpose engine rewrite is a product, not an optimisation session.
4. **The gain is worth the carry cost.** Estimate the gain, the build/test time,
   and the rebase cost per upstream release. If rebase cost exceeds the gain
   within a few releases, do not fork.
5. **Rollback exists.** The upstream build stays runnable and the previous best
   config still works without the patch.

If any condition fails, stay on upstream and report the opportunity instead.

## What is worth forking

Good targets, roughly in order of increasing commitment:

| Target | Why it pays | Typical blast radius |
|---|---|---|
| Scheduler / admission policy | latency tails, prefix-aware routing, goodput under SLO | one engine, testable with the harness |
| Attention backend selection or fallback fix | a kernel that never engages can cost 2-10x prefill | one backend, shape-specific |
| Quantized GEMV/GEMM kernel | the remaining ceiling gap on bandwidth-bound decode | one kernel, row-count sensitive |
| MoE grouped GEMM / expert routing | prefill and decode both suffer from padding and imbalance | hot path, needs bit-exact tests |
| KV cache layout / block size / offload tier | capacity and concurrency limits | touches scheduler assumptions |
| Sampling / structured-output fast path | CPU sampler or grammar overhead at c1 | small, if isolated |
| Draft-head vocabulary pruning | draft read cost dominates speculation | small and often upstreamable |
| Speculative verify path | verify using the prefill kernel instead of decode-style attention | medium, high payoff when present |

Bad targets: reformatting, renaming, wholesale rewrites, speculative
abstractions for a later need, and patches applied before profiling.

## The fork plan

Write this before editing engine code. Put it in `FORK.md` in the experiment
directory.

```markdown
# Fork plan: <engine> for <host> + <model>

## Problem
- Measured symptom:
- Ceiling and current percentage:
- Profile evidence (kernel/stage that dominates):

## Hypothesis
- Root cause:
- Smallest change that addresses it:
- Expected effect (range, and how it will be measured):

## Scope
- Files / kernels touched:
- Explicitly not touched:
- Upstream first? (issue/PR checked: yes/no, link)

## Gates
- Correctness: bit-exact or tolerance test at every served row count
- Quality: task panel, tools, structured output, needles
- Speed: interleaved A/B against the unpatched build
- Equivalence: clean build vs hill-climb build within noise

## Carry cost
- Rebase cadence:
- Owner:
- Abandon condition:

## Rollback
- Upstream image/commit:
- Previous best config:
- Time to restore:
```

## Patch discipline

- **Patch one thing.** A fork with five unrelated changes cannot be rebased,
  bisected or trusted.
- **Keep the patch small enough to upstream.** If it cannot be described in a
  PR, it is probably too big for this session.
- **Test at every served shape.** Row counts, batch sizes, context lengths and
  dtypes. A kernel that is faster at M=1 and wrong at M=7 is a regression
  waiting for production.
- **Compare against tolerances, not vibes.** Bit-exact where the math allows;
  otherwise a stated tolerance plus a logits/KL check.
- **Interleave the A/B.** Patched vs upstream, patched vs upstream. A fork win
  claimed from one run is not a win.
- **Gate intelligence harder than usual.** Numerical changes can trade quality
  for speed invisibly until a task panel runs.
- **Label the build.** Config and image names carry the patch tag, for example
  `@fork-attn-fix1`, so results are never confused with upstream.

## Upstream first

Before forking, check whether the fix already exists, is in progress, or is a
known limitation with a workaround. Prefer, in order:

1. a flag or config that already solves it;
2. an upstream nightly or PR build, pinned;
3. a plugin or out-of-tree patch the engine supports;
4. a minimal fork with a filed or filed-ready upstream PR.

A fork that duplicates an upstream fix ages badly and costs rebase time for
nothing.

## When to abandon the fork

- Upstream lands the fix.
- The gain shrinks below the rebase cost.
- Correctness testing keeps finding shape-dependent errors.
- The patch needs a second and third patch to stay correct.

Abandoning is a good outcome. Record the measurements, keep the upstream build
running, and move the remaining gap into the opportunity list.

## Publishing a forked recipe

Follow `publishing.md`, plus:

- pin the upstream base commit and every patch commit;
- keep the branch that holds the pinned patch alive;
- publish the diff or a link to it, not only a container image;
- state the rebase cadence and the abandon condition;
- report upstream and forked numbers side by side, measured the same day.
