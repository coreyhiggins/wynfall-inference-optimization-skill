# Decision gates and the grill

The skill should not silently trade intelligence for speed, context for
throughput, or a stable upstream engine for a fork. When a fork in the road is
material, stop and grill the user with numbers.

This is not a courtesy pause. It is how the agent avoids spending hours
optimising the wrong objective.

## When to stop and ask

Stop and present a decision card when any of these is true:

- The best speed option loses measurable intelligence, tool reliability or
  long-context retrieval.
- The best quality option gives up a large amount of speed, context or
  concurrency.
- The next step is a fork, kernel patch, quantisation change, vendor runtime
  change or engine change.
- The next step will spend significant time, money, GPU-hours or user downtime.
- Two objectives conflict and the brief did not rank them.
- The predicted gain is inside noise, but the cost or risk is not.
- The target itself may be above the ceiling.

Do not stop for reversible L1-L3 config experiments inside the agreed quality
and memory policy. Do not ask what the machine or server can tell you. Probe
first, grill second.

## The decision card

One card, short enough to answer from a phone:

```text
Decision needed: Qwen4 KV cache dtype

Context
- Host: GH200-class, 96 GiB unified Hopper memory
- Workload: coding agent, 32K-128K prompts, prefix reuse high
- Current: BF16 KV, 18 tok/s decode, needle 12/12, tool pass 20/20

Options
A. Keep BF16 KV (recommended)
   Speed: baseline
   Intelligence: baseline
   Context: 4 concurrent 128K streams
   Risk: lowest; no quality change

B. FP8 KV
   Speed: predicted +8-18% decode, to be measured
   Intelligence: must pass needles + task panel; expected small loss is UNKNOWN
   Context: about 2x KV capacity before soak
   Risk: medium; quality gate decides

C. NVFP4 KV
   Speed: predicted +15-30% where kernels exist
   Intelligence: highest risk on models not trained for it
   Context: about 3-4x KV capacity before soak
   Risk: high; only with full gates

Recommendation: B, because it doubles capacity while keeping the quality risk
inside a gate we can measure in one run.

Reply A, B or C, or tell me the priority I got wrong.
```

Every number must be labelled one of:

- **measured** on this host, in this session;
- **predicted** from the ceiling model, with the assumption stated;
- **published** result from a named source, with model, engine and hardware;
- **unknown**, when nobody has measured it.

Never present a predicted or published number as if it were measured here.

## What to quantify

For every material option, state the effect on all three axes:

| Axis | Minimum evidence |
|---|---|
| **Speed** | decode tok/s, prefill tok/s, TTFT/TPOT percentiles, goodput at the stated SLO |
| **Intelligence** | task-panel pass rate, tool round-trip, structured-output validity, reasoning answer, equivalence or KL where lossless is claimed |
| **Context** | usable context length actually served, concurrent full-length streams proven by soak, retrieval accuracy at depth |
| **Cost** | GPU-hours, wall-clock time, downtime, memory headroom, energy per token where relevant |

A speed-only answer is incomplete when the option touches quantisation, KV
dtype, context length, speculation or sampling.

## The grill questions

Ask the smallest set that changes the plan. In priority order:

1. **Priority:** speed, intelligence, context, concurrency or cost first?
2. **Quality floor:** what task result must not regress, and by how much?
3. **Context floor:** what prompt length and concurrency must survive?
4. **Loss budget:** are labelled lossy trades allowed (int8 prefill, FP8/NVFP4
   KV, lower-bit weights), and which are off limits?
5. **Change appetite:** config only, engine swap, fork/patch, or kernel work?
6. **Budget:** how much time, downtime and GPU-hours may this spend?
7. **Rollback:** what is the known-good config and how fast must we return to it?

If the user has already answered one in the brief, do not ask again. Restate the
assumption in the card.

## How to phrase the ask

- Lead with the recommendation.
- Give the predicted gain as a range, not a point estimate.
- Say what will be measured to prove it.
- Say what happens if the gate fails.
- End with one clear reply format.

Bad: "Should I try FP8 KV?"

Good: "Recommend FP8 KV. Predicted +8-18% decode and about 2x KV capacity.
Quality is unknown until the needle and tool gates run. If either drops, we
revert to BF16 KV. Reply YES, NO, or only-if-quality-holds."

## After the answer

Record the decision and its reason in `PLAN.md`. A decision without a reason
will be re-litigated next session.

When the user is unreachable and the work is reversible, safe and inside the
brief, proceed with the recommended option and say so in the next report. When
the step is a fork, a lossy trade outside policy, a spend, or a restart of a
populated service, wait.
