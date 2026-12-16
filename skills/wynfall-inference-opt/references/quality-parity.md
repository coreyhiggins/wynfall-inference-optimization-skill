# Test speed without hiding a quality change

Start with the exact deployment artifact, tokenizer, template, context limit,
sampling settings, tool schema and task evaluator. Save the build revision
and a full model digest in the private run record. A serving alias alone
cannot identify the deployed weights. Freeze a held-out set before tuning.

## Check answers independently of speed

Use a UTF-8 JSON list. Each case requires a distinct prompt. Include an
`expected` string when the exact answer is known. Omit it for tasks checked
by a separate evaluator. The following is a format example.

```json
[
  {"prompt": "Return only the decimal result of 17 times 23.", "expected": "391"},
  {"prompt": "Return the word cobweb in uppercase. No punctuation.", "expected": "COBWEB"},
  {"prompt": "In two sentences, explain why a cache miss can make a request slower."}
]
```

From the skill directory, use an authorized test endpoint, a unique reference
path and separate report paths. Run the first command before switching servers.

```sh
python3 scripts/gate.py --config base.json --context 8192 --parity-panel cases.json --parity-tokens 256 --write-baseline ref.json --out base-gates.json
python3 scripts/gate.py --config trial.json --context 8192 --parity-panel cases.json --parity-tokens 256 --baseline-file ref.json --out trial-gates.json
```

- The reference stores the served model ID, a fingerprint of the panel and
  request settings, and SHA-256 digests of the exact visible answers. It
  preserves whitespace. The report can contain response excerpts from other
  gates. Keep all run files local. Use sanitized inputs.
- A reference run is a capture. Only a successful comparison sets
  `parity_verified`. The gate lists one-based changed case numbers. Missing
  references fail by default. An explicitly skipped gate provides no evidence
  for that capability. Historical normalized hashes cannot verify exact parity.
- Repeat the control to check its stability. If two greedy controls differ,
  inspect runtime nondeterminism, template and batch composition. Report the
  disagreement. Never adjust expected answers just to pass the candidate.
- The three built-in prompts are a smoke test. Add real retrieval, instruction,
  code and formatting cases. Use separate execution tests for code and tools.
  A matching wrong answer is still wrong. For stochastic workloads, repeat
  across seeds and compare task scores against a predeclared tolerance.
- Compare time to a correct completion, generated token counts and finish
  reasons. Reject truncation and failed task checks. Keep the previous
  configuration when the speed delta is inside the variation between controls.

## A cache hit must save work

An engine may recognize a common token prefix but lack a compatible recurrent
state at the divergence point. Check evaluated tokens and restore time, even
when a log says that most input tokens matched.

1. Serialize the exact stable system text, reference material and chat boundary.
   End before the first variable user token. Verify that tokenization at the
   boundary stays identical when the question changes.
2. Compare no cache, a cache from an entire earlier turn, and a snapshot built
   only from the common prefix. Where supported, restore each snapshot read-only.
   Keep model, template, KV precision, context and sampling fixed. Isolate
   requests by tenant. Never put real session caches in a repository.
3. Alternate different questions. Interleave each candidate between two
   controls and count actual prompt tokens evaluated. Record cache build cost,
   restore time, memory, time to first visible text and total completion time.
   Test a changed prefix, an eviction and a cold start. Check for stale answers.
4. Count the cost to build the snapshot. If each reuse saves S seconds after
   restore, the first profitable reuse count is floor(build seconds / S) + 1
   when S is positive. Measure the actual hit mix and storage overhead.
   Report prompt acceleration and end-to-end latency separately. Decode speed
   needs its own test.
