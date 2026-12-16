#!/usr/bin/env python3
"""Statistical comparison of ledger runs.

  python3 compare.py --ledger ledger.jsonl --candidate cand --controls ctl-a,ctl-b
  python3 compare.py --ledger ledger.jsonl --candidate cand --baseline ctl-a --json

Reports, for every metric present in both the candidate and the controls:
  median ratio, bootstrap 95% confidence interval, percent change, and a verdict.

Verdicts:
  WIN        the interval is entirely above 1.0 (or below, for lower-is-better)
  NOISE      the interval includes 1.0
  REGRESSION the interval is entirely on the wrong side

A candidate is only acceptable if it WINS its target metric and does not
regress by more than --max-regression on any gated metric.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import random
import statistics
import sys

LOWER_IS_BETTER = (
    "ttft",
    "ttfo",
    "max_gap",
    "startup",
    "mem_peak",
    "power",
    "latency",
    "tpot",
    "itl",
    "queue",
)
LOAD_METRICS = (
    "ttfo_p50_ms", "ttfo_p95_ms", "ttfo_p99_ms",
    "max_gap_p50_ms", "max_gap_p95_ms", "max_gap_p99_ms",
    "goodput_rps", "success_rate", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
    "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms", "tpot_p50_ms", "tpot_p95_ms", "tpot_p99_ms",
)
MIN_RUNS = 6


def profile(row):
    load = row.get("open_loop") or {}
    micro = row.get("config") if row.get("kind") == "llama-bench" else {}
    return json.dumps([
        row.get("schema"), row.get("kind"), row.get("workload"), row.get("request_profile"),
        load.get("request_rate"), load.get("duration_s"), load.get("slo"),
        [micro.get(k) for k in ("prompt", "gen", "depth")],
    ], sort_keys=True)


def is_lower_better(metric):
    return any(token in metric for token in LOWER_IS_BETTER)


def load(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not row.get("name"):
                    raise ValueError("missing run name")
                load_data = row.get("open_loop") or {}
                if not isinstance(load_data, dict):
                    raise ValueError("expected an open_loop object")
                if "arrival_seed" in load_data and type(load_data["arrival_seed"]) is not int:
                    raise ValueError("expected an integer arrival_seed")
                for key, value in load_data.items():
                    if key.startswith(("max_gap_", "ttfo_")):
                        prefix = key.split("_p")[0]
                        if load_data.get(prefix + "_samples") != load_data.get("requests") or value is None:
                            continue
                    if key in LOAD_METRICS:
                        row["open_loop." + key] = value
                rows.append(row)
            except (ValueError, AttributeError) as err:
                sys.exit(f"{path}:{line_no}: invalid ledger row: {err}")
    return rows


def numeric(rows, key):
    out = []
    for r in rows:
        v = r.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out.append(float(v))
    return out


def metric_keys(rows):
    return sorted({
        k for r in rows for k in r
        if k in ("c1_decode", "startup_s", "ttft_short_ms", "ttfo_p50_ms", "mem_peak_gib", "prefill_max", "prefill_min")
        or (k.startswith("c") and k.endswith("_aggregate"))
        or (k.startswith("prefill_") and k[8:].isdigit())
        or (k.startswith("open_loop.") and k[10:] in LOAD_METRICS)
    })


def bootstrap_ratio(a, b, n=10000, seed=7):
    """Median(a)/median(b) with a percentile bootstrap interval."""
    if not a or not b:
        return None
    mb0 = statistics.median(b)
    if mb0 == 0:
        return None
    rng = random.Random(seed)
    point = statistics.median(a) / mb0
    ratios = []
    for _ in range(n):
        sa = [a[rng.randrange(len(a))] for _ in range(len(a))]
        sb = [b[rng.randrange(len(b))] for _ in range(len(b))]
        mb = statistics.median(sb)
        if mb:
            ratios.append(statistics.median(sa) / mb)
    if not ratios:
        return {"ratio": point, "low": None, "high": None}
    ratios.sort()
    lo = ratios[int(0.025 * (len(ratios) - 1))]
    hi = ratios[int(0.975 * (len(ratios) - 1))]
    return {"ratio": point, "low": lo, "high": hi}


def verdict(ci, lower_better):
    if not ci or ci["low"] is None:
        return "NO DATA"
    lo, hi = ci["low"], ci["high"]
    if lower_better:
        if hi < 1.0:
            return "WIN"
        if lo > 1.0:
            return "REGRESSION"
    else:
        if lo > 1.0:
            return "WIN"
        if hi < 1.0:
            return "REGRESSION"
    return "NOISE"


def compare(
    ledger, candidate, controls, json_out=False, max_regression=0.03, targets=None
):
    rows = load(ledger)
    if not rows:
        sys.exit(f"ledger {ledger} is empty")
    cand_rows = [r for r in rows if r.get("name") == candidate]
    if not cand_rows:
        names = sorted({r.get("name") for r in rows})
        sys.exit(f"candidate {candidate!r} not found. Runs: {names}")
    if not 0 <= max_regression <= 1:
        sys.exit("max regression must be a fraction from 0 to 1")
    selected = [r for r in rows if r.get("name") in [candidate, *controls]]
    errors = []
    if candidate in controls:
        errors.append("candidate cannot be a control")
    if any(r.get("ok") is False or r.get("flags") or r.get("error") for r in selected):
        errors.append("failed or flagged run in selection")
    if len({profile(r) for r in selected}) != 1:
        errors.append("mixed schema, workload, request profile, load or SLO")
    metrics = metric_keys(selected)
    required = set(targets or [k for k in metrics if k == "c1_decode" or k.endswith("_aggregate")])
    if not required:
        errors.append("no target metrics")
    for key in sorted(required.difference(metrics)):
        errors.append(f"missing or unsupported target: {key}")

    def schedules(group):
        return Counter((r.get("open_loop") or {}).get("arrival_seed") for r in group)

    results = []
    for control in dict.fromkeys(controls):
        control_rows = [r for r in selected if r["name"] == control]
        if min(len(cand_rows), len(control_rows)) < MIN_RUNS:
            errors.append(f"{candidate} vs {control}: need {MIN_RUNS} independent runs each")
            continue
        if schedules(cand_rows) != schedules(control_rows) and any(
                "arrival_seed" in (r.get("open_loop") or {}) for r in cand_rows + control_rows):
            errors.append(f"{control}: unmatched arrival schedules")
        for key in metrics:
            a = numeric(cand_rows, key)
            b = numeric(control_rows, key)
            if len(a) != len(cand_rows) or len(b) != len(control_rows):
                errors.append(f"{control}: incomplete metric {key}")
                continue
            lower = is_lower_better(key)
            ci = bootstrap_ratio(a, b)
            if not ci:
                if key in required or any(a):
                    errors.append(f"{control}: undefined ratio for {key}")
                continue
            change = (ci["ratio"] - 1) * 100
            signed = -change if lower else change
            results.append(
                {
                    "control": control,
                    "metric": key,
                    "direction": "lower" if lower else "higher",
                    "candidate_median": round(statistics.median(a), 3),
                    "control_median": round(statistics.median(b), 3),
                    "ratio": round(ci["ratio"], 4),
                    "ci_low": round(ci["low"], 4) if ci["low"] is not None else None,
                    "ci_high": round(ci["high"], 4) if ci["high"] is not None else None,
                    "change_pct": round(change, 1),
                    "improvement_pct": round(signed, 1),
                    "n_candidate": len(a),
                    "n_control": len(b),
                    "verdict": verdict(ci, lower),
                }
            )
    target = [r for r in results if r["metric"] in required]
    regressions = [
        r
        for r in results
        if r["improvement_pct"] < -max_regression * 100
    ]
    wins = [r for r in results if r["verdict"] == "WIN"]
    ok = not errors and bool(target) and all(r["verdict"] == "WIN" for r in target) and not regressions
    summary = {
        "candidate": candidate,
        "controls": controls,
        "target_metrics": sorted(required),
        "errors": errors,
        "wins": len(wins),
        "regressions": len(regressions),
        "accept": ok,
        "max_regression_allowed": max_regression,
        "results": results,
    }

    if json_out:
        print(json.dumps(summary, indent=2))
        return summary

    print(f"candidate {candidate}  vs controls {', '.join(controls)}")
    print(
        f"{'metric':<24}{'candidate':>11}{'control':>10}{'ratio':>8}{'95% CI':>18}{'change':>9}  verdict"
    )
    for problem in errors:
        print("Cannot accept:", problem)
    for r in results:
        ci = (
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
            if r["ci_low"] is not None
            else "n/a"
        )
        print(
            f"{r['control']} {r['metric']:<24}{r['candidate_median']:>11.2f}{r['control_median']:>10.2f}"
            f"{r['ratio']:>8.3f}{ci:>18}{r['change_pct']:>8.1f}%  {r['verdict']}"
        )
    print()
    if regressions:
        print("Regressions beyond the allowed band:")
        for r in regressions:
            print(f"  {r['metric']}: {r['change_pct']:+.1f}%")
    print(
        "ACCEPT" if ok else "REJECT or investigate",
        "- target metrics must win and nothing may regress beyond the band",
    )
    return summary


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ledger", default="ledger.jsonl")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--controls", help="comma separated names")
    ap.add_argument("--baseline", help="single control name")
    ap.add_argument("--max-regression", type=float, default=0.03)
    ap.add_argument("--target", help="comma separated metrics that must win")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    controls = [
        c.strip()
        for c in (args.controls or args.baseline or "").split(",")
        if c.strip()
    ]
    if not controls:
        sys.exit("give --controls a,b or --baseline name")
    targets = [t.strip() for t in args.target.split(",")] if args.target else None
    summary = compare(
        args.ledger, args.candidate, controls, args.json, args.max_regression, targets
    )
    sys.exit(0 if summary["accept"] else 2)


if __name__ == "__main__":
    main()
