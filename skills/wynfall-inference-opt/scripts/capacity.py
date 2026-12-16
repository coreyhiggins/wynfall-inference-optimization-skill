#!/usr/bin/env python3
"""Bracket offered load from repeated bench.py runs. Offline, no server access.

python3 capacity.py --label trial --rates 2,4,8 --ledger ledger.jsonl
"""

import argparse
import json
import math
from statistics import median

from compare import load


def number(value, field, zero=False):
    if (type(value) not in (float, int) or not math.isfinite(value)
            or value < 0 or (not zero and value == 0)):
        raise ValueError(f"invalid or missing {field}")
    return value


def group(rows, rates):
    groups = {rate: [] for rate in sorted(rates)}
    profiles = set()
    for row in rows:
        data = row.get("open_loop")
        if (row.get("schema") != 3 or not isinstance(data, dict)
                or not all(row.get(k) for k in ("config_profile", "request_profile", "workload", "model", "base_url"))):
            raise ValueError("need complete schema 3 open-loop runs for this label")
        rate = number(data.get("request_rate"), "request_rate")
        if rate not in groups:
            raise ValueError(f"unexpected rate {rate}, specify the entire sweep")
        if not isinstance(data.get("slo"), dict):
            raise ValueError("missing SLO")
        if set(data["slo"]) - {"ttft_ms", "tpot_ms", "ttfo_ms", "max_gap_ms"}:
            raise ValueError("unsupported SLO")
        for key in set(data["slo"]) | {"ttft_ms", "tpot_ms"}:
            number(data["slo"].get(key), key)
        duration = number(data.get("duration_s"), "duration_s")
        profiles.add(json.dumps([row[k] for k in ("config_profile", "request_profile", "workload",
                                                  "model", "base_url", "config", "tags")]
                                + [duration, data["slo"]], sort_keys=True))
        groups[rate].append(row)
    if len(profiles) != 1:
        raise ValueError("no runs or mixed config, workload, requests, endpoint, duration or SLO")
    return groups


def evaluate(rate, rows, args):
    invalid, misses = set(), set()
    seeds, goodput, loads, drains = [], [], [], []
    tails = {k: [] for k in ("ttft", "tpot", "ttfo", "max_gap", "client_delay")}
    for row in rows:
        data = row["open_loop"]
        seed = data.get("arrival_seed")
        if type(seed) is not int:
            raise ValueError("missing integer arrival_seed, rerun with --arrival-seed")
        seeds.append(seed)
        flags = row.get("flags")
        if not isinstance(flags, list) or any(not isinstance(f, str) for f in flags):
            raise ValueError("missing or invalid flags")
        if row.get("error") or set(flags) - {"SLO_MISS"} or (
                row.get("ok") is not True and flags != ["SLO_MISS"]):
            invalid.update(flags or ["failed run"])
        if "SLO_MISS" in flags:
            misses.add("joint SLO")
        count, good = data.get("requests"), data.get("good_requests")
        if type(count) is not int or type(good) is not int or not 0 <= good <= count:
            raise ValueError("invalid request counts")
        if count < args.min_requests:
            invalid.add("too few requests")
        duration = data["duration_s"]
        elapsed = number(data.get("elapsed_s"), "elapsed_s")
        if elapsed < duration - 0.0001:
            invalid.add("short window")
        loads.append(count / duration)
        if abs(count / duration / rate - 1) > args.rate_tolerance:
            invalid.add("offered load outside tolerance")
        goodput.append(good / elapsed)
        if good < count * args.min_success:
            misses.add("joint SLO")
        drains.append(max(0, elapsed / duration - 1))
        if drains[-1] > args.max_drain + 1e-9:
            misses.add("slow drain")
        for key, series in tails.items():
            if key in ("ttfo", "max_gap"):
                if key + "_ms" not in data["slo"]:
                    continue
                if data.get(key + "_samples") != count:
                    invalid.add(f"incomplete {key} samples")
            field = f"{key}_p{95 if key == 'client_delay' else args.tail}_ms"
            if not count or (data.get(field) is None and invalid):
                invalid.add(f"missing {field}")
                continue
            series.append(number(data.get(field), field, zero=True))
            if key == "client_delay":
                if series[-1] > args.max_delay_ms:
                    invalid.add("client delay")
            elif series[-1] > data["slo"][key + "_ms"]:
                misses.add(key)
    if len(set(seeds)) < args.min_runs or len(set(seeds)) != len(seeds):
        invalid.add("need distinct arrival seeds for every repeat")
    return {
        "rate": rate, "runs": len(rows), "seeds": sorted(seeds),
        "status": "invalid" if invalid else "miss" if misses else "pass",
        "reasons": sorted(invalid | misses),
        "actual_rps": [round(min(loads), 3), round(max(loads), 3)] if loads else None,
        "median_goodput_rps": round(median(goodput), 4) if goodput else None,
        **{f"worst_{key}_ms": max(values, default=None)
           for key, values in tails.items() if key != "client_delay" and values},
        "worst_client_delay_p95_ms": max(tails["client_delay"], default=None),
        "max_drain_fraction": round(max(drains), 4) if drains else None,
    }


def analyze(rows, args):
    groups = group(rows, args.rates)
    points = [evaluate(rate, runs, args) for rate, runs in groups.items()]
    invalid = any(p["status"] == "invalid" for p in points)
    if len({tuple(p["seeds"]) for p in points}) != 1:
        invalid = True
        for p in points:
            p["reasons"].append("unmatched arrival seeds across rates")
    best = miss = None
    reversal = False
    for point in points:
        if point["status"] == "miss" and miss is None:
            miss = point["rate"]
        if point["status"] == "pass":
            if miss is not None:
                reversal = True
            else:
                best = point["rate"]
    status = ("inconclusive" if invalid or reversal else "below_range" if best is None
              else "lower_bound" if miss is None else "bracketed")
    return {"status": status, "label": args.label, "tail": args.tail,
            "slo": rows[0]["open_loop"]["slo"], "non_monotonic": reversal,
            "highest_passing_rps": None if invalid or reversal else best,
            "first_miss_rps": None if invalid or reversal else miss, "points": points}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", default="ledger.jsonl")
    ap.add_argument("--label", required=True)
    ap.add_argument("--rates", required=True, help="all planned rates, comma separated")
    ap.add_argument("--tail", type=int, choices=[95, 99], default=95)
    ap.add_argument("--min-runs", type=int, default=3)
    ap.add_argument("--min-requests", type=int, default=100, help="per run")
    ap.add_argument("--min-success", type=float, default=0.95)
    ap.add_argument("--max-delay-ms", type=float, default=25, help="client p95 limit")
    ap.add_argument("--rate-tolerance", type=float, default=0.2)
    ap.add_argument("--max-drain", type=float, default=0.1, help="fraction of window")
    args = ap.parse_args()
    try:
        args.rates = [number(float(x), "rate") for x in args.rates.split(",")]
        if len(set(args.rates)) != len(args.rates) or len(args.rates) < 2:
            ap.error("supply at least two distinct rates without duplicates")
        if args.min_runs < 2 or args.min_requests < 1 or not 0.95 <= args.min_success <= 1:
            ap.error("need at least two runs, positive samples and success in [0.95, 1]")
        if not 0 <= args.rate_tolerance < 1 or not 0 <= args.max_drain <= 1:
            ap.error("invalid rate tolerance or drain fraction")
        number(args.max_delay_ms, "client delay", zero=True)
        rows = [r for r in load(args.ledger) if r["name"] == args.label]
        result = analyze(rows, args)
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["highest_passing_rps"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
