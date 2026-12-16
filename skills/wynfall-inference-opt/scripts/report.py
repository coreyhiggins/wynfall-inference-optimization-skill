#!/usr/bin/env python3
"""Render a ledger into a report table, with deltas, cost and optional ceiling.

  python3 report.py --ledger ledger.jsonl --baseline ctl-a --out REPORT.md
  python3 report.py --ledger ledger.jsonl --ceiling ceiling.json --cost-per-hour 0.44 --html

Output is Markdown by default, or a single self-contained HTML page.
"""

from __future__ import annotations

import argparse
import html
import json
import statistics
import sys

# Running inside an approved skill folder must not change its contents.
sys.dont_write_bytecode = True
from compare import LOAD_METRICS, load, profile

PREF = "prefill_"


def num(v, nd=1):
    if isinstance(v, bool) or v is None:
        return "-"
    if isinstance(v, (int, float)):
        return f"{v:,.{nd}f}"
    return str(v)


def collect_keys(rows):
    agg = sorted(
        {k for r in rows for k in r if k.startswith("c") and k.endswith("_aggregate")},
        key=lambda k: int(k.split("_")[0][1:] or 1),
    )
    pre = sorted(
        {k for r in rows for k in r if k.startswith(PREF) and k[len(PREF) :].isdigit()},
        key=lambda k: int(k[len(PREF) :]),
    )
    load_keys = ["open_loop." + k for k in LOAD_METRICS if any("open_loop." + k in r for r in rows)]
    return ["c1_decode", *agg, *pre, "ttft_short_ms", "ttfo_p50_ms", "startup_s", "mem_peak_gib", *load_keys]


def delta(now, base):
    if (
        not isinstance(now, (int, float))
        or not isinstance(base, (int, float))
        or base == 0
    ):
        return None
    return (now - base) / base * 100


def render(rows, baseline_name, ceiling, cost_per_hour, candidate_name):
    keys = collect_keys(rows)
    def medians(name):
        group = [r for r in rows if r["name"] == name]
        if not group:
            sys.exit(f"missing run: {name}")
        out = {}
        for key in keys:
            values = [r.get(key) for r in group if isinstance(r.get(key), (int, float))]
            if len(values) == len(group):
                out[key] = statistics.median(values)
        return out

    baseline = medians(baseline_name)
    candidate = medians(candidate_name)
    lines = []
    lines.append("| Metric | Baseline | Now | Delta | Ceiling | How measured |")
    lines.append("|---|---:|---:|---:|---:|---|")
    ceiling_map = {}
    if ceiling:
        for row in ceiling.get("decode", []):
            if row.get("concurrency") == 1 and row.get("drafts") == 0:
                ceiling_map["c1_decode"] = row["by_context"].get("4096") or next(
                    iter(row["by_context"].values()), None
                )
        for row in ceiling.get("prefill", []):
            ceiling_map[f"prefill_{row['context']}"] = row["tok_s"]

    for key in keys:
        base_val = baseline.get(key)
        now_val = candidate.get(key)
        change = delta(now_val, base_val)
        how = {
            "c1_decode": "median of N, fixed panel",
            "ttfo_p50_ms": "median time to first visible content",
            "ttft_short_ms": "single short prompt, warm",
            "startup_s": "launch to healthy",
            "mem_peak_gib": "watchdog peak, driver + anon",
        }.get(key)
        if not how:
            if key.endswith("_aggregate"):
                how = "wall clock, N streams"
            elif key.startswith(PREF):
                how = "cold unique prompt, prompt_tokens / TTFT"
            else:
                how = "open loop, median across runs"
        lines.append(
            f"| {key} | {num(base_val)} | {num(now_val)} | "
            f"{('%+.1f%%' % change) if change is not None else '-'} | "
            f"{num(ceiling_map.get(key))} | {how} |"
        )

    # Cost
    c1 = candidate.get("c1_decode")
    if cost_per_hour and c1:
        per_m = cost_per_hour * 1e6 / (c1 * 3600)
        lines.append("")
        lines.append(
            f"At ${cost_per_hour:.2f}/h and {c1:.1f} tok/s single-stream: **${per_m:.2f} per 1M output tokens** (fully loaded, single user)."
        )
        best = max(
            (
                (r.get(k), k)
                for r in [candidate]
                for k in r
                if k.endswith("_aggregate") and isinstance(r.get(k), (int, float))
            ),
            default=(None, None),
        )
        if best[0]:
            per_m_agg = cost_per_hour * 1e6 / (best[0] * 3600)
            lines.append(
                f"At {best[0]:.1f} tok/s aggregate ({best[1]}): **${per_m_agg:.2f} per 1M output tokens**."
            )

    flags = sorted({f for r in rows for f in (r.get("flags") or [])})
    if flags:
        lines.append("")
        lines.append(f"Flags seen: {', '.join(flags)}")

    # Trust notes
    notes = []
    for r in rows:
        if (
            r.get("c1_stdev")
            and r.get("c1_decode")
            and r["c1_stdev"] / r["c1_decode"] > 0.08
        ):
            notes.append(
                f"{r['name']}: c1 spread {r['c1_stdev'] / r['c1_decode'] * 100:.0f}%, rerun before trusting it"
            )
        if r.get("ok") is False and not r.get("flags"):
            notes.append(
                f"{r['name']}: marked not ok without a flag, check the error field"
            )
    if notes:
        lines.append("")
        lines.append("Notes:")
        for n in notes:
            lines.append(f"- {n}")
    return "\n".join(lines)


def to_html_table(markdown):
    out = ["<table>"]
    for i, line in enumerate(markdown.splitlines()):
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if i and set("".join(cells)) <= set("-: "):
            continue
        tag = "th" if i == 0 else "td"
        out.append(
            "<tr>"
            + "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in cells)
            + "</tr>"
        )
    out.append("</table>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ledger", default="ledger.jsonl")
    ap.add_argument("--candidate", help="name of the run to report, default last label")
    ap.add_argument("--baseline", help="run name to compare against")
    ap.add_argument("--ceiling", help="ceiling.json from ceiling.py --out")
    ap.add_argument("--cost-per-hour", type=float)
    ap.add_argument("--out", default="REPORT.md")
    ap.add_argument("--html", action="store_true")
    args = ap.parse_args()

    rows = load(args.ledger)
    if not rows:
        sys.exit("ledger is empty")
    baseline = args.baseline or rows[0].get("name")
    ceiling = json.load(open(args.ceiling)) if args.ceiling else None
    candidate = args.candidate or rows[-1]["name"]
    selected = [r for r in rows if r["name"] in (baseline, candidate)]
    if len({profile(r) for r in selected}) != 1:
        sys.exit("cannot report deltas across unlike workloads, request profiles, loads or SLOs")
    md = render(selected, baseline, ceiling, args.cost_per_hour, candidate)
    if args.html:
        page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<title>Inference report</title>
<style>
body{{font:15px/1.5 ui-sans-serif,system-ui,sans-serif;max-width:1000px;margin:40px auto;padding:0 20px;color:#111}}
table{{border-collapse:collapse;width:100%;margin:16px 0}}
th,td{{border-bottom:1px solid #e5e5e5;padding:8px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
th{{background:#fafafa;font-weight:600}}
code{{background:#f4f4f4;padding:1px 4px;border-radius:3px}}
</style>
<h1>Inference report</h1>
<p>Baseline: <code>{html.escape(baseline)}</code> | Candidate <code>{html.escape(candidate)}</code></p>
{to_html_table(md)}
<pre>{html.escape(chr(10).join(line for line in md.splitlines() if not line.startswith("|")))}</pre>
</body></html>"""
        with open(args.out, "w") as f:
            f.write(page)
    else:
        with open(args.out, "w") as f:
            f.write("# Inference report\n\n")
            f.write(f"Baseline: `{baseline}` | Candidate: `{candidate}`\n\n")
            f.write(md + "\n")
    print(md)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
