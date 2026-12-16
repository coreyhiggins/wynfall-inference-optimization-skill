#!/usr/bin/env python3
"""Turn measured and predicted options into decision cards for the user.

  python3 recommend.py options.json [--out DECISIONS.md] [--json] [--top N]

Input JSON:

  {
    "title": "KV cache dtype for the coding-agent host",
    "context": ["Host: GH200-class, 96 GiB unified Hopper",
                "Workload: coding agent, 32K-128K prompts, high prefix reuse",
                "Current: BF16 KV, needle 12/12, tools 20/20"],
    "priority": ["intelligence", "speed", "context"],
    "options": [
      {
        "id": "A",
        "name": "Keep BF16 KV",
        "recommended": true,
        "speed": {"delta_pct": [0, 0], "basis": "measured"},
        "intelligence": {"delta_pct": [0, 0], "basis": "measured"},
        "context": {"delta_pct": [0, 0], "basis": "measured"},
        "cost": "no change",
        "risk": "lowest; no quality change",
        "verify": "none needed"
      },
      {
        "id": "B",
        "name": "FP8 KV",
        "speed": {"delta_pct": [8, 18], "basis": "predicted"},
        "intelligence": {"delta_pct": [null, null], "basis": "unknown"},
        "context": {"delta_pct": [80, 110], "basis": "predicted"},
        "cost": "one gated benchmark run",
        "risk": "medium; quality gate decides",
        "verify": "needles at 50/85/100%, tool panel, soak"
      }
    ]
  }

Every number carries its basis: measured, predicted, published or unknown.
The script refuses to invent a basis and refuses a card with no recommendation.
Output is a short Markdown card the agent can paste to the user, plus optional
JSON for harness tooling. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys

AXES = ("speed", "intelligence", "context")
LABELS = {
    "measured": "measured here",
    "predicted": "predicted from the ceiling model",
    "published": "published elsewhere, not measured here",
    "unknown": "unknown",
}
PRIORITY_WORDS = {
    "speed": "speed",
    "intelligence": "intelligence",
    "quality": "intelligence",
    "context": "context",
    "concurrency": "concurrency",
    "cost": "cost",
}


def fmt_range(value):
    if not isinstance(value, dict):
        return "not stated"
    lo, hi = value.get("delta_pct") or [None, None]
    basis = LABELS.get(
        str(value.get("basis", "unknown")).lower(), str(value.get("basis", "unknown"))
    )
    if lo is None and hi is None:
        return f"unknown ({basis})"
    if lo is None or hi is None:
        return f"{lo if lo is not None else hi:+.0f}% ({basis})"
    if float(lo) == float(hi):
        return f"{float(lo):+.0f}% ({basis})"
    return f"{float(lo):+.0f} to {float(hi):+.0f}% ({basis})"


def validate(data):
    errors = []
    options = data.get("options") or []
    if not options:
        errors.append("no options supplied")
    if options and not any(o.get("recommended") for o in options):
        errors.append("no option is marked recommended")
    for opt in options:
        if not opt.get("id") or not opt.get("name"):
            errors.append("every option needs an id and a name")
        for axis in AXES:
            spec = opt.get(axis)
            if not isinstance(spec, dict):
                errors.append(f"option {opt.get('id', '?')} is missing the {axis} axis")
                continue
            basis = str(spec.get("basis", "")).lower()
            if basis not in LABELS:
                errors.append(
                    f"option {opt.get('id', '?')} {axis} has basis {basis!r}; use one of {sorted(LABELS)}"
                )
    return errors


def render(data):
    priority = [
        PRIORITY_WORDS.get(str(p).lower(), str(p)) for p in data.get("priority") or []
    ]
    lines = []
    lines.append(f"Decision needed: {data.get('title', 'inference option')}")
    lines.append("")
    lines.append("Context")
    for line in data.get("context") or []:
        lines.append(f"- {line}")
    if priority:
        lines.append(f"- Priority: {', '.join(priority)}")
    lines.append("")
    lines.append("Options")
    for opt in data.get("options") or []:
        rec = " (recommended)" if opt.get("recommended") else ""
        lines.append(f"{opt.get('id')}. {opt.get('name')}{rec}")
        for axis in AXES:
            lines.append(f"   {axis.capitalize()}: {fmt_range(opt.get(axis))}")
        if opt.get("cost"):
            lines.append(f"   Cost: {opt['cost']}")
        if opt.get("risk"):
            lines.append(f"   Risk: {opt['risk']}")
        if opt.get("verify"):
            lines.append(f"   Verify: {opt['verify']}")
        lines.append("")
    recommended = [o for o in data.get("options") or [] if o.get("recommended")]
    if recommended:
        names = ", ".join(f"{o.get('id')} ({o.get('name')})" for o in recommended)
        lines.append(f"Recommendation: {names}.")
    lines.append("")
    lines.append("Reply with an option id, or tell me the priority to change.")
    lines.append(
        "Predicted and published numbers are labelled as such; nothing labelled predicted has been measured on this host yet."
    )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("options", help="options JSON file, or - for stdin")
    ap.add_argument("--out")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    raw = sys.stdin.read() if args.options == "-" else open(args.options).read()
    try:
        data = json.loads(raw)
    except Exception as e:
        sys.exit(f"could not parse options JSON: {e}")
    errors = validate(data)
    if errors:
        for err in errors:
            print(f"warning: {err}", file=sys.stderr)
        if any(
            "missing" in e or "no options" in e or "no option is marked" in e
            for e in errors
        ):
            sys.exit(2)

    card = render(data)
    if args.out:
        with open(args.out, "w") as f:
            f.write(card)
        print(f"wrote {args.out}")
    if args.json:
        print(json.dumps({"card": card, "options": data}, indent=2))
    else:
        print(card)


if __name__ == "__main__":
    main()
