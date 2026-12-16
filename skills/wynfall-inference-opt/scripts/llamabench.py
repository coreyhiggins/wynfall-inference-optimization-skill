#!/usr/bin/env python3
"""Native llama.cpp benchmark wrapper: llama-bench in, ledger row out.

  python3 llamabench.py run --model model.gguf --out ledger.jsonl
      [--bench D:\\path\\llama-bench.exe] [--ngl 99] [--fa on|off|auto]
      [-p 512,2048,8192] [-n 256] [-r 3] [--ctk f16] [--ctv f16]
      [--ubatch 512] [--batch 2048] [--threads N] [--label NAME]
  python3 llamabench.py show [ledger.jsonl]

Why this exists: `llama-bench` numbers are not server numbers, but they are the
fastest honest way to compare a GGUF file, a quant, an offload split and an
attention backend on one machine. Every row records the exact flags that
produced it, the build, and the model file hash, so a comparison made a week
later is still a comparison.

Reads the JSON output of `llama-bench -o json` (or `-o jsonl`). Standard
library only. Works on Windows, macOS and Linux.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

SCHEMA = 1


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def find_bench(explicit=None):
    if explicit:
        return explicit
    for cand in (os.environ.get("LLAMA_BENCH"), "llama-bench", "llama-bench.exe"):
        if cand and os.path.exists(cand):
            return cand
    from shutil import which

    for cand in ("llama-bench", "llama-bench.exe"):
        found = which(cand)
        if found:
            return found
    return None


def file_sha256(path, limit_mb=64):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            remaining = limit_mb * 1024 * 1024
            while remaining > 0:
                chunk = f.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                h.update(chunk)
                remaining -= len(chunk)
    except Exception:
        return None
    return h.hexdigest()[:16]


def parse_output(text):
    """llama-bench -o json emits one JSON array; -o jsonl emits lines."""
    text = text.strip()
    if not text:
        return []
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        return [data]
    except Exception:
        pass
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def run_bench(args):
    bench = find_bench(args.bench)
    if not bench:
        sys.exit("llama-bench not found. Pass --bench PATH or set LLAMA_BENCH.")
    if not os.path.exists(args.model):
        sys.exit(f"model not found: {args.model}")

    cmd = [
        bench,
        "-m",
        args.model,
        "-o",
        "json",
        "-p",
        args.prompt,
        "-n",
        args.gen,
        "-r",
        str(args.reps),
        "-ngl",
        str(args.ngl),
        "-fa",
        args.fa,
        "-ctk",
        args.ctk,
        "-ctv",
        args.ctv,
        "-b",
        str(args.batch),
        "-ub",
        str(args.ubatch),
    ]
    if args.threads:
        cmd += ["-t", str(args.threads)]
    if args.depth:
        cmd += ["-d", str(args.depth)]
    if args.extra:
        cmd += args.extra.split()

    log("running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    rows = parse_output(proc.stdout)
    if not rows:
        log("stderr tail:", proc.stderr[-1500:])
        sys.exit(f"llama-bench produced no parseable rows (exit {proc.returncode})")

    version = ""
    for row in rows:
        version = (
            row.get("build") or row.get("version") or row.get("build_commit") or version
        )
        if version:
            break

    result = {
        "schema": SCHEMA,
        "kind": "llama-bench",
        "name": args.label or os.path.splitext(os.path.basename(args.model))[0],
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": args.model,
        "model_file_bytes": os.path.getsize(args.model),
        "model_file_sha256_64mb": file_sha256(args.model),
        "bench": bench,
        "build": version or None,
        "config": {
            "ngl": args.ngl,
            "fa": args.fa,
            "ctk": args.ctk,
            "ctv": args.ctv,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "threads": args.threads,
            "prompt": args.prompt,
            "gen": args.gen,
            "reps": args.reps,
            "depth": args.depth,
        },
        "rows": [],
        "flags": [],
    }

    for row in rows:
        # llama-bench JSON (build 13077): avg_ts is tok/s; n_prompt>0 is a
        # prefill row, n_gen>0 is a decode row. samples_ts carries every rep.
        tps = row.get("avg_ts") or row.get("t_s") or row.get("tps") or row.get("tok_s")
        try:
            tps = float(tps)
        except (TypeError, ValueError):
            continue
        test = str(row.get("test", "")).lower()
        if row.get("n_prompt"):
            kind = "prefill"
        elif row.get("n_gen"):
            kind = "decode"
        elif test.startswith("pp"):
            kind = "prefill"
        elif test.startswith("tg"):
            kind = "decode"
        else:
            kind = test or "unknown"
        samples = row.get("samples_ts") or [tps]
        result["rows"].append(
            {
                "test": row.get("test") or kind,
                "kind": kind,
                "tok_s": round(tps, 2),
                "samples": [
                    round(float(s), 2) for s in samples if isinstance(s, (int, float))
                ],
                "backend": row.get("backends") or row.get("backend"),
                "ngl": row.get("n_gpu_layers") or row.get("ngl"),
                "fa": row.get("flash_attn"),
                "size_gib": (row.get("model_size") or 0) / 2**30
                if row.get("model_size")
                else row.get("size"),
                "params": row.get("model_n_params") or row.get("params"),
                "n_prompt": row.get("n_prompt"),
                "n_gen": row.get("n_gen"),
                "gpu_info": row.get("gpu_info"),
                "cpu_info": row.get("cpu_info"),
            }
        )

    if not result["rows"]:
        sys.exit("llama-bench rows had no tok/s values; refusing to write a ledger row")

    for row in result["rows"]:
        if row["kind"] == "prefill":
            result.setdefault("prefill", []).append(row["tok_s"])
        if row["kind"] == "decode":
            result.setdefault("decode", []).append(row["tok_s"])

    # One-line summary keys so `show` and `compare.py` can use them directly.
    dec = result.get("decode") or []
    pre = result.get("prefill") or []
    if dec:
        result["c1_decode"] = round(statistics.median(dec), 2)
    if pre:
        result["prefill_max"] = round(max(pre), 1)
        result["prefill_min"] = round(min(pre), 1)

    out = args.out or "ledger.jsonl"
    with open(out, "a") as f:
        f.write(json.dumps(result) + "\n")
    log(
        "wrote",
        out,
        "decode",
        result.get("c1_decode"),
        "prefill",
        result.get("prefill"),
    )

    # A llama-bench row is a kernel-path measurement. Say so in the output so it
    # is never quoted as a server number.
    print("NOTE: llama-bench measures the kernel path (pp/tg), not a running server.")
    print("Do not report these as TTFT, TPOT or serving throughput.")
    print(json.dumps(result, indent=1))
    return result


def show(path="ledger.jsonl"):
    if not os.path.exists(path):
        sys.exit(f"no ledger at {path}")
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows = [r for r in rows if r.get("kind") == "llama-bench"]
    if not rows:
        sys.exit("no llama-bench rows in ledger")
    print(
        "name".ljust(28)
        + "ngl".rjust(6)
        + "fa".rjust(5)
        + "ctk".rjust(6)
        + "decode".rjust(10)
        + "prefill(min-max)".rjust(22)
    )
    for r in rows:
        cfg = r.get("config", {})
        pre = r.get("prefill") or []
        pre_txt = f"{min(pre):.1f}-{max(pre):.1f}" if pre else "-"
        print(
            str(r.get("name"))[:28].ljust(28)
            + str(cfg.get("ngl", "-")).rjust(6)
            + str(cfg.get("fa", "-")).rjust(5)
            + str(cfg.get("ctk", "-")).rjust(6)
            + str(r.get("c1_decode", "-")).rjust(10)
            + pre_txt.rjust(22)
        )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd")

    pr = sub.add_parser("run")
    pr.add_argument("--model", required=True)
    pr.add_argument("--bench", help="path to llama-bench")
    pr.add_argument("--out", default="ledger.jsonl")
    pr.add_argument("--label")
    pr.add_argument(
        "--ngl", type=int, default=99, help="layers to offload (default 99 = all)"
    )
    pr.add_argument("--fa", choices=["on", "off", "auto"], default="on")
    pr.add_argument("--ctk", default="f16")
    pr.add_argument("--ctv", default="f16")
    pr.add_argument("-p", "--prompt", default="512,2048,8192")
    pr.add_argument("-n", "--gen", default="256")
    pr.add_argument("-r", "--reps", type=int, default=3)
    pr.add_argument("--batch", type=int, default=2048)
    pr.add_argument("--ubatch", type=int, default=512)
    pr.add_argument("--threads", type=int)
    pr.add_argument("--depth", type=int, default=0)
    pr.add_argument("--timeout", type=int, default=1800)
    pr.add_argument("--extra", help="extra llama-bench flags, space separated")

    ps = sub.add_parser("show")
    ps.add_argument("ledger", nargs="?", default="ledger.jsonl")

    args = ap.parse_args()
    if args.cmd == "run":
        run_bench(args)
    elif args.cmd == "show":
        show(args.ledger)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
