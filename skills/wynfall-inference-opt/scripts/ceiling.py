#!/usr/bin/env python3
"""Planning estimates for decode, prefill and KV capacity.

  python3 ceiling.py model.json [hardware.json] --brief brief.json
  python3 ceiling.py model.json --bandwidth 936 --peak-tflops 71 --cap-gib 46

Inputs are merged left to right: model file, hardware file, command line.
Accepts the original format (bandwidth_gbs, peak_tflops, mfu, dense_gb,
experts_gb, lm_head_gb, top_k, n_experts, kv_bytes_per_token, spec, contexts,
concurrency) and the output of model_inspect.py and probe.py.

Sparse attention models (Qwen4 QSA, DeepSeek DSA class) cap the tokens each
query attends to. Set "sparse_attn_token_cap" in the model JSON (for example
2048) and the decode and prefill rows use the capped context instead of the
full window. Storage still scales with retained context.

Prints estimates for supported targets when the required inputs are available.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

SCHEMA = 2


def load(path):
    if not path:
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        sys.exit(f"could not read {path}: {e}")


def pick(d, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def gib(value):
    """Model sizes are reported in decimal GB; memory caps are GiB. Normalise to GiB."""
    return float(value or 0.0) * 1e9 / 2**30


def normalise(model, hardware, brief, args):
    m = {}
    devices = hardware.get("accelerators", [])
    if len(devices) > 1 and args.device is None:
        sys.exit("multiple accelerator observations: select one with --device INDEX")
    index = args.device if args.device is not None else 0
    if args.device is not None and not 0 <= index < len(devices):
        sys.exit("--device is outside the hardware.json accelerators list")
    if devices:
        hardware = devices[index]
        m["device"] = {"index": index, "name": hardware.get("name"),
                       "bandwidth_source": "override" if args.bandwidth else hardware.get("bandwidth_source"),
                       "flops_source": "override" if args.peak_tflops else hardware.get("flops_source")}
    m["bandwidth_gbs"] = (
        args.bandwidth
        or pick(hardware, "bandwidth_gbs")
        or (None if devices else pick(model, "bandwidth_gbs"))
    )
    m["peak_tflops"] = (
        args.peak_tflops
        or pick(hardware, "peak_tflops_bf16", "peak_tflops")
        or (None if devices else pick(model, "peak_tflops"))
    )
    m["bw_efficiency"] = (args.bw_efficiency if args.bw_efficiency is not None
                          else pick(model, "bw_efficiency", default=0.85))
    m["mfu"] = args.mfu if args.mfu is not None else pick(model, "mfu", default=0.5)
    if not (0 < m["bw_efficiency"] <= 1 and 0 < m["mfu"] <= 1):
        sys.exit("efficiency and MFU must be positive fractions no larger than 1")
    m["dense_gib"] = gib(pick(model, "dense_gb", default=0.0))
    m["experts_gib"] = gib(pick(model, "experts_gb", default=0.0))
    m["lm_head_gib"] = gib(pick(model, "lm_head_gb", default=0.0))
    m["embed_gib"] = gib(pick(model, "embed_gb", default=0.0))
    if model.get("lm_head_source") == "tied to embed_tokens":
        m["embed_gib"] = 0.0  # Already resident as the output projection.
    m["top_k"] = int(pick(model, "top_k", default=0) or 0)
    m["n_experts"] = int(pick(model, "n_experts", default=0) or 0)
    m["active_params_b"] = pick(model, "active_params_b", default=0.0)
    m["attn_layers"] = int(pick(model, "attn_layers", "layers", default=0) or 0)
    m["attn_heads"] = int(pick(model, "attn_heads", "n_heads", default=0) or 0)
    m["head_dim"] = int(pick(model, "head_dim", default=0) or 0)
    m["kv_bytes_per_token"] = int(pick(model, "kv_bytes_per_token", default=0) or 0)
    m["sparse_attn_token_cap"] = int(
        pick(model, "sparse_attn_token_cap", default=0) or 0
    )
    m["indexer_bytes_per_token"] = int(
        pick(model, "indexer_bytes_per_token", default=0) or 0
    )
    m["extra_resident_gb"] = float(pick(model, "extra_resident_gb", default=0.0) or 0.0)
    m["quantization"] = pick(model, "quantization", default=None)
    m["state_gib"] = gib(pick(model, "state_gb", default=0.0))
    # Per-step traffic is not the drafter's resident footprint. Shared heads
    # can already be in the target weights. Charge only incremental storage.
    m["draft_reserve_gib"] = (args.draft_reserve_gib if args.draft_reserve_gib is not None
                              else pick(model, "draft_reserve_gib", default=0.0))
    m["draft_kv_bytes_per_token"] = int(pick(model, "draft_kv_bytes_per_token", default=0))
    if m["draft_reserve_gib"] < 0 or m["draft_kv_bytes_per_token"] < 0:
        sys.exit("draft memory inputs cannot be negative")
    m["draft_layer_gib"] = gib(pick(model, "draft_layer_gb", default=0.0))
    m["draft_head_gib"] = gib(pick(model, "draft_head_gb", default=0.0))
    m["extra_flops_per_token"] = float(
        pick(model, "extra_flops_per_token", default=0.0) or 0.0
    )

    m["contexts"] = args.contexts or pick(model, "contexts") or [4096, 32768]
    m["concurrency"] = args.concurrency or pick(model, "concurrency") or [1]
    m["spec"] = pick(model, "spec")
    if args.spec:
        m["spec"] = []
        for part in args.spec.split(","):
            d, a = part.split(":")
            m["spec"].append({"drafts": int(d), "accept": float(a)})
    if not m["spec"]:
        m["spec"] = [{"drafts": 0, "accept": 1.0}]

    m["cap_gib"] = (
        args.cap_gib
        or pick(brief, "memory_cap_gib")
        or (0 if devices else pick(model, "cap_gib", default=0))
    )
    m["runtime_gib"] = (args.runtime_gib if args.runtime_gib is not None
                        else pick(model, "runtime_gib", default=2.0))
    m["required_context"] = int(pick(brief, "context_required", default=0) or 0)
    m["required_concurrency"] = int(pick(brief, "concurrency_required", default=0) or 0)
    if not all(type(x) is int and x > 0 for x in (*m["contexts"], *m["concurrency"])):
        sys.exit("contexts and concurrency must be positive integers")
    if min(m["required_context"], m["required_concurrency"], m["cap_gib"], m["runtime_gib"]) < 0:
        sys.exit("capacity inputs cannot be negative")
    m["targets"] = brief.get("targets") or {}
    for key in ("c1_decode", "target_c1_decode", "decode"):
        if key in brief and "c1_decode" not in m["targets"]:
            m["targets"]["c1_decode"] = brief[key]
    m["name"] = pick(model, "name", "architecture", default="model")
    m["model"] = model
    m["hardware"] = hardware
    m["brief"] = brief
    return m


def expert_union(m, rows):
    if not m["experts_gib"] or not m["n_experts"] or not m["top_k"]:
        return 0.0
    ratio = m["top_k"] / m["n_experts"]
    union = 1 - (1 - ratio) ** max(1.0, rows)
    return min(1.0, max(ratio, union))


def effective_ctx(m, ctx):
    """Tokens actually read per query. Sparse attention caps this hard."""
    cap = m.get("sparse_attn_token_cap") or 0
    return min(ctx, cap) if cap else ctx


def decode_rate(m, drafts, accept, ctx, n, efficiency=None):
    eff = efficiency if efficiency is not None else m["bw_efficiency"]
    rows = n * (drafts + 1)
    verify = (
        m["dense_gib"] + m["lm_head_gib"] + m["experts_gib"] * expert_union(m, rows)
    )
    eff_ctx = effective_ctx(m, ctx)
    verify += n * m["kv_bytes_per_token"] * eff_ctx / 2**30
    verify += n * m["indexer_bytes_per_token"] * eff_ctx / 2**30
    # Hybrid state is read and written every step, so it counts twice.
    verify += 2 * n * m["state_gib"] if m.get("state_gib") else 0
    draft = (
        n * drafts * (m["draft_layer_gib"] + (m["draft_head_gib"] or m["lm_head_gib"]))
    )
    bytes_per_step = verify + draft
    if bytes_per_step <= 0 or not m["bandwidth_gbs"]:
        return None
    return gib(m["bandwidth_gbs"]) * eff * n * accept / bytes_per_step


def prefill_rate(m, L):
    if not m["peak_tflops"]:
        return None
    linear = 2 * m["active_params_b"] * 1e9
    # Sparse attention attends to a capped window per query, so the attention
    # term stops growing linearly once L passes the cap. The KV write cost
    # still grows with L, which this term does not model.
    attn_ctx = effective_ctx(m, L)
    attn = 2 * m["attn_layers"] * m["attn_heads"] * m["head_dim"] * attn_ctx
    flops = linear + attn + m["extra_flops_per_token"]
    if flops <= 0:
        return None
    return m["mfu"] * m["peak_tflops"] * 1e12 / flops


def capacity(m, ctx):
    if not m["cap_gib"] or not m["kv_bytes_per_token"]:
        return None
    # Embeddings are not read per decode step but they do occupy memory.
    weights = m["dense_gib"] + m["experts_gib"] + m["lm_head_gib"] + m["embed_gib"]
    # Tables that stay resident but are not per-token weights: a large N-gram
    # embedding table (Qwen4 class) belongs here, not in dense_gb.
    weights += gib(m.get("extra_resident_gb", 0.0))
    usable = m["cap_gib"] - weights - m["runtime_gib"] - m["draft_reserve_gib"]
    if usable <= 0:
        return {
            "usable_gib": round(usable, 2),
            "streams": 0.0,
            "note": "weights exceed the cap",
        }
    stored = (m["kv_bytes_per_token"] + m["indexer_bytes_per_token"]
              + m["draft_kv_bytes_per_token"])
    per_stream = stored * ctx / 2**30 + m["state_gib"]
    return {
        "usable_gib": round(usable, 2),
        "per_stream_gib": round(per_stream, 3),
        "streams": math.floor(usable / per_stream) if per_stream else 0,
        "tokens": int(max(0, usable - m["state_gib"]) * 2**30 / stored),
    }


def fmt(v, nd=0):
    if v is None:
        return "n/a"
    return f"{v:,.{nd}f}"


def run(m, as_json=False):
    out = {
        "schema": SCHEMA,
        "model": m["name"],
        "assumptions": {
            "device": m.get("device"),
            "bandwidth_gbs": m["bandwidth_gbs"],
            "bandwidth_efficiency": m["bw_efficiency"],
            "peak_tflops": m["peak_tflops"],
            "mfu": m["mfu"],
            "memory_cap_gib": m["cap_gib"] or None,
            "runtime_reserve_gib": m["runtime_gib"],
            "draft_reserve_gib": m["draft_reserve_gib"],
            "draft_kv_bytes_per_token": m["draft_kv_bytes_per_token"],
            "capacity_scope": ("includes specified draft overhead" if m["draft_reserve_gib"]
                               or m["draft_kv_bytes_per_token"] else "target only, no extra draft memory"),
            "kv_bytes_per_token": m["kv_bytes_per_token"],
            "sparse_attn_token_cap": m.get("sparse_attn_token_cap") or None,
            "indexer_bytes_per_token": m.get("indexer_bytes_per_token") or None,
            "extra_resident_gb": m.get("extra_resident_gb") or None,
            "quantization": m.get("quantization"),
        },
        "decode": [],
        "prefill": [],
        "capacity": [],
        "verdicts": [],
    }
    for n in m["concurrency"]:
        for s in m["spec"]:
            row = {
                "concurrency": n,
                "drafts": s["drafts"],
                "accept": s["accept"],
                "by_context": {},
            }
            for ctx in m["contexts"]:
                rate = decode_rate(m, s["drafts"], s["accept"], ctx, n)
                row["by_context"][str(ctx)] = round(rate, 1) if rate is not None else None
            out["decode"].append(row)
    for L in m["contexts"]:
        rate = prefill_rate(m, L)
        out["prefill"].append({"context": L, "tok_s": round(rate, 1) if rate is not None else None})
    for ctx in m["contexts"]:
        c = capacity(m, ctx)
        if c:
            out["capacity"].append({"context": ctx, **c})

    # Feasibility verdicts
    target_context = m["required_context"] or m["contexts"][0]
    c1_rate = decode_rate(m, 0, 1, target_context, 1)
    target_c1 = m["targets"].get("c1_decode")
    if target_c1 and c1_rate:
        pct = 100 * float(target_c1) / c1_rate if c1_rate else 0
        out["verdicts"].append(
            {
                "target": "c1_decode",
                "value": float(target_c1),
                "context": target_context,
                "ceiling": round(c1_rate, 1),
                "percent_of_ceiling": round(pct, 1),
                "feasible": pct <= 100,
                "message": (
                    f"c1 decode target {target_c1} tok/s at {target_context} tokens is {pct:.0f}% of the estimate "
                    f"({c1_rate:.1f} tok/s without drafting)"
                    + (
                        ""
                        if pct <= 100
                        else ", above this estimate. Recheck assumptions and alternatives"
                    )
                ),
            }
        )
    for key, value in m["targets"].items():
        if key == "c1_decode":
            continue
        if key.startswith("prefill_"):
            L = int(key.split("_")[1])
            rate = prefill_rate(m, L)
            if rate:
                pct = 100 * float(value) / rate
                out["verdicts"].append(
                    {
                        "target": key,
                        "value": float(value),
                        "ceiling": round(rate, 1),
                        "percent_of_ceiling": round(pct, 1),
                        "feasible": pct <= 100,
                        "message": f"prefill {L} target {value} tok/s is {pct:.0f}% of {rate:.0f} tok/s",
                    }
                )
    if m["required_context"] and m["required_concurrency"]:
        c = capacity(m, m["required_context"])
        if c:
            ok = c["streams"] >= m["required_concurrency"]
            out["verdicts"].append(
                {
                    "target": "capacity",
                    "value": m["required_concurrency"],
                    "ceiling": c["streams"],
                    "feasible": ok,
                    "message": (
                        f"{m['required_concurrency']} streams at {m['required_context']} tokens "
                        f"{'fit' if ok else 'do not fit'} ({c['streams']} fit, {c['usable_gib']} GiB usable, "
                        f"{out['assumptions']['capacity_scope']})"
                    ),
                }
            )

    if as_json:
        print(json.dumps(out, indent=2))
        return out

    if m.get("device"):
        print(f"device       [{m['device']['index']}] {m['device']['name']}")
    print(f"model        {m['name']}")
    print(
        f"assumptions  BW {fmt(m['bandwidth_gbs'])} GB/s x {m['bw_efficiency']:.2f}, "
        f"compute {fmt(m['peak_tflops'])} TFLOPS x {m['mfu']:.2f} MFU"
    )
    if m["kv_bytes_per_token"]:
        print(
            f"KV           {m['kv_bytes_per_token']:,} B/token, {m['kv_bytes_per_token'] * 262144 / 2**30:.2f} GiB per 256K stream"
        )
    if m.get("sparse_attn_token_cap"):
        print(
            f"sparse attn  reads top {m['sparse_attn_token_cap']:,} tokens per query"
            f"{f', indexer {m['indexer_bytes_per_token']:,} B/token' if m.get('indexer_bytes_per_token') else ''}"
        )
    if m.get("extra_resident_gb"):
        print(
            f"resident     +{m['extra_resident_gb']} GB always-resident tables (excluded from per-token reads)"
        )
    if m["cap_gib"]:
        print(
            f"memory cap   {m['cap_gib']} GiB, {m['runtime_gib']} GiB reserved for runtime"
        )

    print("\nDecode ceiling (aggregate tok/s, practical):")
    header = "  c  drafts  accept " + "".join(
        f"{ctx // 1024:>8}K" for ctx in m["contexts"]
    )
    print(header)
    for row in out["decode"]:
        cells = "".join(f"{fmt(row['by_context'][str(ctx)]):>9}" for ctx in m["contexts"])
        print(
            f"  {row['concurrency']:>2} {row['drafts']:>6}  {row['accept']:>6.2f}{cells}"
        )

    print("\nPrefill ceiling (tok/s, practical):")
    for row in out["prefill"]:
        print(f"  {row['context'] // 1024:>4}K {fmt(row['tok_s']):>10}")

    if out["capacity"]:
        print("\nKV capacity under the cap (" + out["assumptions"]["capacity_scope"] + "):")
        for row in out["capacity"]:
            if "per_stream_gib" not in row:
                print(
                    f"  {row['context'] // 1024:>4}K  does not fit ({row.get('note', 'no usable memory')})"
                )
                continue
            print(
                f"  {row['context'] // 1024:>4}K  {row['streams']:>4} streams  "
                f"({row['per_stream_gib']:.2f} GiB each, {row['usable_gib']} GiB usable)"
            )

    if out["verdicts"]:
        print("\nFeasibility:")
        for v in out["verdicts"]:
            mark = "OK  " if v["feasible"] else "OVER"
            print(f"  [{mark}] {v['message']}")

    print("\nNotes:")
    print("  - decode assumes bytes read once per step plus per-stream KV reads")
    print("  - expert union grows with concurrency x (drafts + 1) rows")
    print(
        "  - prefill adds an attention term; sparse attention caps it at the token cap"
    )
    print(
        "  - draft cost is charged per stream, so speculation can lose at high concurrency"
    )
    print(
        "  - re-run after any change to quantisation, KV dtype, context or draft pruning"
    )
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("model")
    ap.add_argument("hardware", nargs="?")
    ap.add_argument("--device", type=int, help="zero-based position in hardware.json accelerators")
    ap.add_argument("--brief")
    ap.add_argument("--bandwidth", type=float, help="measured GB/s")
    ap.add_argument("--peak-tflops", type=float, help="measured BF16/FP16 TFLOPS")
    ap.add_argument(
        "--bw-efficiency",
        type=float,
        default=None,
        help="fraction of measured bandwidth (default 0.85)",
    )
    ap.add_argument(
        "--mfu",
        type=float,
        default=None,
        help="prefill model FLOPs utilisation (default 0.5)",
    )
    ap.add_argument("--cap-gib", type=float)
    ap.add_argument("--draft-reserve-gib", type=float, help="additional resident draft weights and workspace in GiB")
    ap.add_argument("--runtime-gib", type=float, help="runtime reserve in GiB (default 2)")
    ap.add_argument("--contexts", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--concurrency", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--spec", help="drafts:accept pairs, e.g. 0:1.0,1:1.74,2:2.5")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()

    model = load(args.model)
    hardware = load(args.hardware)
    brief = load(args.brief)
    m = normalise(model, hardware, brief, args)
    result = run(m, as_json=args.json)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
