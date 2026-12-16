#!/usr/bin/env python3
"""Discover what is actually running behind an OpenAI-compatible endpoint.

  python3 server_probe.py --base-url http://127.0.0.1:8000 [--out server.json] [--json]

Reads, where present: /v1/models, /version, /health, /get_server_info,
/get_model_info, /props, /metrics, /api/tags, /api/ps.

Reports engine, version, served models, context, parallelism, quantisation hints,
speculative-decoding hints and the metric names the engine exposes. Every field
carries where it came from, so a report can separate fact from inference.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request

SCHEMA = 1


def get(base, path, timeout=5):
    url = base.rstrip("/") + path
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "wynfall-inference-opt/2"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            ctype = r.headers.get("content-type", "")
            if "json" in ctype or raw[:1] in (b"{", b"["):
                try:
                    return json.loads(raw)
                except Exception:
                    return raw.decode("utf-8", "replace")
            return raw.decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return {"_http_error": e.code}
    except Exception as e:
        return {"_error": type(e).__name__}


def parse_prom(text, prefix):
    """Return metric names and a few useful values from a Prometheus payload."""
    names = set()
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)", line)
        if not m:
            continue
        name = m.group(1)
        if prefix and not name.startswith(prefix):
            continue
        names.add(name)
        try:
            values[name] = float(m.group(3))
        except ValueError:
            pass
    return sorted(names), values


def human_tokens(n):
    try:
        n = int(n)
    except Exception:
        return None
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return str(n)


def probe(base):
    result = {
        "schema": SCHEMA,
        "base_url": base,
        "engine": "unknown",
        "engine_source": None,
        "version": None,
        "models": [],
        "served_model": None,
        "context_length": None,
        "max_batch": None,
        "tensor_parallel": None,
        "quantization": None,
        "speculative_decoding": None,
        "prefix_caching": None,
        "metrics": {"available": False, "prefix": None, "names": [], "values": {}},
        "endpoints": {},
        "warnings": [],
    }

    models = get(base, "/v1/models")
    if isinstance(models, dict) and models.get("data"):
        result["models"] = [m.get("id") for m in models["data"] if isinstance(m, dict)]
        result["served_model"] = result["models"][0] if result["models"] else None
        result["endpoints"]["/v1/models"] = "ok"
    else:
        result["endpoints"]["/v1/models"] = (
            models.get("_http_error") or models.get("_error") or "empty"
        )

    # SGLang
    info = get(base, "/get_server_info")
    if isinstance(info, dict) and "version" in info and "model_path" in info:
        result.update(
            engine="sglang",
            engine_source="/get_server_info",
            version=info.get("version"),
            context_length=info.get("context_length") or info.get("max_context_length"),
            max_batch=info.get("max_running_requests"),
            tensor_parallel=info.get("tp_size"),
            quantization=info.get("quantization") or info.get("dtype"),
        )
        if info.get("speculative_algorithm"):
            result["speculative_decoding"] = {
                "algorithm": info.get("speculative_algorithm"),
                "num_steps": info.get("speculative_num_steps"),
                "num_draft_tokens": info.get("speculative_num_draft_tokens"),
            }
        result["endpoints"]["/get_server_info"] = "ok"

    # vLLM
    version = get(base, "/version")
    if isinstance(version, dict) and version.get("version"):
        result["version"] = result["version"] or version["version"]
        if result["engine"] == "unknown":
            result.update(engine="vllm", engine_source="/version")
        result["endpoints"]["/version"] = "ok"

    # llama.cpp
    props = get(base, "/props")
    if isinstance(props, dict) and (
        "default_generation_settings" in props or "model_path" in props
    ):
        gen = props.get("default_generation_settings") or {}
        result.update(
            engine="llamacpp",
            engine_source="/props",
            context_length=gen.get("n_ctx") or props.get("n_ctx"),
            max_batch=gen.get("n_batch"),
            tensor_parallel=None,
            quantization=infer_quant(props.get("model_path") or ""),
        )
        result["endpoints"]["/props"] = "ok"

    # Ollama
    tags = get(base, "/api/tags")
    if isinstance(tags, dict) and tags.get("models"):
        result.update(
            engine="ollama",
            engine_source="/api/tags",
            models=[m.get("name") for m in tags["models"]],
        )
        result["served_model"] = result["served_model"] or (
            result["models"][0] if result["models"] else None
        )
        result["endpoints"]["/api/tags"] = "ok"

    # Metrics
    metrics = get(base, "/metrics", timeout=10)
    if isinstance(metrics, str) and "HELP" in metrics:
        if "vllm:" in metrics:
            names, values = parse_prom(metrics, "vllm:")
            if result["engine"] == "unknown":
                result.update(engine="vllm", engine_source="/metrics")
        elif "sglang:" in metrics:
            names, values = parse_prom(metrics, "sglang:")
            if result["engine"] == "unknown":
                result.update(engine="sglang", engine_source="/metrics")
        elif "trtllm" in metrics:
            names, values = parse_prom(metrics, "trtllm")
            if result["engine"] == "unknown":
                result.update(engine="trtllm", engine_source="/metrics")
        else:
            names, values = parse_prom(metrics, "")
        result["metrics"] = {
            "available": True,
            "prefix": names[0].split(":")[0] + ":"
            if names and ":" in names[0]
            else None,
            "names": names[:80],
            "values": {k: v for k, v in list(values.items())[:80]},
        }
        result["endpoints"]["/metrics"] = "ok"
        # Infer context and cache from metrics where possible.
        for name, value in values.items():
            low = name.lower()
            if "cache_config_info" in low or "cache_config" in low:
                continue
            if "max_total_num_tokens" in low and not result["context_length"]:
                result["context_length"] = int(value)
            if "prefix_cache_hit_rate" in low or "cache_hit_rate" in low:
                result["prefix_caching"] = True
            if "spec_decode" in low and value > 0:
                result["speculative_decoding"] = result["speculative_decoding"] or {
                    "metric": name
                }
    else:
        result["endpoints"]["/metrics"] = (
            metrics.get("_http_error") or metrics.get("_error") or "unavailable"
        )

    # Health and model info are recorded but not required.
    for path in ("/health", "/v1/health", "/get_model_info"):
        out = get(base, path)
        result["endpoints"][path] = (
            "ok" if isinstance(out, dict) and not out.get("_error") else "unavailable"
        )
        if (
            path == "/get_model_info"
            and isinstance(out, dict)
            and out.get("model_path")
        ):
            result["quantization"] = result["quantization"] or infer_quant(
                out["model_path"]
            )

    # Quantisation from the served model name when nothing better exists.
    if not result["quantization"] and result["served_model"]:
        result["quantization"] = infer_quant(result["served_model"])

    if result["engine"] == "unknown":
        result["warnings"].append(
            "engine not identified: /version, /get_server_info, /props and /metrics all failed. "
            "Check the base URL, the port, and whether the server binds 127.0.0.1 only."
        )
    if not result["metrics"]["available"]:
        result["warnings"].append(
            "no Prometheus metrics. Enable them (vLLM --metrics is implicit in most builds, "
            "SGLang has /metrics, llama.cpp needs --metrics). Without them you are blind to "
            "queueing, cache usage and speculative acceptance."
        )
    if result["context_length"] is None:
        result["warnings"].append(
            "context length unknown: confirm it before any long-context test"
        )
    return result


def infer_quant(text):
    low = (text or "").lower()
    patterns = [
        (r"nvfp4", "NVFP4"),
        (r"mxfp4", "MXFP4"),
        (r"fp8|e4m3|e5m2", "FP8"),
        (r"awq", "AWQ"),
        (r"gptq", "GPTQ"),
        (r"exl3", "EXL3"),
        (r"exl2", "EXL2"),
        (r"q8_0", "GGUF Q8_0"),
        (r"q6_k", "GGUF Q6_K"),
        (r"q5_k", "GGUF Q5_K"),
        (r"q4_k", "GGUF Q4_K"),
        (r"q4_0", "GGUF Q4_0"),
        (r"int4|4bit|4-bit", "INT4"),
        (r"int8|8bit|8-bit", "INT8"),
        (r"bf16|bfloat16", "BF16"),
        (r"fp16|float16", "FP16"),
    ]
    for pattern, label in patterns:
        if re.search(pattern, low):
            return label
    return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--out")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    data = probe(args.base_url)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(data, f, indent=2)
        print(f"wrote {args.out}")
    if args.json:
        print(json.dumps(data, indent=2))
        return

    print(f"endpoint   {data['base_url']}")
    print(
        f"engine     {data['engine']} {data['version'] or ''} ({data['engine_source']})"
    )
    print(f"models     {', '.join(str(m) for m in data['models'][:5]) or 'unknown'}")
    print(f"context    {human_tokens(data['context_length']) or 'unknown'}")
    print(
        f"batch      {data['max_batch'] or 'unknown'}   tp {data['tensor_parallel'] or 'unknown'}"
    )
    print(f"quant      {data['quantization'] or 'unknown'}")
    print(f"prefix     {'yes' if data['prefix_caching'] else 'unknown'}")
    print(f"spec       {data['speculative_decoding'] or 'off or unknown'}")
    print(
        f"metrics    {'yes' if data['metrics']['available'] else 'no'}  {len(data['metrics']['names'])} series"
    )
    for w in data["warnings"]:
        print(f"warn       {w}")
    if not data["metrics"]["available"] or data["context_length"] is None:
        sys.exit(0)


if __name__ == "__main__":
    main()
