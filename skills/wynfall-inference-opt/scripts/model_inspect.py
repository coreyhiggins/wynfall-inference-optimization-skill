#!/usr/bin/env python3
"""Inspect a model's real tensor sizes and produce the input ceiling.py needs.

  python3 model_inspect.py --path /models/Qwen3-30B-A3B --out model.json
  python3 model_inspect.py --hf Qwen/Qwen3-30B-A3B-Instruct --out model.json
  python3 model_inspect.py --gguf model-Q4_K_M.gguf --out model.json

Reads config.json plus the safetensors headers (local, or over HTTP range from
the Hugging Face Hub), or a local GGUF file header. Reports exact bytes per
component: dense weights, routed experts, LM head, embeddings and KV bytes per
token, plus the quantization of the checkpoint.

This matters because "params x bits" is wrong for quantized checkpoints, the
naive KV formula is 10-60x wrong for MLA and hybrid models, and GGUF tensor
offsets are exact where shape arithmetic is not.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import urllib.error
import urllib.request

SCHEMA = 1
DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E4M3FN": 1,
    "FP8": 1,
    "UINT8": 1,
    "INT8": 1,
    "U16": 2,
    "U32": 4,
    "U64": 8,
}

# ggml types: id -> (name, bytes per element or per block, elements per block).
# Block-quantized types carry their scale/metadata in the block, so the
# elements-per-block form is the only honest way to size them.
GGML_TYPES = {
    0: ("F32", 4, 1),
    1: ("F16", 2, 1),
    2: ("Q4_0", 18, 32),
    3: ("Q4_1", 30, 32),
    6: ("Q5_0", 22, 32),
    7: ("Q5_1", 30, 32),
    8: ("Q8_0", 34, 32),
    9: ("Q8_1", 36, 32),
    10: ("Q2_K", 84, 256),
    11: ("Q3_K", 110, 256),
    12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256),
    15: ("Q8_K", 292, 256),
    16: ("IQ2_XXS", 66, 256),
    17: ("IQ2_XS", 74, 256),
    18: ("IQ3_XXS", 50, 256),
    19: ("IQ1_S", 50, 256),
    20: ("IQ4_NL", 18, 32),
    21: ("IQ3_S", 110, 256),
    22: ("IQ2_S", 82, 256),
    23: ("IQ4_XS", 136, 256),
    24: ("I8", 1, 1),
    25: ("I16", 2, 1),
    26: ("I32", 4, 1),
    27: ("I64", 8, 1),
    28: ("F64", 8, 1),
    29: ("IQ1_M", 56, 256),
    30: ("BF16", 2, 1),
    31: ("Q4_K_M", 144, 256),
    32: ("TQ1_0", 54, 256),
    33: ("TQ2_0", 66, 256),
    34: ("MXFP4", 17, 32),
    35: ("IQ1_SN", 50, 256),
    36: ("IQ2_SN", 66, 256),
    39: ("TQ1_0", 54, 256),
    40: ("BF16", 2, 1),
    42: ("TQ2_0", 66, 256),
}
TQ_TYPES = {"TQ1_0", "TQ2_0", "MXFP4"}


def http_get(url, headers=None, timeout=30):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def hf_headers():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def hf_url(repo, rev, path):
    return f"https://huggingface.co/{repo}/resolve/{rev}/{path}"


def read_local_config(path):
    with open(os.path.join(path, "config.json")) as f:
        return json.load(f)


def local_shards(path, cfg):
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            index = json.load(f)
        return sorted(set(index.get("weight_map", {}).values())), index.get(
            "metadata", {}
        )
    names = [n for n in os.listdir(path) if n.endswith(".safetensors")]
    return sorted(names), {}


def local_header(path, shard):
    full = os.path.join(path, shard)
    with open(full, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length).decode("utf-8"))
    return header


def hf_config(repo, rev):
    return json.loads(http_get(hf_url(repo, rev, "config.json"), hf_headers()))


def hf_shards(repo, rev):
    try:
        index = json.loads(
            http_get(hf_url(repo, rev, "model.safetensors.index.json"), hf_headers())
        )
        return sorted(set(index.get("weight_map", {}).values()))
    except Exception:
        try:
            info = json.loads(
                http_get(
                    f"https://huggingface.co/api/models/{repo}/tree/{rev}", hf_headers()
                )
            )
            return sorted(
                e["path"] for e in info if e.get("path", "").endswith(".safetensors")
            )
        except Exception:
            return []


def hf_header(repo, rev, shard):
    """Fetch only the safetensors header with HTTP range requests."""
    url = hf_url(repo, rev, shard)
    head = http_get(url, {**hf_headers(), "Range": "bytes=0-7"})
    if len(head) < 8:
        raise ValueError("short range response")
    (length,) = struct.unpack("<Q", head[:8])
    if length > 64 * 1024 * 1024:
        raise ValueError(f"implausible header length {length}")
    body = http_get(url, {**hf_headers(), "Range": f"bytes=8-{8 + length - 1}"})
    return json.loads(body.decode("utf-8"))


def tensor_bytes(header):
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        # data_offsets are exact for packed and custom quantised dtypes, where
        # shape x dtype size would be wrong.
        offsets = info.get("data_offsets")
        if isinstance(offsets, list) and len(offsets) == 2:
            out[name] = int(offsets[1]) - int(offsets[0])
            continue
        dtype = info.get("dtype", "F16")
        shape = info.get("shape") or []
        n = 1
        for d in shape:
            n *= int(d)
        out[name] = n * DTYPE_BYTES.get(dtype, 2)
    return out


def gguf_read_string(f):
    (length,) = struct.unpack("<Q", f.read(8))
    if length > 256 * 1024 * 1024:
        raise ValueError(f"implausible GGUF string length {length}")
    return f.read(length).decode("utf-8", "replace")


def gguf_read_value(f, vtype):
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?"}.get(
        vtype
    )
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype == 8:
        return gguf_read_string(f)
    if vtype == 9:  # ARRAY: element type then count, in that order in the file
        (elem_type,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if count > 10_000_000:
            raise ValueError(f"implausible GGUF array count {count}")
        return [gguf_read_value(f, elem_type) for _ in range(count)]
    if 0 <= vtype <= 12 and vtype in sizes:
        if vtype == 10:  # UINT64
            return struct.unpack("<Q", f.read(8))[0]
        if vtype == 11:  # INT64
            return struct.unpack("<q", f.read(8))[0]
        if vtype == 12:  # FLOAT64
            return struct.unpack("<d", f.read(8))[0]
        return struct.unpack(fmt, f.read(sizes[vtype]))[0] if fmt else None
    raise ValueError(f"unsupported GGUF metadata value type {vtype}")


def read_gguf(path):
    """Return (metadata, tensors) where each tensor is {name, dims, type, offset}."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic not in (b"GGUF", b"GGMJ"):
            raise SystemExit(f"{path} is not a GGUF file")
        (version,) = struct.unpack("<I", f.read(4))
        if version < 2:
            raise SystemExit(f"unsupported GGUF version {version} in {path}")
        (n_tensors,) = struct.unpack("<Q", f.read(8))
        (n_kv,) = struct.unpack("<Q", f.read(8))
        meta = {}
        for _ in range(n_kv):
            key = gguf_read_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            meta[key] = gguf_read_value(f, vtype)
        tensors = []
        for _ in range(n_tensors):
            name = gguf_read_string(f)
            (ndims,) = struct.unpack("<I", f.read(4))
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndims)]
            (ttype,) = struct.unpack("<I", f.read(4))
            (offset,) = struct.unpack("<Q", f.read(8))
            tensors.append(
                {"name": name, "dims": dims, "type": ttype, "offset": offset}
            )
    return meta, tensors


def gguf_tensor_bytes(tensors, file_size):
    """Exact bytes per tensor from sorted offsets, falling back to block math.

    Offsets are relative to the data start, so sort by offset and take the span
    to the next tensor. The last tensor runs to the end of the file.
    """
    ordered = sorted(tensors, key=lambda t: t["offset"])
    sizes = {}
    types = {}
    for i, t in enumerate(ordered):
        nxt = ordered[i + 1]["offset"] if i + 1 < len(ordered) else None
        name = t["name"]
        types[name] = GGML_TYPES.get(t["type"], (f"type{t['type']}", 2, 1))[0]
        count = 1
        for d in t["dims"]:
            count *= int(d)
        _label, per, block = GGML_TYPES.get(t["type"], ("?", 2, 1))
        exact = (count // block) * per if block > 1 else count * per
        if nxt is not None and nxt > t["offset"]:
            span = nxt - t["offset"]
            # Alignment padding can inflate a span; trust the smaller honest size.
            sizes[name] = min(span, exact) if exact else span
            if sizes[name] <= 0:
                sizes[name] = exact
        else:
            sizes[name] = exact
    return sizes, types


def gguf_config(meta):
    def g(*keys, default=None):
        for key in keys:
            if key in meta and meta[key] is not None:
                return meta[key]
        return default

    def gi(*keys, default=0):
        value = g(*keys, default=default)
        if isinstance(value, list):
            value = value[0] if value else default
        try:
            return int(value)
        except (TypeError, ValueError):
            return int(default or 0)

    arch = str(g("general.architecture", default="gguf"))
    prefix = arch + "."
    n_layer = gi(prefix + "block_count", "llama.block_count")
    hidden = gi(prefix + "embedding_length", "llama.embedding_length")
    n_head = gi(prefix + "attention.head_count", "llama.attention.head_count")
    n_kv = (
        gi(
            prefix + "attention.head_count_kv",
            "llama.attention.head_count_kv",
            default=n_head,
        )
        or n_head
    )
    head_dim = gi(prefix + "attention.key_length", "llama.attention.key_length") or (
        hidden // n_head if n_head else 0
    )
    n_experts = gi(prefix + "expert_count", "llama.expert_count")
    top_k = gi(prefix + "expert_used_count", "llama.expert_used_count")
    full_layers = gi(prefix + "full_attention_interval")
    if full_layers:
        attn_layers = max(1, (n_layer + full_layers - 1) // full_layers)
    else:
        attn_layers = n_layer
    return {
        "architectures": [str(g("general.name", default=arch))],
        "model_type": arch,
        "num_hidden_layers": n_layer,
        "hidden_size": hidden,
        "num_attention_heads": n_head,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "attn_layers_gguf": attn_layers,
        "num_experts": n_experts,
        "num_experts_per_tok": top_k,
        "vocab_size": gi(prefix + "vocab_size", "llama.vocab_size") or None,
        "max_position_embeddings": gi(prefix + "context_length", "llama.context_length")
        or None,
        "kv_lora_rank": gi(prefix + "attention.kv_lora_rank"),
        "qk_rope_head_dim": gi(prefix + "attention.qk_rope_head_dim"),
    }


def tensor_elems_from_header(header):
    elems = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        n = 1
        for d in info.get("shape") or []:
            n *= int(d)
        elems[name] = n
    return elems


def dominant_quantization(types, sizes=None):
    """The quantization of a file: bytes-weighted when sizes are available.

    Many small F32 norms and biases outnumber a handful of huge quantized expert
    tensors, so a plain count votes for F32 on almost every GGUF. Weight by
    bytes, and only call it dominant when one type holds at least half the file.
    """
    if not types:
        return None
    if sizes:
        totals = {}
        for name, label in types.items():
            totals[label] = totals.get(label, 0) + sizes.get(name, 0)
        whole = sum(totals.values()) or 1
        label, amount = max(totals.items(), key=lambda kv: kv[1])
        if amount >= whole // 2:
            return label
        return None
    counts = {}
    for label in types.values():
        counts[label] = counts.get(label, 0) + 1
    label, count = max(counts.items(), key=lambda kv: kv[1])
    return label if count >= max(1, len(types) // 2) else None


# Backwards-compatible alias.
def dominant_type(types, sizes=None):
    return dominant_quantization(types, sizes)


def infer_quant_from_name(text):
    low = (text or "").lower()
    for label in (
        "NVFP4",
        "MXFP4",
        "TQ2_0",
        "TQ1_0",
        "Q2_K_XL",
        "Q2_K",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ1_M",
        "IQ1_S",
        "IQ3_XXS",
        "IQ3_S",
        "IQ4_NL",
        "IQ4_XS",
        "FP8",
        "E4M3",
        "E5M2",
        "AWQ",
        "GPTQ",
        "EXL3",
        "EXL2",
        "Q8_0",
        "Q8_K",
        "Q6_K",
        "Q5_K",
        "Q5_K_M",
        "Q5_K_S",
        "Q4_K_M",
        "Q4_K_S",
        "Q4_K",
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q3_K",
        "Q3_K_L",
        "Q3_K_M",
        "Q3_K_S",
        "BF16",
        "FP16",
        "INT8",
        "INT4",
    ):
        if label.lower() in low:
            return label
    return None


def is_expert(name):
    low = name.lower()
    if any(k in low for k in ("router", "shared_expert", "shared_experts")):
        return False
    # GGUF stacks routed experts into one tensor: ffn_gate_exps / ffn_up_exps /
    # ffn_down_exps. Safetensors names them experts.N. or expert_N.
    markers = (
        "experts.",
        ".experts",
        "expert_",
        "_exps",
        "exp.weight",
        "expert.weight",
    )
    if any(m in low for m in markers):
        return True
    if "ffn_gate" in low and "gate.weight" not in low and "gate_exps" not in low:
        return False
    return False


def classify(sizes):
    total = sum(sizes.values())
    experts = sum(b for n, b in sizes.items() if is_expert(n))
    lm_head = sum(b for n, b in sizes.items() if "lm_head" in n or n == "output.weight")
    embed = sum(
        b
        for n, b in sizes.items()
        if "token_embd" in n or "embed_tokens" in n or "wte.weight" in n
    )
    dense = total - experts - lm_head - embed
    return {
        "total_bytes": total,
        "dense_bytes": dense,
        "expert_bytes": experts,
        "lm_head_bytes": lm_head,
        "embed_bytes": embed,
    }


def element_count(header):
    out = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        shape = info.get("shape") or []
        n = 1
        for d in shape:
            n *= int(d)
        out += n
    return out


def pick(cfg, *keys, default=None):
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return default


def derive(cfg, byte_classes, elems, source, notes, quantization=None, extra=None):
    n_layers = int(
        pick(cfg, "num_hidden_layers", "n_layer", "num_layers", default=0) or 0
    )
    hidden = int(pick(cfg, "hidden_size", "n_embd", "d_model", default=0) or 0)
    n_heads = int(pick(cfg, "num_attention_heads", "n_head", default=0) or 0)
    n_kv = int(
        pick(cfg, "num_key_value_heads", "num_kv_heads", default=n_heads) or n_heads
    )
    head_dim = int(
        pick(cfg, "head_dim", default=(hidden // n_heads if n_heads else 0)) or 0
    )
    n_experts = int(
        pick(
            cfg,
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "moe_num_experts",
            default=0,
        )
        or 0
    )
    top_k = int(
        pick(
            cfg,
            "num_experts_per_tok",
            "moe_top_k",
            "num_selected_experts",
            "top_k_experts",
            default=0,
        )
        or 0
    )
    if not n_experts:
        # Some configs nest the MoE block.
        for key in ("moe_config", "expert_config", "text_config"):
            sub = cfg.get(key)
            if isinstance(sub, dict):
                n_experts = int(
                    pick(sub, "num_experts", "num_local_experts", default=0) or 0
                )
                top_k = top_k or int(
                    pick(sub, "num_experts_per_tok", "top_k", default=0) or 0
                )
                if n_experts:
                    break

    layer_types = cfg.get("layer_types") or cfg.get("layer_type") or []
    full_attn_layers = int(cfg.get("attn_layers_gguf") or 0) or n_layers
    if isinstance(layer_types, list) and layer_types:
        full_attn_layers = sum(
            1
            for t in layer_types
            if "full" in str(t).lower() or "attention" == str(t).lower()
        )
        if full_attn_layers == 0:
            full_attn_layers = n_layers
            notes.append(
                "layer_types present but no full-attention layer identified; assumed all layers keep KV"
            )

    kv_lora_rank = int(pick(cfg, "kv_lora_rank", default=0) or 0)
    qk_rope = int(pick(cfg, "qk_rope_head_dim", "rope_head_dim", default=0) or 0)
    kv_bytes_elem = 2  # BF16 default; override with --kv-bytes
    if kv_lora_rank:
        kv_per_token = full_attn_layers * (kv_lora_rank + qk_rope) * kv_bytes_elem
        kv_source = "MLA: layers x (kv_lora_rank + qk_rope_head_dim) x bytes"
    else:
        kv_per_token = full_attn_layers * 2 * n_kv * head_dim * kv_bytes_elem
        kv_source = "GQA/MHA: kv_layers x 2 x kv_heads x head_dim x bytes"

    # Active parameters: dense + routed share of experts + lm head.
    expert_elems = 0
    other_elems = 0
    embed_elems = 0
    for name, count in elems.items():
        if is_expert(name):
            expert_elems += count
        elif "token_embd" in name or "embed_tokens" in name or "wte.weight" in name:
            embed_elems += count
        elif (
            name.startswith("output.weight")
            or name == "output.weight"
            or "lm_head" in name
        ):
            other_elems += count
        else:
            other_elems += count
    routed = (top_k / n_experts) if n_experts and top_k else 0.0

    # A tied model reuses the embedding matrix as the output projection, so it is
    # read every token even though there is no lm_head tensor in the checkpoint.
    tied = bool(cfg.get("tie_word_embeddings", False))
    lm_head_source = "checkpoint"
    if tied and byte_classes["lm_head_bytes"] == 0 and byte_classes["embed_bytes"] > 0:
        byte_classes["lm_head_bytes"] = byte_classes["embed_bytes"]
        lm_head_source = "tied to embed_tokens"
    active_elems = other_elems + expert_elems * routed + (embed_elems if tied else 0)
    active_b = active_elems / 1e9
    total_b = sum(elems.values()) / 1e9

    out = {
        "schema": SCHEMA,
        "source": source,
        "architecture": pick(cfg, "architectures", default=[cfg.get("model_type")])[0]
        if isinstance(pick(cfg, "architectures", default=[]), list)
        and pick(cfg, "architectures", default=[])
        else cfg.get("model_type"),
        "model_type": cfg.get("model_type"),
        "layers": n_layers,
        "hidden_size": hidden,
        "attn_heads": n_heads,
        "kv_heads": n_kv,
        "head_dim": head_dim,
        "attn_layers": full_attn_layers,
        "n_experts": n_experts,
        "top_k": top_k,
        "vocab_size": pick(cfg, "vocab_size", default=None),
        "max_position_embeddings": pick(
            cfg, "max_position_embeddings", "n_positions", default=None
        ),
        "tie_word_embeddings": bool(cfg.get("tie_word_embeddings", False)),
        "params_b": round(total_b, 3),
        "active_params_b": round(active_b, 4),
        "total_bytes": byte_classes["total_bytes"],
        "dense_gb": round(byte_classes["dense_bytes"] / 1e9, 3),
        "experts_gb": round(byte_classes["expert_bytes"] / 1e9, 3),
        "lm_head_gb": round(byte_classes["lm_head_bytes"] / 1e9, 3),
        "lm_head_source": lm_head_source,
        "embed_gb": round(byte_classes["embed_bytes"] / 1e9, 3),
        "total_gb": round(byte_classes["total_bytes"] / 1e9, 3),
        "kv_bytes_per_token": kv_per_token,
        "kv_bytes_per_token_source": kv_source,
        "kv_bytes_per_elem": kv_bytes_elem,
        "quantization": quantization,
        "notes": notes,
    }
    if extra:
        out.update(extra)
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--path", help="local model directory")
    src.add_argument("--hf", help="Hugging Face repo id, e.g. Qwen/Qwen3-30B-A3B")
    src.add_argument("--gguf", help="local .gguf file")
    ap.add_argument("--revision", default="main")
    ap.add_argument(
        "--kv-bytes",
        type=int,
        default=2,
        help="bytes per KV element: 2 BF16, 1 FP8 (default 2)",
    )
    ap.add_argument("--out")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    notes = []
    sizes = {}
    elems = {}
    quantization = None
    extra = {}
    shard_count = 0
    try:
        if args.gguf:
            meta, tensors = read_gguf(args.gguf)
            cfg = gguf_config(meta)
            file_size = os.path.getsize(args.gguf)
            sizes, types = gguf_tensor_bytes(tensors, file_size)
            quantization = dominant_type(types, sizes) or infer_quant_from_name(
                args.gguf
            )
            for t in tensors:
                n = 1
                for d in t["dims"]:
                    n *= int(d)
                # Dims already count weights, including the stacked expert axis.
                # Do not divide by the quant block size: that would under-count
                # a 26B model as under 1B.
                elems[t["name"]] = n
            source = args.gguf
            extra = {
                "file_format": "gguf",
                "file_bytes": file_size,
                "general_architecture": meta.get("general.architecture"),
                "general_name": meta.get("general.name"),
                "quantization_level": meta.get("general.quantization_version"),
                "tensor_types": sorted(set(types.values())),
            }
            if cfg.get("attn_layers_gguf"):
                extra["attn_layers_source"] = "full_attention_interval"
        elif args.path:
            cfg = read_local_config(args.path)
            shards, meta = local_shards(args.path, cfg)
            if not shards:
                raise SystemExit(f"no .safetensors found in {args.path}")
            for shard in shards:
                header = local_header(args.path, shard)
                sizes.update(tensor_bytes(header))
                elems.update(tensor_elems_from_header(header))
            source = args.path
            shard_count = len(shards) if "shards" in dir() else 0
        else:
            cfg = hf_config(args.hf, args.revision)
            shards = hf_shards(args.hf, args.revision)
            if not shards:
                raise SystemExit(f"no .safetensors shards found for {args.hf}")
            for shard in shards:
                header = hf_header(args.hf, args.revision, shard)
                sizes.update(tensor_bytes(header))
                elems.update(tensor_elems_from_header(header))
            source = f"hf://{args.hf}@{args.revision}"
            shard_count = len(shards)
    except urllib.error.HTTPError as e:
        raise SystemExit(
            f"HTTP {e.code} fetching model metadata. For a gated model set HF_TOKEN."
        )
    except Exception as e:
        raise SystemExit(f"failed to inspect model: {type(e).__name__}: {e}")

    if not quantization and source:
        quantization = infer_quant_from_name(
            str(args.gguf or "") + " " + str(cfg.get("architectures", ""))
        )
    classes = classify(sizes)
    data = derive(
        cfg, classes, elems, source, notes, quantization=quantization, extra=extra
    )
    data["kv_bytes_per_elem"] = args.kv_bytes
    if args.kv_bytes != 2:
        data["kv_bytes_per_token"] = int(data["kv_bytes_per_token"] / 2 * args.kv_bytes)
        data["kv_bytes_per_token_source"] += f" at {args.kv_bytes} byte per element"
    data["shards"] = shard_count

    if args.out:
        with open(args.out, "w") as f:
            json.dump(data, f, indent=2)
        print(f"wrote {args.out}")
    if args.json:
        print(json.dumps(data, indent=2))
        return

    print(
        f"model       {data['architecture']}  {data['params_b']}B total, {data['active_params_b']}B active"
    )
    print(
        f"layers      {data['layers']} ({data['attn_layers']} full attention), heads {data['attn_heads']}, kv {data['kv_heads']}, dim {data['head_dim']}"
    )
    if data["n_experts"]:
        print(f"experts     {data['n_experts']} top-{data['top_k']}")
    print(
        f"bytes       dense {data['dense_gb']} GB + experts {data['experts_gb']} GB + lm_head {data['lm_head_gb']} GB = {data['total_gb']} GB"
    )
    if data.get("quantization"):
        print(f"quant       {data['quantization']}")
    print(
        f"KV          {data['kv_bytes_per_token']} B/token ({data['kv_bytes_per_token_source']})"
    )
    print(
        f"            {data['kv_bytes_per_token'] * 262144 / 1e9:.2f} GB per 256K stream"
    )
    for note in data["notes"]:
        print(f"note        {note}")
    print(
        f"\nnext: python3 ceiling.py {args.out or 'model.json'} hardware.json --brief brief.json"
    )


if __name__ == "__main__":
    main()
