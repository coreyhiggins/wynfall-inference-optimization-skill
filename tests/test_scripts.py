#!/usr/bin/env python3
"""Offline test suite for the harness scripts. Runs against a local mock server.

python3 tests/test_scripts.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "skills", "wynfall-inference-opt", "scripts")
EXAMPLES = os.path.join(ROOT, "skills", "wynfall-inference-opt", "examples")

sys.path.insert(0, HERE)
from mock_server import serve  # noqa: E402


def run(script, *args, cwd=None, expect=0):
    proc = subprocess.run(
        [sys.executable, os.path.join(SCRIPTS, script), *args],
        capture_output=True,
        text=True,
        cwd=cwd or ROOT,
        timeout=300,
    )
    if expect is not None and proc.returncode != expect:
        raise AssertionError(
            f"{script} exited {proc.returncode} (expected {expect})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def write_safetensors(path, tensors):
    """tensors: list of (name, dtype, shape)."""
    header = {}
    offset = 0
    for name, dtype, shape in tensors:
        size = 1
        for d in shape:
            size *= d
        nbytes = size * (2 if dtype in ("F16", "BF16") else 4)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(b"\0" * 16)


class CeilingTests(unittest.TestCase):
    def test_qwen4_sparse_example(self):
        path = os.path.join(EXAMPLES, "ceiling-qwen4-35b-a3b-h100.json")
        proc = run("ceiling.py", path, "--json")
        data = json.loads(proc.stdout)
        self.assertEqual(data["schema"], 2)
        self.assertEqual(data["assumptions"]["sparse_attn_token_cap"], 2048)
        self.assertEqual(data["assumptions"]["mfu"], 0.45)
        self.assertEqual(data["capacity"][2]["per_stream_gib"], 3.0)
        c1 = [r for r in data["decode"] if r["concurrency"] == 1 and r["drafts"] == 0][
            0
        ]
        # Sparse attention: reading 256K stored tokens costs the same as 4K.
        self.assertEqual(c1["by_context"]["262144"], c1["by_context"]["4096"])
        # MTP pays at c1 and loses at c32 in this model, because draft cost is
        # charged per stream.
        m_c1 = [
            r for r in data["decode"] if r["concurrency"] == 1 and r["drafts"] == 3
        ][0]
        m_c32 = [
            r for r in data["decode"] if r["concurrency"] == 32 and r["drafts"] == 3
        ][0]
        base_c1 = c1["by_context"]["4096"]
        base_c32 = [
            r for r in data["decode"] if r["concurrency"] == 32 and r["drafts"] == 0
        ][0]["by_context"]["4096"]
        self.assertGreater(m_c1["by_context"]["4096"], base_c1)
        self.assertLess(m_c32["by_context"]["4096"], base_c32)

    def test_ceiling_units_and_per_stream_state(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "model.json")
            # Reading a 1 GB tied matrix at 100 GB/s costs 10 ms.
            path.write_text(json.dumps({"lm_head_source": "tied to embed_tokens",
                "lm_head_gb": 1, "embed_gb": 1, "bandwidth_gbs": 100, "contexts": [4096]}))
            data = json.loads(run("ceiling.py", str(path), "--json", "--bw-efficiency", "1").stdout)
            self.assertEqual(data["decode"][0]["by_context"]["4096"], 100)
            self.assertIsNone(data["prefill"][0]["tok_s"])
            cfg = json.loads(path.read_text())
            cfg.update(state_gb=1.073741824, kv_bytes_per_token=262144, cap_gib=7.1)
            path.write_text(json.dumps(cfg))
            data = json.loads(run("ceiling.py", str(path), "--json").stdout)
            self.assertEqual(data["capacity"][0]["streams"], 2)
            self.assertEqual(data["capacity"][0]["per_stream_gib"], 2)
            self.assertAlmostEqual(data["capacity"][0]["usable_gib"], 4.17)

    def test_draft_residency_changes_capacity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "model.json")
            model = {"cap_gib": 10, "runtime_gib": 2, "contexts": [4096],
                     "kv_bytes_per_token": 262144}
            path.write_text(json.dumps(model))
            base = json.loads(run("ceiling.py", str(path), "--json").stdout)
            self.assertIn("target only", base["assumptions"]["capacity_scope"])
            self.assertEqual(base["capacity"][0]["streams"], 8)
            model["draft_kv_bytes_per_token"] = 262144
            path.write_text(json.dumps(model))
            trial = json.loads(run("ceiling.py", str(path), "--json", "--draft-reserve-gib", "2").stdout)
            self.assertEqual(trial["capacity"][0]["streams"], 3)
            self.assertEqual(trial["capacity"][0]["per_stream_gib"], 2)

    def test_brief_verdict(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(
                {
                    "memory_cap_gib": 80,
                    "context_required": 262144,
                    "concurrency_required": 4,
                    "targets": {"c1_decode": 900, "prefill_32768": 500},
                },
                f,
            )
            brief = f.name
        try:
            proc = run(
                "ceiling.py",
                os.path.join(EXAMPLES, "ceiling-qwen4-35b-a3b-h100.json"),
                "--brief",
                brief,
                "--json",
            )
            data = json.loads(proc.stdout)
            verdicts = {v["target"]: v for v in data["verdicts"]}
            self.assertIn("c1_decode", verdicts)
            self.assertEqual(verdicts["c1_decode"]["context"], 262144)
            verdict = verdicts["c1_decode"]
            self.assertEqual(verdict["feasible"], verdict["percent_of_ceiling"] <= 100)
            self.assertIn("capacity", verdicts)
        finally:
            os.unlink(brief)

    def test_mla_kv_is_not_naive(self):
        # The naive GQA formula for this shape would be 61 x 2 x 128 x 128 x 1.
        naive = 61 * 2 * 128 * 128
        mla = 61 * (512 + 64)
        self.assertLess(mla * 10, naive)

    def test_capacity_reports_weights_exceeding_cap(self):
        proc = run(
            "ceiling.py",
            os.path.join(EXAMPLES, "ceiling-qwen4-35b-a3b-h100.json"),
            "--cap-gib",
            "8",
            "--json",
        )
        data = json.loads(proc.stdout)
        rows = data["capacity"]
        self.assertTrue(rows)
        self.assertTrue(all(r["streams"] == 0.0 for r in rows))


def gguf_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, meta, tensors):
    """meta: list of (key, type, value). tensors: list of (name, dims, type).

    GGUF layout: magic, version, tensor count, kv count, metadata, tensor infos,
    padding to alignment, tensor data. Offsets are relative to the data start.
    """
    out = bytearray()
    out += (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", len(tensors))
        + struct.pack("<Q", len(meta))
    )
    for key, vtype, value in meta:
        out += gguf_string(key) + struct.pack("<I", vtype)
        if vtype == 8:
            out += gguf_string(value)
        elif vtype == 9:
            elem_type, items = value
            out += struct.pack("<I", elem_type) + struct.pack("<Q", len(items))
            for item in items:
                if elem_type == 8:
                    out += gguf_string(item)
                elif elem_type == 4:
                    out += struct.pack("<I", item)
                elif elem_type == 7:
                    out += struct.pack("<?", item)
                else:
                    raise ValueError(elem_type)
        elif vtype == 4:
            out += struct.pack("<I", value)
        elif vtype == 5:
            out += struct.pack("<i", value)
        elif vtype == 7:
            out += struct.pack("<?", value)
        elif vtype == 6:
            out += struct.pack("<f", value)
        else:
            raise ValueError(vtype)
    alignment = 32
    for key, _vtype, value in meta:
        if key.endswith("general.alignment"):
            alignment = int(value)
    header = bytearray(out)
    sizes = []
    offsets = []
    cursor = 0
    for _name, dims, ttype in tensors:
        count = 1
        for d in dims:
            count *= int(d)
        _label, per, block = {
            2: ("Q4_0", 18, 32),
            0: ("F32", 4, 1),
            30: ("BF16", 2, 1),
        }.get(ttype, ("?", 2, 1))
        size = (count // block) * per if block > 1 else count * per
        sizes.append(size)
        offsets.append(cursor)
        cursor += ((size + alignment - 1) // alignment) * alignment
    for (name, dims, ttype), offset in zip(tensors, offsets):
        header += gguf_string(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<I", ttype) + struct.pack("<Q", offset)
    data_start = (len(header) + alignment - 1) // alignment * alignment
    header += b"\0" * (data_start - len(header))
    total = data_start + cursor
    header += b"\0" * (total - len(header))
    with open(path, "wb") as f:
        f.write(bytes(header))


class ModelInspectTests(unittest.TestCase):
    def test_local_safetensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "architectures": ["TestForCausalLM"],
                "model_type": "test",
                "num_hidden_layers": 4,
                "hidden_size": 64,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "vocab_size": 100,
                "tie_word_embeddings": False,
            }
            Path(tmp, "config.json").write_text(json.dumps(cfg))
            tensors = [
                ("model.embed_tokens.weight", "F16", [100, 64]),
                ("lm_head.weight", "F16", [20000, 64]),
                ("model.layers.0.self_attn.q_proj.weight", "F16", [64, 64]),
                ("model.layers.0.mlp.experts.0.gate_proj.weight", "F16", [16384, 64]),
                ("model.layers.0.mlp.experts.1.gate_proj.weight", "F16", [16384, 64]),
            ]
            write_safetensors(os.path.join(tmp, "model.safetensors"), tensors)
            proc = run("model_inspect.py", "--path", tmp, "--json")
            data = json.loads(proc.stdout)
            self.assertEqual(data["n_experts"], 8)
            self.assertEqual(data["top_k"], 2)
            self.assertEqual(data["kv_bytes_per_token"], 4 * 2 * 2 * 8 * 2)
            self.assertGreater(data["experts_gb"], 0)
            self.assertGreater(data["lm_head_gb"], 0)
            self.assertGreater(data["total_gb"], 0)
            self.assertGreater(data["active_params_b"], 0)

    def test_kv_bytes_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "num_hidden_layers": 2,
                "hidden_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "tie_word_embeddings": True,
            }
            Path(tmp, "config.json").write_text(json.dumps(cfg))
            write_safetensors(
                os.path.join(tmp, "model.safetensors"),
                [("model.embed_tokens.weight", "F16", [10, 32])],
            )
            proc = run("model_inspect.py", "--path", tmp, "--kv-bytes", "1", "--json")
            data = json.loads(proc.stdout)
            self.assertEqual(data["kv_bytes_per_token"], 2 * 2 * 2 * 8 * 1)

    def test_local_gguf(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model-Q4_K_M.gguf")
            meta = [
                ("general.architecture", 8, "qwen3"),
                ("general.name", 8, "Test Qwen3"),
                ("general.alignment", 4, 32),
                ("qwen3.block_count", 4, 6),
                ("qwen3.embedding_length", 4, 64),
                ("qwen3.attention.head_count", 4, 8),
                ("qwen3.attention.head_count_kv", 4, 2),
                ("qwen3.attention.key_length", 4, 8),
                ("qwen3.context_length", 4, 32768),
                ("qwen3.expert_count", 4, 8),
                ("qwen3.expert_used_count", 4, 2),
                ("qwen3.full_attention_interval", 4, 2),
                ("qwen3.rope.freq_base", 6, 1000000.0),
                ("qwen3.tokenizer.ggml.tokens", 9, (8, ["a", "b", "c"])),
            ]
            tensors = [
                ("token_embd.weight", [128, 64], 2),
                ("output_norm.weight", [64], 0),
                ("blk.0.attn_q.weight", [512, 64], 2),
                ("blk.0.attn_k.weight", [128, 64], 2),
                ("blk.0.ffn_gate_exps.weight", [128, 64], 2),
                ("output.weight", [128, 64], 30),
            ]
            write_gguf(path, meta, tensors)
            proc = run("model_inspect.py", "--gguf", path, "--json")
            data = json.loads(proc.stdout)
            self.assertEqual(data["file_format"], "gguf")
            self.assertEqual(data["model_type"], "qwen3")
            self.assertEqual(data["layers"], 6)
            self.assertEqual(data["attn_layers"], 3)
            self.assertEqual(data["kv_heads"], 2)
            self.assertEqual(data["head_dim"], 8)
            self.assertEqual(data["n_experts"], 8)
            self.assertEqual(data["quantization"], "Q4_0")
            self.assertGreater(data["total_bytes"], 0)
            self.assertEqual(data["kv_bytes_per_token"], 3 * 2 * 2 * 8 * 2)


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = serve(0)
        cls.port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.tmp = tempfile.mkdtemp(prefix="wio-test-")
        os.makedirs(os.path.join(cls.tmp, "configs"))
        cfg = {
            "name": "mock",
            "base_url": cls.base,
            "model": "mock",
            "reps": 2,
            "concurrency": [1, 2],
            "prefill_lengths": [1024],
            "max_tokens": 64,
            "temperature": 0.0,
            "require_ac": False,
            "expect_stop": True,
        }
        Path(cls.tmp, "configs", "mock.json").write_text(json.dumps(cfg))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_server_probe(self):
        proc = run("server_probe.py", "--base-url", self.base, "--json")
        data = json.loads(proc.stdout)
        self.assertEqual(data["engine"], "vllm")
        self.assertEqual(data["served_model"], "mock")
        self.assertTrue(data["metrics"]["available"])

    def test_bench_run(self):
        proc = run(
            "bench.py",
            "run",
            os.path.join(self.tmp, "configs", "mock.json"),
            cwd=self.tmp,
        )
        rows = [
            json.loads(line)
            for line in Path(self.tmp, "ledger.jsonl").read_text().splitlines()
            if line.strip()
        ]
        row = rows[-1]
        self.assertTrue(row["ok"], row)
        self.assertGreater(row["c1_decode"], 0)
        self.assertIn("c2_aggregate", row)
        self.assertIn("prefill_1024", row)
        self.assertTrue(row["engine_metrics"]["available"])

    def test_compare_accepts_a_clear_win(self):
        path = os.path.join(self.tmp, "cmp.jsonl")
        rows = [
            {"name": "ctl", "c1_decode": 40.0, "prefill_4096": 900.0},
            {"name": "ctl", "c1_decode": 41.0, "prefill_4096": 910.0},
            {"name": "cand", "c1_decode": 55.0, "prefill_4096": 1000.0},
            {"name": "cand", "c1_decode": 54.0, "prefill_4096": 1010.0},
        ]
        with open(path, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows * 3))
        proc = run(
            "compare.py",
            "--ledger",
            path,
            "--candidate",
            "cand",
            "--controls",
            "ctl",
            "--json",
            expect=None,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["accept"])
        verdicts = {r["metric"]: r["verdict"] for r in data["results"]}
        self.assertEqual(verdicts["c1_decode"], "WIN")

    def test_compare_rejects_noise(self):
        path = os.path.join(self.tmp, "noise.jsonl")
        rows = [
            {"name": "ctl", "c1_decode": 50.0},
            {"name": "ctl", "c1_decode": 52.0},
            {"name": "cand", "c1_decode": 51.0},
            {"name": "cand", "c1_decode": 50.5},
        ]
        with open(path, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows * 3))
        proc = run(
            "compare.py",
            "--ledger",
            path,
            "--candidate",
            "cand",
            "--controls",
            "ctl",
            "--json",
            expect=None,
        )
        self.assertEqual(proc.returncode, 2)
        data = json.loads(proc.stdout)
        self.assertFalse(data["accept"])

    def test_compare_requires_each_control_and_target(self):
        path = os.path.join(self.tmp, "load.jsonl")

        def check(rows, expected=2, target="open_loop.goodput_rps"):
            with open(path, "w") as f:
                for row in rows:
                    print(json.dumps(row), file=f)
            proc = run("compare.py", "--ledger", path, "--candidate", "b",
                       "--controls", "a,c", "--target", target, "--json", expect=expected)
            return json.loads(proc.stdout)

        def sample(name, rate, p99):
            return {"name": name, "open_loop": {"request_rate": 12, "duration_s": 30,
                    "slo": {"ttft_ms": 500}, "goodput_rps": rate, "ttft_p99_ms": p99}}

        rows = [sample("a", 8, 320), sample("b", 10, 250), sample("c", 9, 310)] * 6
        self.assertTrue(check(rows, 0)["accept"])
        self.assertTrue(check(rows, 0, "open_loop.ttft_p99_ms")["accept"])
        self.assertTrue(check(rows, target="open_loop.goodput_rps,missing")["errors"])
        self.assertTrue(check(rows[:3])["errors"])
        self.assertTrue(check(rows[:-1])["errors"])
        self.assertTrue(check(rows + [dict(rows[1], ok=False)])["errors"])
        rows[1]["open_loop"]["slo"]["ttft_ms"] = 501
        self.assertTrue(check(rows)["errors"])
        rows[1]["open_loop"]["slo"]["ttft_ms"] = 500
        rows[2]["open_loop"]["goodput_rps"] = 11
        self.assertFalse(check(rows)["accept"])
        rows[2]["open_loop"]["goodput_rps"] = 9
        rows[1]["open_loop"]["ttft_p99_ms"] = 400
        self.assertGreater(check(rows)["regressions"], 0)

    def test_real_panel_and_load(self):
        config = os.path.join(self.tmp, "configs", "panel.json")
        with open(os.path.join(self.tmp, "configs", "mock.json")) as f:
            cfg = json.load(f)
        with open(config, "w") as f:
            json.dump(dict(cfg, tags=["agent"], prompts_file="prompts.json"), f)
        with open(os.path.join(self.tmp, "configs", "prompts.json"), "w") as f:
            json.dump(["Write a haiku about test-123."], f)
        with tempfile.TemporaryDirectory() as work:
            run("bench.py", "run", config, "--request-rate", "1", "--duration", "0.04", cwd=work)
            with open(os.path.join(work, "ledger.jsonl")) as f:
                data = json.load(f)
            self.assertNotIn("test-123", str(data))
            self.assertEqual(data["tags"], ["agent"])
            self.assertTrue(data["request_profile"])
            load = data["open_loop"]
            self.assertEqual(load["requests"], load["good_requests"])
            self.assertGreaterEqual(load["elapsed_s"], load["duration_s"])
            self.assertGreater(load["ttft_p99_ms"], 0)
            self.assertAlmostEqual(load["goodput_rps"], load["good_requests"] / load["elapsed_s"], delta=0.05)

    def test_speculation_uses_interval_and_rounds(self):
        sys.path.insert(0, SCRIPTS)
        import bench
        def snapshot(accepted, proposed, rounds):
            return {"vllm:spec_decode_num_accepted_tokens_total": accepted,
                    "vllm:spec_decode_num_draft_tokens_total": proposed,
                    "vllm:spec_decode_num_drafts_total": rounds,
                    "vllm:spec_decode_num_accepted_tokens_per_pos_total": 999}
        before = snapshot(100, 500, 100)
        after = snapshot(109, 512, 103)
        counts = bench.metric_delta(before, after)["spec_accept"]
        self.assertEqual(counts["acceptance_rate"], 0.75)
        self.assertEqual(counts["mean_accepted_length"], 4)
        self.assertNotIn("spec_accept", bench.metric_delta(after, before))
        self.assertNotIn("spec_accept", bench.metric_delta(None, after))

    def test_gates_reject_misleading_results(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        sys.path.insert(0, SCRIPTS)
        from gate import Gate

        g = Gate({"model": "wrong"}, SimpleNamespace(context=2048))
        g.get = Mock(return_value={"data": [{"id": "different"}]})
        self.assertFalse(g.gate_load())
        g.chat = Mock(return_value={"text": "", "reasoning": "0.05", "finish": "stop"})
        self.assertFalse(g.gate_reasoning())
        g.chat = Mock(return_value={"usage": {"prompt_tokens": 1}, "text": "", "finish": "stop"})
        self.assertFalse(g.gate_context())
        self.assertEqual(g.doc_scale, 1)
        self.assertEqual(g.chat.call_count, 3)
        g.chat = Mock(return_value={"message": {"tool_calls": [{"id": "1", "function": {
            "name": "lookup_code", "arguments": json.dumps({"user": "different"})
        }}]}})
        self.assertFalse(g.gate_tools())
        self.assertEqual(g.chat.call_count, 1)

    def test_template_never_stops_a_server(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = json.loads(Path(EXAMPLES, "config-vllm-cuda.json").read_text())
            sentinel = Path(temp, "stopped")
            cfg["stop"] = [sys.executable, "-c", "open('stopped', 'w').close()"]
            cfg["require_ac"] = False
            path = Path(temp, "template.json")
            path.write_text(json.dumps(cfg))
            proc = run("bench.py", "run", str(path), cwd=temp, expect=1)
            self.assertIn("image digest", proc.stderr)
            self.assertFalse(sentinel.exists())

    def test_gate(self):
        cfg = json.loads(Path(self.tmp, "configs", "mock.json").read_text())
        cfg["name"] = "gate"
        path = os.path.join(self.tmp, "configs", "gate.json")
        Path(path).write_text(json.dumps(cfg))
        out = os.path.join(self.tmp, "gates.json")
        proc = run(
            "gate.py",
            "--config",
            path,
            "--context",
            "2000",
            "--soak",
            "2",
            "--min-decode",
            "1",
            "--allow-skip",
            "equivalence",
            "--out",
            out,
            cwd=self.tmp,
            expect=None,
        )
        data = json.loads(Path(out).read_text())
        self.assertTrue(data["ok"], [g for g in data["gates"] if g["status"] != "pass"])
        self.assertEqual(data["unallowed_skips"], [])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_gate_rejects_unallowed_skips(self):
        cfg = json.loads(Path(self.tmp, "configs", "mock.json").read_text())
        cfg["name"] = "gate2"
        path = os.path.join(self.tmp, "configs", "gate2.json")
        with open(path, "w") as f:
            json.dump(cfg, f)
        out = os.path.join(self.tmp, "gates2.json")
        # No --context: the context gate cannot run and is not allowed to be skipped.
        proc = run("gate.py", "--config", path, "--out", out, cwd=self.tmp, expect=None)
        data = json.loads(Path(out).read_text())
        self.assertFalse(data["ok"])
        self.assertIn("context", data["unallowed_skips"])
        self.assertEqual(proc.returncode, 1)

    def test_report(self):
        path = os.path.join(self.tmp, "report.jsonl")
        with open(path, "w") as f:
            for name, speed in [("a", 30), ("b", 60), ("b", 70), ("a", 40)]:
                print(json.dumps({"name": name, "c1_decode": speed, "prefill_1024": 222,
                                  "open_loop": {"ttft_p99_ms": 100}}), file=f)
        proc = run(
            "report.py",
            "--ledger",
            path, "--baseline", "a", "--candidate", "b",
            "--out",
            os.path.join(self.tmp, "REPORT.md"),
            cwd=self.tmp,
        )
        text = Path(self.tmp, "REPORT.md").read_text()
        self.assertIn("Metric", text)
        self.assertIn("c1_decode | 35.0 | 65.0", text)
        self.assertIn("open_loop.ttft_p99_ms", text)
        self.assertIn("prefill_1024", text)


class ProbeTests(unittest.TestCase):
    def test_probe_offline(self):
        proc = run("probe.py", "--no-bench", "--json")
        data = json.loads(proc.stdout)
        self.assertIn("os", data)
        self.assertIn("cpu", data)
        self.assertIsInstance(data["accelerators"], list)


class LlamaBenchParseTests(unittest.TestCase):
    def test_recommend_decision_card(self):
        sys.path.insert(0, SCRIPTS)
        import recommend  # noqa: E402

        data = {
            "title": "KV cache dtype",
            "context": ["Host: GH200-class"],
            "priority": ["intelligence", "speed", "context"],
            "options": [
                {
                    "id": "A",
                    "name": "Keep BF16 KV",
                    "recommended": True,
                    "speed": {"delta_pct": [0, 0], "basis": "measured"},
                    "intelligence": {"delta_pct": [0, 0], "basis": "measured"},
                    "context": {"delta_pct": [0, 0], "basis": "measured"},
                    "cost": "no change",
                    "risk": "lowest",
                    "verify": "none",
                },
                {
                    "id": "B",
                    "name": "FP8 KV",
                    "speed": {"delta_pct": [8, 18], "basis": "predicted"},
                    "intelligence": {"delta_pct": [None, None], "basis": "unknown"},
                    "context": {"delta_pct": [80, 110], "basis": "predicted"},
                    "cost": "one gated run",
                    "risk": "medium",
                    "verify": "needles and tools",
                },
            ],
        }
        self.assertEqual(recommend.validate(data), [])
        card = recommend.render(data)
        self.assertIn("Decision needed: KV cache dtype", card)
        self.assertIn("predicted from the ceiling model", card)
        self.assertIn("unknown (unknown)", card)
        self.assertIn("Recommendation: A", card)

    def test_parse_build_13077_json(self):
        # Direct parser check: importing the module avoids invoking a GPU binary.
        sys.path.insert(0, SCRIPTS)
        import llamabench  # noqa: E402

        payload = json.dumps(
            [
                {
                    "build_commit": "9b2d8001a",
                    "build_number": 13077,
                    "backends": "CUDA",
                    "model_size": 9780538368,
                    "model_n_params": 26070385152,
                    "n_gpu_layers": 99,
                    "flash_attn": 1,
                    "n_prompt": 2048,
                    "n_gen": 0,
                    "avg_ts": 937.39,
                    "samples_ts": [930.0, 937.39, 941.0],
                },
                {
                    "build_commit": "9b2d8001a",
                    "build_number": 13077,
                    "backends": "CUDA",
                    "model_size": 9780538368,
                    "model_n_params": 26070385152,
                    "n_gpu_layers": 99,
                    "flash_attn": 1,
                    "n_prompt": 0,
                    "n_gen": 256,
                    "avg_ts": 78.41,
                    "samples_ts": [77.0, 78.41, 80.0],
                },
            ]
        )
        rows = llamabench.parse_output(payload)
        self.assertEqual(len(rows), 2)
        kinds = []
        for row in rows:
            tps = float(row["avg_ts"])
            kinds.append("prefill" if row.get("n_prompt") else "decode")
            self.assertGreater(tps, 0)
        self.assertEqual(kinds, ["prefill", "decode"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
