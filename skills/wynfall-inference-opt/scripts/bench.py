#!/usr/bin/env python3
"""Engine-agnostic benchmark for any OpenAI-compatible server.

  python3 bench.py run configs/base.json [options]
  python3 bench.py show [ledger.jsonl]
  python3 bench.py metrics configs/base.json

Works with vLLM, SGLang, TensorRT-LLM, llama.cpp server, TabbyAPI, MLX-LM,
LMDeploy and Ollama's /v1 surface. Standard library only.

What it measures, per run:
  startup_s, ttft_short_ms, c1 decode (median of --reps), cN aggregate and
  per-stream, cold prefill at each length, long-context needle retrieval,
  open-loop goodput and latency percentiles, peak memory, power, and a
  Prometheus snapshot of the engine's own counters.

Every token count comes from the server's usage block, never from streamed
chunks. A run that cannot provide usage is flagged TOKENS_EST.

Exit codes: 0 ok, 2 a run completed but is not usable (flag), 3 setup error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SCHEMA = 3

PANELS = {
    "chat": [
        "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
        "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
        "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
        "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    ],
    "code": [
        "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
        "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
        "Implement a lock-free single-producer single-consumer queue in Rust, with a test for the wrap-around case.",
        "Write a SQL query that finds the top 10 customers by 90-day revenue, excluding refunded orders.",
    ],
    "agent": [
        "You are a coding agent. Read the repository layout, find the function that parses config, and explain how to add a new field with validation and a test.",
        "You are a coding agent. A unit test fails only in CI. List the checks you would run, in order, and what each result would rule out.",
        "You are a coding agent. Refactor a 400-line function into smaller pieces without changing behaviour. Describe the plan and the verification.",
    ],
    "rag": [
        "Given the document above, list every secret code and its value. Answer only with the codes.",
        "Using only the document above, summarise the three main findings in one sentence each.",
        "According to the document above, what is the relationship between the two named entities? Quote the sentence.",
    ],
    "batch": [
        "Summarise the following support conversation in three bullet points and one action item: customer reports intermittent 502s after deploy, started at 14:05, cleared by rollback.",
        "Classify this review as positive, negative or mixed, and justify in two sentences: the food was excellent but we waited 50 minutes and the room was cold.",
        "Rewrite this paragraph for a technical audience in under 80 words: we made the thing faster by changing how it reads memory.",
    ],
    "json": [
        'Return JSON only, matching {"name": string, "age": integer, "tags": [string]}, for a person named Ada aged 36 who likes maths and chess.',
        'Return JSON only, matching {"steps": [{"id": integer, "action": string}], "ok": boolean}, for a three step deploy: build, test, release.',
    ],
    "longdoc": [
        "Read the document above and answer with the exact codes, in order.",
    ],
}

WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pct(values, q):
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[int(pos)]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class Server:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = cfg.get("base_url", "http://127.0.0.1:8000").rstrip("/")
        self.model = cfg.get("model")
        self.timeout = cfg.get("request_timeout_s", 7200)
        self.healthy_state = None

    # ---------------------------------------------------------------- HTTP
    def get(self, path, timeout=10):
        req = urllib.request.Request(
            self.base + path, headers={"User-Agent": "wynfall-inference-opt/2"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def get_text(self, path, timeout=15):
        req = urllib.request.Request(
            self.base + path, headers={"User-Agent": "wynfall-inference-opt/2"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")

    def healthy(self):
        try:
            data = self.get("/v1/models", timeout=5)
            return bool(data.get("data"))
        except Exception:
            return False

    def metrics(self):
        if not self.cfg.get("metrics", True):
            return None
        try:
            text = self.get_text("/metrics")
        except Exception:
            return None
        values = {}
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            m = re.match(
                r"([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)", line
            )
            if not m:
                continue
            try:
                key = m.group(1)
                value = float(m.group(3))
                if key.endswith("_total"):
                    value += values.get(key, 0)
                values[key] = value
            except ValueError:
                continue
        return values

    # ---------------------------------------------------------------- chat
    def chat(self, messages, max_tokens, temperature=None, top_p=None, extra=None):
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.cfg.get("temperature", 0.6)
            if temperature is None
            else temperature,
        }
        if top_p is not None:
            body["top_p"] = top_p
        body.update(self.cfg.get("extra_body", {}))
        if extra:
            body.update(extra)
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        t0 = time.perf_counter()
        t_first = None
        chunks = []
        visible = []
        first_visible = last_visible = max_gap = None
        usage = {}
        finish = None
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except Exception:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    piece = delta.get("content") or ""
                    reasoning = (
                        delta.get("reasoning_content") or delta.get("reasoning") or ""
                    )
                    if piece or reasoning:
                        if t_first is None:
                            t_first = time.perf_counter()
                        if piece:
                            now = time.perf_counter()
                            if first_visible is None:
                                first_visible = now
                            if last_visible is not None:
                                max_gap = max(max_gap or 0.0, now - last_visible)
                            last_visible = now
                            visible.append(piece)
                        chunks.append(reasoning + piece)
        t_end = time.perf_counter()
        text = "".join(chunks)
        ct = usage.get("completion_tokens")
        pt = usage.get("prompt_tokens")
        estimated = False
        if ct is None:
            ct = max(1, len(text.split()))
            estimated = True
        if t_first is None:
            t_first = t_end
        decode = (ct - 1) / (t_end - t_first) if ct > 1 and t_end > t_first else None
        return {
            "ttft": t_first - t0,
            "ttfo": first_visible - t0 if first_visible is not None else None,
            "visible": "".join(visible),
            "max_gap": max_gap,
            "decode": decode,
            "completion_tokens": ct,
            "prompt_tokens": pt,
            "wall": t_end - t0,
            "t0": t0,
            "t_end": t_end,
            "text": text,
            "finish": finish,
            "estimated": estimated,
        }


def looping(text, n=8, thresh=0.5):
    w = text.split()
    grams = [tuple(w[i : i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


def document(tokens, seed, needles=3):
    rng = random.Random(seed)
    n_words = int(tokens / 1.6)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = [
        "".join(rng.choices(string.ascii_uppercase + string.digits, k=8))
        for _ in range(needles)
    ]
    for i, code in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {code}. ")
    head = f"[doc {seed}-{time.time_ns()}] "
    question = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + question, codes


def on_ac():
    try:
        if sys.platform == "win32":
            import ctypes

            class SPS(ctypes.Structure):
                _fields_ = [
                    ("ACLineStatus", ctypes.c_ubyte),
                    ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte),
                    ("Reserved1", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong),
                    ("BatteryFullLifeTime", ctypes.c_ulong),
                ]

            s = SPS()
            ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
            if s.BatteryFlag == 255:
                return None
            return s.ACLineStatus == 1
        if sys.platform == "darwin":
            out = subprocess.run(
                ["pmset", "-g", "batt"], capture_output=True, text=True
            ).stdout
            if "AC Power" in out:
                return True
            if "Battery Power" in out:
                return False
            return None
        vals = []
        import glob

        for path in glob.glob("/sys/class/power_supply/*/online"):
            vals.append(open(path).read().strip())
        if not vals:
            return None
        return "1" in vals
    except Exception:
        return None


# ------------------------------------------------------------------- memory


def process_memory_bytes(pid):
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            h = ctypes.windll.kernel32.OpenProcess(0x1000 | 0x0400, False, pid)
            if not h:
                return 0
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            if not ctypes.windll.psapi.GetProcessMemoryInfo(
                h, ctypes.byref(pmc), pmc.cb
            ):
                return 0
            ctypes.windll.kernel32.CloseHandle(h)
            return int(pmc.WorkingSetSize)
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        return 0
    except Exception:
        return 0


def nvidia_process_bytes(pids):
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
        total = 0
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
                total += int(parts[1]) * 1024 * 1024
        return total
    except Exception:
        return 0


class MemWatch(threading.Thread):
    def __init__(self, mcfg, on_trip):
        super().__init__(daemon=True)
        self.mcfg = mcfg
        self.on_trip = on_trip
        self.peak = 0
        self.tripped = False
        self.samples = []
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def footprint(self):
        cmd = self.mcfg.get("probe")
        if cmd:
            try:
                out = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=30
                ).stdout.strip()
                return int(out.splitlines()[-1] or 0)
            except Exception:
                return 0
        pid = self.mcfg.get("pid")
        if pid:
            return process_memory_bytes(int(pid)) + nvidia_process_bytes({int(pid)})
        return 0

    def run(self):
        cap = self.mcfg.get("cap_gib", 1e9) * 2**30
        while not self._stop.wait(self.mcfg.get("interval_s", 3)):
            b = self.footprint()
            if b <= 0:
                continue
            self.peak = max(self.peak, b)
            self.samples.append(round(b / 2**30, 2))
            if b > cap and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {b / 2**30:.1f} GiB > {cap / 2**30:.1f} GiB")
                self.on_trip()


class PowerWatch(threading.Thread):
    def __init__(self, cmd, interval=2.0):
        super().__init__(daemon=True)
        self.cmd = cmd
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        while not self._stop.wait(self.interval):
            try:
                out = subprocess.run(
                    self.cmd, capture_output=True, text=True, timeout=10
                ).stdout
                vals = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)", out)]
                if vals:
                    self.samples.append(sum(vals))
            except Exception:
                pass


def default_power_cmd():
    if shutil.which("nvidia-smi"):
        return [
            "nvidia-smi",
            "--query-gpu=power.draw",
            "--format=csv,noheader,nounits",
        ]
    return None


# --------------------------------------------------------------------- run


def build_messages(workload, prompt, cfg):
    system = cfg.get("system_prompt")
    if workload == "agent" and not system:
        system = (
            "You are a coding agent with shell access. Be precise. When asked to plan, "
            "give ordered steps and the check that proves each one."
        )
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def run_config(path, args):
    with open(path, encoding="utf-8-sig") as f:
        cfg = json.load(f)
    if args.request_rate and "slo" in cfg:
        slo = cfg["slo"]
        if (not isinstance(slo, dict) or set(slo) - {"ttft_ms", "tpot_ms", "ttfo_ms", "max_gap_ms"}
                or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                       for v in slo.values())):
            sys.exit("slo accepts positive finite ttft_ms, tpot_ms, ttfo_ms and max_gap_ms")
    if args.request_rate and args.arrival_seed is None and type(cfg.get("seed", 1)) is not int:
        sys.exit("set an integer seed or pass --arrival-seed for the load phase")
    name = args.label or cfg.get("name") or os.path.splitext(os.path.basename(path))[0]
    workload = args.workload or cfg.get("workload", "chat")
    if workload not in PANELS:
        sys.exit(f"unknown workload: {workload}")
    panel = PANELS[workload]
    if workload in ("rag", "longdoc") and not cfg.get("prompts_file"):
        sys.exit("rag and longdoc require prompts_file with the source documents included")
    if cfg.get("prompts_file"):
        file = os.path.join(os.path.dirname(path), cfg["prompts_file"])
        with open(file, encoding="utf-8") as f:
            panel = json.load(f)
        if not isinstance(panel, list) or not panel or not all(
            isinstance(x, str) and x.strip() for x in panel
        ):
            sys.exit("prompts_file must contain a nonempty JSON array of nonblank strings")
    tags = args.tags or cfg.get("tags") or []
    if isinstance(tags, str):
        tags = tags.split(",")
    reps = args.reps if args.reps is not None else cfg.get("reps", 6)
    concurrency = args.concurrency or cfg.get("concurrency", [1])
    if isinstance(concurrency, int):
        concurrency = [concurrency]
    prefill_lengths = args.prefill or cfg.get("prefill_lengths", [4096, 32768])
    long_ctx = args.long if args.long is not None else cfg.get("long_context")
    if not concurrency or not prefill_lengths or not all(
        type(x) is int and x > 0 for x in (reps, *concurrency, *prefill_lengths)
    ):
        sys.exit("reps, concurrency and prefill lengths must be positive integers")
    if long_ctx is not None and long_ctx <= 256:
        sys.exit("long context must leave room for 256 answer tokens")
    if cfg.get("launch") and "REPLACE_WITH_DIGEST" in str(cfg["launch"]):
        sys.exit("pin a verified image digest before running this template")
    srv = Server(cfg)
    res = {
        "schema": SCHEMA,
        "name": name,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": os.path.abspath(path),
        "config_profile": hash_texts([json.dumps(cfg, sort_keys=True)]),
        "workload": workload,
        "reps": reps,
        "base_url": srv.base,
        "model": srv.model,
        "tags": tags,
        "request_profile": hash_texts([json.dumps({
            "messages": [build_messages(workload, x, cfg) for x in panel],
            "max_tokens": cfg.get("max_tokens", 512),
            "temperature": cfg.get("temperature", 0.6),
            "extra_body": cfg.get("extra_body", {}),
            "seed": cfg.get("seed", 1),
            "reps": reps,
            "concurrency": concurrency,
            "prefill_lengths": prefill_lengths,
            "long_context": long_ctx,
            "expect_stop": cfg.get("expect_stop", False),
        }, sort_keys=True)]),
    }
    flags = []

    if cfg.get("require_ac", True) and on_ac() is False:
        sys.exit(
            "refusing to run on battery (require_ac). Plug in, or set require_ac false for a non-comparable run."
        )

    def stop_server():
        if cfg.get("stop"):
            try:
                subprocess.run(cfg["stop"], capture_output=True, timeout=180)
            except Exception:
                pass

    mem = None
    if cfg.get("memory"):
        mem = MemWatch(cfg["memory"], stop_server)
    power_cmd = cfg.get("power_probe") or (
        default_power_cmd() if cfg.get("measure_power") else None
    )
    power = PowerWatch(power_cmd) if power_cmd else None

    if args.dry_run:
        reachable = srv.healthy()
        log("dry run: server", "reachable" if reachable else "not reachable")
        return dict(res, ok=reachable)

    if cfg.get("launch"):
        stop_server()
        t0 = time.perf_counter()
        try:
            subprocess.run(
                cfg["launch"],
                check=True,
                capture_output=True,
                timeout=cfg.get("launch_timeout_s", 1800),
            )
        except Exception as e:
            res.update(ok=False, error=f"launch failed: {type(e).__name__}: {e}")
            return finish(res, flags + ["LAUNCH_FAIL"], mem, power)
        if mem:
            mem.start()
        if power:
            power.start()
        deadline = t0 + cfg.get("health_timeout_s", 900)
        while not srv.healthy():
            if time.perf_counter() > deadline or (mem and mem.tripped):
                res.update(ok=False, error="server did not become healthy")
                return finish(res, flags + ["HEALTH_FAIL"], mem, power)
            time.sleep(1)
        res["startup_s"] = round(time.perf_counter() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            res.update(
                ok=False, error="server not reachable and no launch command given"
            )
            return finish(res, flags + ["UNREACHABLE"], mem, power)
        if mem:
            mem.start()
        if power:
            power.start()

    before = srv.metrics()
    try:
        srv.chat([{"role": "user", "content": "Say hello."}], 16)
        r = srv.chat(
            [{"role": "user", "content": "Reply with the single word: ready"}], 8
        )
        res["ttft_short_ms"] = round(r["ttft"] * 1000, 1)

        # ---------------------------------------------------------- c1
        samples, texts, visible_ms = [], [], []
        for i in range(reps):
            prompt = panel[i % len(panel)]
            r = srv.chat(
                build_messages(workload, prompt, cfg), cfg.get("max_tokens", 512)
            )
            if r["decode"]:
                samples.append(round(r["decode"], 2))
            if r["finish"] not in ("stop", "length"):
                flags.append("UNFINISHED")
            if looping(r["text"]):
                flags.append("LOOP")
            if not r["visible"].strip():
                flags.append("EMPTY")
            if r.get("estimated"):
                flags.append("TOKENS_EST")
            if r["finish"] == "length" and cfg.get("expect_stop", False):
                flags.append("TRUNCATED")
            if r["ttfo"] is not None:
                visible_ms.append(r["ttfo"] * 1000)
            texts.append(r["text"])
        res["c1_decode"] = round(statistics.median(samples), 2) if samples else None
        res["c1_all"] = samples
        res["ttfo_p50_ms"] = round(statistics.median(visible_ms), 2) if visible_ms else None
        res["c1_stdev"] = (
            round(statistics.pstdev(samples), 2) if len(samples) > 1 else None
        )
        res["c1_output_hash"] = hash_texts(texts)
        log("c1 median", res["c1_decode"], samples)

        # ---------------------------------------------------------- cN
        for n in concurrency:
            if n <= 1:
                continue
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n) as ex:
                rs = list(
                    ex.map(
                        lambda i: srv.chat(
                            build_messages(workload, panel[i % len(panel)], cfg),
                            cfg.get("max_tokens", 512),
                        ),
                        range(n),
                    )
                )
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            toks = sum((x["completion_tokens"] or 0) for x in rs)
            res[f"c{n}_aggregate"] = round(toks / wall, 2) if wall > 0 else None
            res[f"c{n}_per_stream"] = [round(x["decode"] or 0, 2) for x in rs]
            res[f"c{n}_success"] = sum(1 for x in rs if x["visible"].strip())
            if res[f"c{n}_success"] != n:
                flags.append("EMPTY")
            if any(x["finish"] not in ("stop", "length") for x in rs):
                flags.append("UNFINISHED")
            if any(x["estimated"] for x in rs):
                flags.append("TOKENS_EST")
            if any(x["finish"] == "length" for x in rs) and cfg.get("expect_stop"):
                flags.append("TRUNCATED")
            if any(looping(x["text"]) for x in rs):
                flags.append("LOOP")
            log(f"c{n} aggregate", res[f"c{n}_aggregate"], "wall", round(wall, 2))

        # ------------------------------------------------------ prefill
        scale = 1.0
        for length in prefill_lengths:
            prompt, _ = document(length, seed=length)
            r = srv.chat([{"role": "user", "content": prompt}], 1, temperature=0.0)
            if not r["prompt_tokens"]:
                flags.append("MISSING_PROMPT_USAGE")
            else:
                scale = length / r["prompt_tokens"]
                if not 0.25 <= scale <= 3:
                    raise ValueError("implausible prompt usage, verify tokenizer and truncation")
            res[f"prefill_{length}"] = (
                round(r["prompt_tokens"] / r["ttft"], 1)
                if r["prompt_tokens"] and r["ttft"]
                else None
            )
            res[f"prefill_{length}_tokens"] = r["prompt_tokens"]
            log(
                f"prefill ~{length}",
                res[f"prefill_{length}"],
                "tok/s over",
                r["prompt_tokens"],
                "tokens",
            )

        # --------------------------------------------------- long context
        if long_ctx:
            # Leave room for the answer inside the same window.
            prompt, codes = document(int(0.97 * (long_ctx - 256) * scale), seed=7)
            r = srv.chat([{"role": "user", "content": prompt}], 256, temperature=0.0)
            found = sum(code in r["visible"] for code in codes)
            if not 0.9 * (long_ctx - 256) <= (r["prompt_tokens"] or 0) <= long_ctx - 256:
                flags.append("CONTEXT_UNVERIFIED")
            res["long"] = {
                "requested_tokens": long_ctx,
                "prompt_tokens": r["prompt_tokens"],
                "ttft_s": round(r["ttft"], 1),
                "prefill": round(r["prompt_tokens"] / r["ttft"], 1)
                if r["prompt_tokens"] and r["ttft"]
                else None,
                "decode": round(r["decode"], 2) if r["decode"] else None,
                "retrieval": f"{found}/{len(codes)}",
            }
            if found < len(codes):
                flags.append("RETRIEVAL_FAIL")
            log("long", res["long"])

        # ------------------------------------------------------ open loop
        if args.request_rate and args.duration:
            res["open_loop"] = open_loop(
                srv, cfg, workload, panel, args.request_rate, args.duration, flags,
                arrival_seed=args.arrival_seed,
            )

        # -------------------------------------------------------- metrics
        after = srv.metrics()
        res["engine_metrics"] = metric_delta(before, after)
        res["ok"] = not flags
    except Exception as e:
        res.update(ok=False, error=f"{type(e).__name__}: {e}")
        flags.append("REQ_FAIL")
    return finish(res, flags, mem, power)


def open_loop(srv, cfg, workload, panel, rate, duration, flags, arrival_seed=None):
    slo = {"ttft_ms": 2000, "tpot_ms": 80, **cfg.get("slo", {})}
    ttft_slo = slo.get("ttft_ms", 2000) / 1000.0
    tpot_slo = slo.get("tpot_ms", 80) / 1000.0
    max_workers = min(128, max(4, int(rate * 4)))
    results = []
    lock = threading.Lock()
    start = time.perf_counter()
    stop_at = start + duration
    if arrival_seed is None:
        arrival_seed = cfg.get("seed", 1)
    rng = random.Random(arrival_seed)
    idx = 0

    slots = threading.BoundedSemaphore(max_workers * 2)

    def one(i, scheduled):
        prompt = panel[i % len(panel)]
        try:
            r = srv.chat(
                build_messages(workload, prompt, cfg), cfg.get("max_tokens", 512)
            )
            delay = max(0, r["t0"] - scheduled)
            ok = (bool(r["visible"].strip()) and not r["estimated"]
                  and r["ttft"] + delay <= ttft_slo and not looping(r["text"])
                  and r["finish"] in (("stop",) if cfg.get("expect_stop") else ("stop", "length")))
            tpot = (r["wall"] - r["ttft"]) / max(1, (r["completion_tokens"] or 1) - 1)
            ttfo = r["ttfo"] + delay if r["ttfo"] is not None else None
            gap = r["max_gap"]
            if tpot > tpot_slo:
                ok = False
            for key, value in (("ttfo_ms", ttfo), ("max_gap_ms", gap)):
                if key in slo and (value is None or value * 1000 > slo[key]):
                    ok = False
            rec = {
                "ttfo": ttfo,
                "max_gap": gap,
                "ttft": r["ttft"] + delay,
                "delay": delay,
                "estimated": r["estimated"],
                "tpot": tpot,
                "wall": r["wall"] + delay,
                "tokens": r["completion_tokens"] or 0,
                "ok": ok,
            }
            with lock:
                results.append(rec)
        except Exception:
            with lock:
                results.append(
                    {"ttft": None, "tpot": None, "wall": None, "tokens": 0, "ok": False}
                )

        finally:
            slots.release()

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        scheduled = start
        while scheduled < stop_at:
            time.sleep(max(0, scheduled - time.perf_counter()))
            if not slots.acquire(blocking=False):
                flags.append("CLIENT_SATURATED")
                break
            ex.submit(one, idx, scheduled)
            idx += 1
            scheduled += rng.expovariate(rate)
        time.sleep(max(0, stop_at - time.perf_counter()))

    elapsed = time.perf_counter() - start
    if any(r.get("estimated") for r in results):
        flags.append("TOKENS_EST")
    if len(results) != idx or any(r["wall"] is None for r in results):
        flags.append("REQ_FAIL")
    ok_results = [r for r in results if r["ok"]]
    lat = [r["wall"] for r in results if r["wall"]]
    ttfts = [r["ttft"] for r in results if r["ttft"]]
    tpots = [r["tpot"] for r in results if r["tpot"] is not None]
    output_metrics = {}
    for key in ("ttfo", "max_gap"):
        values = [r[key] for r in results if r.get(key) is not None]
        output_metrics[key + "_samples"] = len(values)
        if key + "_ms" in slo and len(values) != len(results):
            flags.append("MISSING_" + key.upper())
        for q in (50, 95, 99):
            output_metrics[f"{key}_p{q}_ms"] = round(pct(values, q / 100) * 1000, 2) if values else None
    if results and len(ok_results) < 0.95 * len(results):
        flags.append("SLO_MISS")
    return {
        **output_metrics,
        "request_rate": rate,
        "arrival_seed": arrival_seed,
        "duration_s": duration,
        "requests": len(results),
        "elapsed_s": round(elapsed, 4),
        "goodput_rps": round(len(ok_results) / elapsed, 4),
        "good_requests": len(ok_results),
        "client_delay_p95_ms": round(pct([r.get("delay", 0) for r in results], 0.95) * 1000, 2) if results else None,
        "success_rate": round(len(ok_results) / len(results), 3) if results else None,
        "latency_p50_ms": round(pct(lat, 0.5) * 1000, 1) if lat else None,
        "latency_p95_ms": round(pct(lat, 0.95) * 1000, 1) if lat else None,
        "latency_p99_ms": round(pct(lat, 0.99) * 1000, 1) if lat else None,
        "ttft_p50_ms": round(pct(ttfts, 0.5) * 1000, 1) if ttfts else None,
        "ttft_p95_ms": round(pct(ttfts, 0.95) * 1000, 1) if ttfts else None,
        "ttft_p99_ms": round(pct(ttfts, 0.99) * 1000, 1) if ttfts else None,
        "tpot_p50_ms": round(pct(tpots, 0.5) * 1000, 2) if tpots else None,
        "tpot_p95_ms": round(pct(tpots, 0.95) * 1000, 2) if tpots else None,
        "tpot_p99_ms": round(pct(tpots, 0.99) * 1000, 2) if tpots else None,
        "slo": slo,
    }


def metric_delta(before, after):
    if not after:
        return {"available": False}
    keys = [
        k
        for k in after
        if any(
            s in k
            for s in (
                "gpu_cache_usage",
                "prefix_cache",
                "cache_hit_rate",
                "num_requests_running",
                "num_requests_waiting",
                "num_running_reqs",
                "num_queue_reqs",
                "token_usage",
                "spec_decode",
                "kv_cache_usage",
            )
        )
    ]
    out = {"available": True, "after": {k: after[k] for k in sorted(keys)[:40]}}
    if before:
        out["delta"] = {
            k: round(after[k] - before.get(k, 0.0), 4)
            for k in sorted(keys)[:40]
            if k in after
        }
    # vLLM counts draft rounds and proposed tokens separately. Use interval
    # deltas only, on an isolated server. Never mix per-position counters in.
    if before:
        counts = {}
        for name in ("accepted_tokens", "draft_tokens", "drafts"):
            key = "vllm:spec_decode_num_" + name + "_total"
            if key in before and key in after:
                counts[name] = after[key] - before[key]
        a = counts.get("accepted_tokens", -1)
        proposed = counts.get("draft_tokens", 0)
        rounds = counts.get("drafts", 0)
        if 0 <= a <= proposed and proposed > 0 and rounds >= 0:
            out["spec_accept"] = dict(counts, acceptance_rate=round(a / proposed, 4))
            if rounds > 0:
                out["spec_accept"]["mean_accepted_length"] = round(1 + a / rounds, 3)
    return out


def hash_texts(texts):
    import hashlib

    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def finish(res, flags, mem, power):
    if mem:
        mem.stop()
        res["mem_peak_gib"] = round(mem.peak / 2**30, 2)
        res["mem_samples"] = mem.samples[-20:]
        if not mem.samples and mem.mcfg.get("cap_gib"):
            flags.append("MEM_UNVERIFIED")
            res["ok"] = False
        if mem.tripped:
            flags.append("MEM_CAP")
            res["ok"] = False
    if power:
        power.stop()
        if power.samples:
            res["power_mean_w"] = round(statistics.mean(power.samples), 1)
            res["power_peak_w"] = round(max(power.samples), 1)
    if on_ac() is False:
        flags.append("ON_BATTERY")
        res["ok"] = False
    res["flags"] = sorted(set(flags))
    res.setdefault("ok", False)
    with open("ledger.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------- show


def show(path="ledger.jsonl"):
    if not os.path.exists(path):
        sys.exit(f"no ledger at {path}")
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if not rows:
        sys.exit("ledger is empty")
    agg = sorted(
        {k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")},
        key=num_key,
    )
    pre = sorted(
        {k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()},
        key=lambda k: int(k[8:]),
    )
    keys = ["c1_decode", *agg, *pre, "ttft_short_ms", "startup_s", "mem_peak_gib"]
    print("name".ljust(24) + "".join(short(k).rjust(14) for k in keys) + "  flags")
    for d in rows:
        cells = "".join(
            str(
                round(d.get(k), 1)
                if isinstance(d.get(k), (int, float))
                else d.get(k, "-")
            ).rjust(14)
            for k in keys
        )
        print(
            str(d.get("name", "?"))[:24].ljust(24)
            + cells
            + "  "
            + ",".join(d.get("flags", []))
        )


def num_key(k):
    m = re.search(r"c(\d+)_aggregate", k)
    return int(m.group(1)) if m else 0


def short(k):
    return (
        k.replace("_aggregate", " agg")
        .replace("prefill_", "pre ")
        .replace("_decode", "")[:13]
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd")

    pr = sub.add_parser("run")
    pr.add_argument("config")
    pr.add_argument("--reps", type=int)
    pr.add_argument("--long", type=int, help="long-context needle length in tokens")
    pr.add_argument("--prefill", type=lambda s: [int(x) for x in s.split(",")])
    pr.add_argument("--concurrency", type=lambda s: [int(x) for x in s.split(",")])
    pr.add_argument("--workload", choices=sorted(PANELS))
    pr.add_argument("--request-rate", type=float)
    pr.add_argument("--arrival-seed", type=int, help="Poisson arrival schedule only")
    pr.add_argument("--duration", type=float, default=60)
    pr.add_argument("--label")
    pr.add_argument("--tags")
    pr.add_argument("--dry-run", action="store_true")
    pr.add_argument("--json", action="store_true")

    ps = sub.add_parser("show")
    ps.add_argument("ledger", nargs="?", default="ledger.jsonl")

    pm = sub.add_parser("metrics")
    pm.add_argument("config")

    args = ap.parse_args()
    if args.cmd == "show":
        show(args.ledger)
    elif args.cmd == "metrics":
        cfg = json.load(open(args.config))
        data = Server(cfg).metrics()
        print(json.dumps(data or {"available": False}, indent=2))
    elif args.cmd == "run":
        if args.arrival_seed is not None and args.request_rate is None:
            pr.error("--arrival-seed requires --request-rate")
        if args.request_rate is not None and not all(
            math.isfinite(x) and x > 0 for x in (args.request_rate, args.duration)
        ):
            pr.error("request rate and duration must be finite and positive")
        res = run_config(args.config, args)
        sys.exit(0 if res.get("ok") else 2)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
