#!/usr/bin/env python3
"""Acceptance gates for a tuned server. Exit 0 only if every required gate passes.

  python3 gate.py --config configs/best.json --context 131072 --out gates.json
  python3 gate.py --config configs/base.json --write-baseline      # record the equivalence hash
  python3 gate.py --config configs/best.json --baseline-hash abc123

Gates: load, chat, reasoning, tools, structured output, long-context retrieval,
greedy equivalence, concurrent soak, speed floor.

Unsupported capabilities (for example a server without tool calling) are marked
"skipped" with the reason, never silently passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SCHEMA = 1


class Gate:
    def __init__(self, cfg, args):
        self.cfg = cfg
        self.args = args
        self.base = cfg.get("base_url", "http://127.0.0.1:8000").rstrip("/")
        self.model = cfg.get("model")
        self.results = []
        self.doc_scale = 1.0

    def record(self, name, status, detail, **extra):
        self.results.append({"gate": name, "status": status, "detail": detail, **extra})
        mark = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}[status]
        print(f"  [{mark}] {name}: {detail}")

    # ---------------------------------------------------------------- HTTP
    def post(self, path, body, timeout=600):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def get(self, path, timeout=15):
        req = urllib.request.Request(
            self.base + path, headers={"User-Agent": "wynfall-inference-opt/2"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def chat(self, messages, max_tokens=256, temperature=0.0, **extra):
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        body.update(self.cfg.get("extra_body", {}))
        body.update(extra)
        started = time.perf_counter()
        data = self.post("/v1/chat/completions", body)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        return {
            "text": text,
            "reasoning": reasoning,
            "message": msg,
            "finish": choice.get("finish_reason"),
            "usage": data.get("usage") or {},
            "wall": time.perf_counter() - started,
            "raw": data,
        }

    # --------------------------------------------------------------- gates
    def gate_load(self):
        try:
            data = self.get("/v1/models")
            ids = [m.get("id") for m in data.get("data", [])]
            if self.model and self.model in ids:
                self.record(
                    "load",
                    "pass",
                    f"{len(ids)} model(s): {', '.join(str(i) for i in ids[:3])}",
                )
                return True
            self.record("load", "fail", f"requested model {self.model!r} absent from model list")
        except Exception as e:
            self.record("load", "fail", f"unreachable: {type(e).__name__}: {e}")
        return False

    def gate_chat(self):
        try:
            r = self.chat(
                [
                    {
                        "role": "user",
                        "content": "Reply with exactly the word READY and nothing else.",
                    }
                ],
                16,
            )
            answer = r["text"].strip().strip(".!\"'`").upper()
            ok = answer == "READY" and r["finish"] == "stop"
            self.record(
                "chat",
                "pass" if ok else "fail",
                f"finish={r['finish']} tokens={r['usage'].get('completion_tokens')} text={r['text'][:60]!r}",
            )
            return ok
        except Exception as e:
            self.record("chat", "fail", f"{type(e).__name__}: {e}")
            return False

    def gate_reasoning(self):
        prompt = (
            "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. "
            "How much does the ball cost? Answer only with the number in dollars, to two decimal places."
        )
        try:
            r = self.chat([{"role": "user", "content": prompt}], 300)
            # Judge the answer, not the thinking. A correct number hidden in the
            # reasoning with a wrong final answer is a wrong answer.
            answer = r["text"].lower()
            ok = bool(re.fullmatch(r"\s*\$?0\.05\s*", answer)) and r["finish"] == "stop"
            detail = f"answer={'correct' if ok else 'wrong'}"
            if r["reasoning"]:
                detail += ", thinking separated"
            self.record("reasoning", "pass" if ok else "fail", detail)
            return ok
        except Exception as e:
            self.record("reasoning", "fail", f"{type(e).__name__}: {e}")
            return False

    def gate_tools(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup_code",
                    "description": "Look up the verification code for a user.",
                    "parameters": {
                        "type": "object",
                        "properties": {"user": {"type": "string"}},
                        "required": ["user"],
                    },
                },
            }
        ]
        messages = [
            {
                "role": "user",
                "content": "Use the lookup_code tool for user ada and tell me the code.",
            }
        ]
        try:
            r = self.chat(messages, 200, tools=tools, tool_choice="auto")
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 422):
                self.record(
                    "tools",
                    "skip",
                    f"server rejected tool calling (HTTP {e.code}); not supported or not enabled",
                )
                return True
            self.record("tools", "fail", f"HTTP {e.code}")
            return False
        except Exception as e:
            self.record("tools", "fail", f"{type(e).__name__}: {e}")
            return False

        calls = r["message"].get("tool_calls") or []
        if not calls:
            self.record("tools", "fail", "model did not emit a tool call")
            return False
        name = (calls[0].get("function") or {}).get("name")
        try:
            arguments = json.loads((calls[0].get("function") or {}).get("arguments", ""))
        except (TypeError, ValueError):
            arguments = None
        if len(calls) != 1 or not calls[0].get("id") or arguments != {"user": "ada"}:
            self.record("tools", "fail", "expected a single call with ID and user ada")
            return False
        if name != "lookup_code":
            self.record("tools", "fail", f"called {name!r} instead of lookup_code")
            return False

        messages.append(
            {"role": "assistant", "content": r["text"], "tool_calls": calls}
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": calls[0].get("id"),
                "content": "The code is ZXCV1234.",
            }
        )
        try:
            r2 = self.chat(messages, 120)
            ok = "ZXCV1234" in r2["text"] and r2["finish"] == "stop"
            self.record(
                "tools",
                "pass" if ok else "fail",
                f"tool called, result {'quoted' if ok else 'not quoted'} back",
            )
            return ok
        except Exception as e:
            self.record(
                "tools", "fail", f"second round failed: {type(e).__name__}: {e}"
            )
            return False

    def gate_structured(self):
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "age", "tags"],
            "additionalProperties": False,
        }
        messages = [
            {
                "role": "user",
                "content": "Ada is 36 and likes maths and chess. Return the JSON.",
            }
        ]
        modes = [
            (
                "json_schema",
                {
                    "type": "json_schema",
                    "json_schema": {"name": "person", "schema": schema, "strict": True},
                },
            ),
            ("json_object", {"type": "json_object"}),
        ]
        for mode, response_format in modes:
            try:
                r = self.chat(messages, 200, response_format=response_format)
                text = r["text"].strip()
                text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
                obj = json.loads(text)
                ok = (
                    isinstance(obj, dict)
                    and isinstance(obj.get("name"), str)
                    and type(obj.get("age")) is int
                    and r["finish"] == "stop"
                    and isinstance(obj.get("tags"), list)
                    and all(isinstance(tag, str) for tag in obj["tags"])
                    and set(obj) <= {"name", "age", "tags"}
                )
                self.record(
                    "structured",
                    "pass" if ok else "fail",
                    f"mode={mode} keys={sorted(obj) if isinstance(obj, dict) else type(obj).__name__}",
                )
                return ok
            except urllib.error.HTTPError as e:
                if e.code in (400, 404, 422):
                    continue
                self.record("structured", "fail", f"HTTP {e.code} with {mode}")
                return False
            except json.JSONDecodeError:
                self.record("structured", "fail", f"mode={mode} returned invalid JSON")
                return False
            except Exception as e:
                self.record("structured", "fail", f"{type(e).__name__}: {e}")
                return False
        self.record("structured", "skip", "server does not support response_format")
        return True

    def gate_context(self):
        ctx = self.args.context or self.cfg.get("context") or self.cfg.get("long_context")
        if not ctx:
            self.record("context", "skip", "no --context given")
            return True
        ok_all = True
        for fraction in (0.5, 0.85, 1.0):
            budget = int(ctx * fraction) - 200
            try:
                # Calibrate synthetic word counts against actual usage. A short
                # document with perfect retrieval cannot prove context capacity.
                for attempt in range(3):
                    size = int(budget * 0.97 * self.doc_scale)
                    prompt, codes = make_doc(size, seed=int(fraction * 100) + attempt)
                    r = self.chat([{"role": "user", "content": prompt}], 200)
                    actual = r["usage"].get("prompt_tokens")
                    if not actual or budget <= 0:
                        raise ValueError("missing prompt usage or context too small")
                    adjusted = self.doc_scale * (budget * 0.97) / actual
                    if not 0.25 <= adjusted <= 3:
                        raise ValueError(f"implausible prompt usage {actual} for target {budget}")
                    self.doc_scale = adjusted
                    if 0.9 * budget <= actual <= budget:
                        break
                found = sum(c in r["text"] for c in codes)
                ok = (found == len(codes) and r["finish"] == "stop"
                      and 0.9 * budget <= actual <= budget)
                ok_all = ok_all and ok
                self.record(
                    "context",
                    "pass" if ok else "fail",
                    f"target {budget}, actual {actual} prompt tokens: {found}/{len(codes)} codes",
                    prompt_tokens=actual, target_tokens=budget,
                )
            except Exception as e:
                self.record(
                    "context",
                    "fail",
                    f"{int(fraction * 100)}%: {type(e).__name__}: {e}",
                )
                ok_all = False
        return ok_all

    def gate_equivalence(self):
        prompts = [
            "List the first five prime numbers, comma separated.",
            "Write one sentence about the sea.",
            "What is 17 * 23? Answer with the number.",
        ]
        try:
            texts = []
            for p in prompts:
                r = self.chat([{"role": "user", "content": p}], 48, temperature=0.0)
                if not r["text"].strip() or r["finish"] != "stop":
                    raise ValueError("empty or unfinished greedy response")
                texts.append(r["text"].strip())
        except Exception as e:
            self.record("equivalence", "fail", f"{type(e).__name__}: {e}")
            return False
        digest = hashlib.sha256(
            "\0".join(texts).encode("utf-8", "replace")
        ).hexdigest()[:16]
        if self.args.write_baseline:
            with open("baseline-hash.json", "w") as f:
                json.dump(
                    {"hash": digest, "texts": texts, "model": self.model}, f, indent=2
                )
            self.record(
                "equivalence",
                "pass",
                f"baseline hash {digest} written to baseline-hash.json",
            )
            return True
        if not self.args.baseline_hash:
            self.record("equivalence", "skip", f"no baseline; current hash {digest}")
            return True
        ok = digest == self.args.baseline_hash
        self.record(
            "equivalence",
            "pass" if ok else "fail",
            f"hash {digest} vs baseline {self.args.baseline_hash}. Divergence can be numerics; "
            "compare logits at the first differing token before calling it a bug",
        )
        return ok

    def gate_soak(self):
        n = self.args.soak
        ctx = self.args.context or self.cfg.get("context") or self.cfg.get("long_context")
        if not n:
            self.record("soak", "skip", "no --soak given")
            return True
        tokens = (ctx or 32768) - 120

        def one(i):
            prompt, codes = make_doc(int(tokens * 0.97 * self.doc_scale), seed=500 + i)
            try:
                r = self.chat([{"role": "user", "content": prompt}], 120)
                found = sum(c in r["text"] for c in codes)
                return {
                    "ok": (found == len(codes) and r["finish"] == "stop"
                           and 0.9 * tokens <= (r["usage"].get("prompt_tokens") or 0) <= tokens),
                    "found": found,
                    "total": len(codes),
                    "tokens": r["usage"].get("prompt_tokens"),
                }
            except Exception as e:
                return {"ok": False, "error": f"{type(e).__name__}: {e}"}

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(one, range(n)))
        elapsed = time.perf_counter() - started
        ok = sum(1 for r in results if r.get("ok"))
        self.record(
            "soak",
            "pass" if ok == n else "fail",
            f"{ok}/{n} concurrent full-length requests succeeded in {elapsed:.1f}s",
            results=results,
        )
        return ok == n

    def gate_speed(self):
        floors = self.args
        if not floors.min_decode and not floors.min_prefill:
            self.record("speed", "skip", "no floor given")
            return True
        ok = True
        try:
            if floors.min_decode:
                samples = []
                for _ in range(3):
                    r = self.chat(
                        [
                            {
                                "role": "user",
                                "content": "Write a paragraph about rivers.",
                            }
                        ],
                        200,
                    )
                    ct = r["usage"].get("completion_tokens") or 0
                    if ct > 1 and r["wall"] > 0:
                        samples.append(ct / r["wall"])
                rate = statistics.median(samples) if samples else 0
                good = rate >= floors.min_decode
                ok = ok and good
                self.record(
                    "speed",
                    "pass" if good else "fail",
                    f"end-to-end output {rate:.1f} tok/s vs floor {floors.min_decode}",
                )
            if floors.min_prefill:
                prompt, _ = make_doc(floors.prefill_length, seed=909)
                r = self.chat([{"role": "user", "content": prompt}], 1)
                pt = r["usage"].get("prompt_tokens") or 0
                rate = pt / r["wall"] if r["wall"] > 0 else 0
                good = rate >= floors.min_prefill
                ok = ok and good
                self.record(
                    "speed",
                    "pass" if good else "fail",
                    f"prefill {rate:.0f} tok/s over {pt} tokens vs floor {floors.min_prefill}",
                )
        except Exception as e:
            self.record("speed", "fail", f"{type(e).__name__}: {e}")
            return False
        return ok

    def run(self):
        if not self.gate_load():
            return
        self.gate_chat()
        self.gate_reasoning()
        self.gate_tools()
        self.gate_structured()
        self.gate_context()
        self.gate_equivalence()
        self.gate_soak()
        self.gate_speed()


def make_doc(tokens, seed, needles=3):
    import random
    import string

    rng = random.Random(seed)
    words = [
        "river",
        "stone",
        "paper",
        "cloud",
        "engine",
        "garden",
        "silver",
        "market",
        "winter",
        "orange",
        "signal",
        "harbor",
        "violet",
        "candle",
        "forest",
        "mirror",
    ]
    n = max(20, int(tokens / 1.6))
    body = [rng.choice(words) for _ in range(n)]
    codes = [
        "".join(rng.choices(string.ascii_uppercase + string.digits, k=8))
        for _ in range(needles)
    ]
    for i, code in enumerate(codes):
        pos = int(n * (i + 1) / (needles + 1))
        body.insert(pos, f". The secret code number {i + 1} is {code}. ")
    prompt = f"[doc {seed}-{time.time_ns()}] " + " ".join(body)
    prompt += "\n\nList every secret code number and its value from the document above. Answer only with the codes."
    return prompt, codes


SECRET_PATTERNS = [
    (r"github_pat_[A-Za-z0-9_]{20,}", "GitHub PAT"),
    (r"ghp_[A-Za-z0-9]{30,}", "GitHub token"),
    (r"sk-[A-Za-z0-9]{20,}", "OpenAI-style key"),
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", "private key"),
    (
        r"(?i)(api[_-]?key|secret|password)\s*[:=]\s*['\"][^'\"]{12,}",
        "credential assignment",
    ),
]


def scan_secrets(root):
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d
            for d in dirnames
            if d not in (".git", "node_modules", "__pycache__", ".venv")
        ]
        for filename in filenames:
            path = os.path.join(dirpath, filename)
            if os.path.getsize(path) > 2_000_000:
                continue
            try:
                with open(path, "r", errors="ignore") as f:
                    text = f.read()
            except Exception:
                continue
            for pattern, label in SECRET_PATTERNS:
                for m in re.finditer(pattern, text):
                    hits.append(
                        {"file": path, "kind": label}
                    )
    return hits


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config")
    ap.add_argument("--context", type=int)
    ap.add_argument("--soak", type=int, help="concurrent full-length requests")
    ap.add_argument("--baseline-hash")
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--min-decode", type=float)
    ap.add_argument("--min-prefill", type=float)
    ap.add_argument("--prefill-length", type=int, default=4096)
    ap.add_argument(
        "--allow-skip",
        default="equivalence,speed,soak",
        help="comma separated gates whose skip is acceptable; these three only run when their inputs are given",
    )
    ap.add_argument("--scan-secrets", metavar="DIR")
    ap.add_argument("--out", default="gates.json")
    args = ap.parse_args()

    if args.scan_secrets:
        hits = scan_secrets(args.scan_secrets)
        print(json.dumps({"hits": hits}, indent=2))
        sys.exit(1 if hits else 0)

    if not args.config:
        ap.error("--config is required for server checks")
    with open(args.config, encoding="utf-8-sig") as f:
        cfg = json.load(f)
    g = Gate(cfg, args)
    print(f"gates for {cfg.get('name', args.config)} at {g.base}")
    g.run()

    statuses = [r["status"] for r in g.results]
    allowed = {s.strip() for s in args.allow_skip.split(",") if s.strip()}
    skipped = sorted({r["gate"] for r in g.results if r["status"] == "skip"})
    unallowed = [name for name in skipped if name not in allowed]
    summary = {
        "schema": SCHEMA,
        "config": os.path.abspath(args.config),
        "model": g.model,
        "base_url": g.base,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pass": statuses.count("pass"),
        "fail": statuses.count("fail"),
        "skip": statuses.count("skip"),
        "skipped_gates": skipped,
        "unallowed_skips": unallowed,
        "ok": "fail" not in statuses and not unallowed,
        "gates": g.results,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n{summary['pass']} pass, {summary['fail']} fail, {summary['skip']} skip -> {args.out}"
    )
    if unallowed:
        print(
            "skipped gates are not evidence: "
            + ", ".join(unallowed)
            + ". Re-run with the inputs they need, or pass --allow-skip "
            + ",".join(unallowed)
            + " if the capability is genuinely absent."
        )
    sys.exit(0 if summary["ok"] else 1)


if __name__ == "__main__":
    main()
