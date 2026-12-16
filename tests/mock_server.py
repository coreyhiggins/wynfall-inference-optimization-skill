#!/usr/bin/env python3
"""A tiny OpenAI-compatible mock server for testing the harness offline.

  python3 tests/mock_server.py --port 8765

Supports /v1/models, /v1/chat/completions (stream and non-stream), /version,
/metrics, tool calls, response_format and needle retrieval.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"requests": 0, "tokens": 0}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _text(self, text, ctype="text/plain"):
        body = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._json(
                {"object": "list", "data": [{"id": "mock", "object": "model"}]}
            )
        if self.path == "/version":
            return self._json({"version": "mock-1.0"})
        if self.path == "/metrics":
            text = (
                "# HELP vllm:num_requests_running running\n"
                "# TYPE vllm:num_requests_running gauge\n"
                f"vllm:num_requests_running {random.randint(0, 4)}\n"
                f"vllm:num_requests_waiting 0\n"
                f"vllm:gpu_cache_usage_perc 0.31\n"
                f"vllm:prefix_cache_hit_rate 0.62\n"
                f"vllm:spec_decode_num_accepted_tokens_total {STATE['tokens'] // 10}\n"
            )
            return self._text(text, "text/plain; version=0.0.4")
        if self.path == "/health":
            return self._json({"status": "ok"})
        return self._json({"_error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._json({"_error": "not found"}, 404)
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        STATE["requests"] += 1
        messages = body.get("messages") or []
        prompt = "\n".join(str(m.get("content") or "") for m in messages)
        stream = bool(body.get("stream"))

        # Tool round trip
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        if tool_messages:
            return self._respond(
                body,
                "The tool returned " + str(tool_messages[-1].get("content")),
                stream,
            )
        if body.get("tools"):
            if any(m.get("role") == "tool" for m in messages):
                content = "The tool returned ZXCV1234."
                return self._respond(body, content, stream, tool=None)
            call = {
                "id": "call_mock_1",
                "type": "function",
                "function": {"name": "lookup_code", "arguments": '{"user":"ada"}'},
            }
            return self._respond(body, "", stream, tool=[call])

        # Structured output
        if body.get("response_format"):
            return self._respond(
                body,
                json.dumps({"name": "Ada", "age": 36, "tags": ["maths", "chess"]}),
                stream,
            )

        # Reasoning
        if "bat and a ball" in prompt.lower():
            return self._respond(
                body,
                "0.05",
                stream,
                reasoning="Let the ball cost x. The bat is x + 1.00, so 2x + 1.00 = 1.10.",
            )

        # Needles
        codes = re.findall(r"The secret code number \d+ is ([A-Z0-9]{8})", prompt)
        if codes:
            return self._respond(body, " ".join(codes), stream)

        if "READY" in prompt.upper():
            return self._respond(body, "READY", stream)

        # Generic answer long enough to measure decode.
        return self._respond(
            body,
            "Rivers move sediment downstream. Estuaries mix fresh and salt water. "
            "Deltas form where deposition outpaces erosion. " * 3,
            stream,
        )

    def _respond(self, body, content, stream, tool=None, reasoning=None):
        prompt_tokens = max(
            1,
            sum(len(str(m.get("content") or "")) for m in body.get("messages", []))
            // 4,
        )
        completion_tokens = max(
            1, len(content.split()) + (len(reasoning.split()) if reasoning else 0)
        )
        STATE["tokens"] += completion_tokens
        model = body.get("model") or "mock"

        if not stream:
            message = {"role": "assistant", "content": content}
            if reasoning:
                message["reasoning_content"] = reasoning
            if tool:
                message["tool_calls"] = tool
            return self._json(
                {
                    "id": "cmpl-mock",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": "tool_calls" if tool else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
            )

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def send(obj):
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
            self.wfile.flush()

        if tool:
            send(
                {
                    "id": "cmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "tool_calls": tool},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            send(
                {
                    "id": "cmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": "tool_calls"}
                    ],
                }
            )
        else:
            if reasoning:
                for piece in reasoning.split(" "):
                    send(
                        {
                            "id": "cmpl-mock",
                            "object": "chat.completion.chunk",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"reasoning_content": piece + " "},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                    time.sleep(0.002)
            words = content.split(" ") if content else []
            for i, word in enumerate(words):
                send(
                    {
                        "id": "cmpl-mock",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": ("" if i == 0 else " ") + word},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                time.sleep(0.004)
            send(
                {
                    "id": "cmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )

        send(
            {
                "id": "cmpl-mock",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def serve(port=8765):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = serve(args.port)
    print(f"mock server on http://127.0.0.1:{args.port}")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()
