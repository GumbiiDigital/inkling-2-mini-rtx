#!/usr/bin/env python3
"""Comprehensive local mock-upstream HTTP + unit test suite for:
  - consensus_v5_proxy.py (RTX PRO 6000 / G4 v5.5)
  - verify_proxy.py (RTX 5090 v3.3)

Tests all 4 general-purpose proxy upgrades end-to-end over real localhost HTTP/SSE sockets:
  1. Quorum-2 Early-Cancellation on N=4 Tool DeepConf (proving <0.5s return with 10s stragglers)
  2. Uncertainty-Gated N=2 Tool DeepConf on 5090 (fast-path N=1, low-DeepConf N=2, SSE streaming, -direct/-verified bypass)
  3. Real-Time Loop / Rumination Guard + default TOOL_THINK_BUDGET=20480 (both proxies)
  4. Prefix-Preserving Context Compaction above 85% / HTTP 400 avail<4096 + KV cache safety (both proxies)
"""
import http.server
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
V55_PATH = BASE_DIR / "consensus_v5_proxy.py"
V33_PATH = BASE_DIR / "verify_proxy.py"


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_logprobs(n, val):
    return [{"token": f"t{i}", "logprob": val} for i in range(n)]


def _send_sse_completion(
    handler,
    *,
    model="test-model",
    reasoning="",
    content="",
    tool_calls=None,
    r_lp=-0.20,
    c_lp=-0.05,
    ptok=1000,
    cached_tokens=800,
    rtok=200,
    ctok=250,
    finish_reason=None,
    chunk_delay=0.0,
    chunk_size=120,
    use_chunked_te=False,
    on_disconnect=None,
):
    """Stream an OpenAI-compatible SSE completion from the mock server."""
    cid = "chatcmpl-mock"
    created = int(time.time())
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    if use_chunked_te:
        handler.send_header("Transfer-Encoding", "chunked")
    handler.send_header("Connection", "close")
    handler.end_headers()

    def write_frame(raw_bytes):
        if use_chunked_te:
            hdr = f"{len(raw_bytes):x}\r\n".encode("ascii")
            handler.wfile.write(hdr + raw_bytes + b"\r\n")
        else:
            handler.wfile.write(raw_bytes)
        handler.wfile.flush()

    def emit(obj):
        write_frame(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")

    try:
        emit({
            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        })
        if reasoning:
            chunks = [reasoning[i : i + chunk_size] for i in range(0, len(reasoning), chunk_size)]
            for idx, ch_txt in enumerate(chunks):
                if chunk_delay > 0:
                    time.sleep(chunk_delay)
                lp = {"reasoning_content": _make_logprobs(4, r_lp)} if idx == 0 else None
                ch_obj = {"index": 0, "delta": {"reasoning_content": ch_txt}, "finish_reason": None}
                if lp:
                    ch_obj["logprobs"] = lp
                emit({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [ch_obj]})
        if content:
            ch_obj = {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
                "logprobs": {"content": _make_logprobs(4, c_lp)},
            }
            emit({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [ch_obj]})
        if tool_calls:
            # Stream tool_calls split across 2 deltas to exercise SSE delta reassembly!
            for idx, tc in enumerate(tool_calls):
                fn = tc["function"]
                args_str = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
                mid = max(1, len(args_str) // 2)
                emit({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {"tool_calls": [{
                            "index": idx,
                            "id": tc.get("id", f"call_{idx}"),
                            "type": "function",
                            "function": {"name": fn["name"], "arguments": args_str[:mid]},
                        }]},
                        "finish_reason": None,
                    }],
                })
                if len(args_str) > mid:
                    emit({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {"tool_calls": [{
                                "index": idx,
                                "function": {"arguments": args_str[mid:]},
                            }]},
                            "finish_reason": None,
                        }],
                    })
        fin = finish_reason or ("tool_calls" if tool_calls else "stop")
        emit({
            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
        })
        emit({
            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "total_tokens": ptok + ctok,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": rtok},
            },
        })
        write_frame(b"data: [DONE]\n\n")
        if use_chunked_te:
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError, OSError):
        if on_disconnect:
            on_disconnect()


class MockUpstream:
    """Configurable local mock OpenAI SSE + JSON upstream server."""
    def __init__(self):
        self.port = _free_port()
        self.lock = threading.Lock()
        self.requests = []
        self.disconnects = 0
        self.scenario = None
        self.call_idx = 0
        parent = self

        class MockHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.rstrip("/") == "/health":
                    raw = json.dumps({"status": "ok"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path.rstrip("/") == "/v1/models":
                    raw = json.dumps({"object": "list", "data": [{"id": "mock-model"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n)
                body = json.loads(raw)
                with parent.lock:
                    idx = parent.call_idx
                    parent.call_idx += 1
                    parent.requests.append(body)
                    fn = parent.scenario
                if fn is None:
                    self.send_response(500)
                    self.end_headers()
                    return
                fn(self, idx, body)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), MockHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def reset(self, scenario):
        with self.lock:
            self.requests = []
            self.disconnects = 0
            self.call_idx = 0
            self.scenario = scenario

    def note_disconnect(self):
        with self.lock:
            self.disconnects += 1

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


class ProxyProcess:
    def __init__(self, script_path, upstream_port, extra_env=None):
        self.port = _free_port()
        env = dict(os.environ)
        env.pop("TENSORFOLD_API_KEY", None)
        env["UPSTREAM"] = f"http://127.0.0.1:{upstream_port}"
        env["BIND"] = "127.0.0.1"
        env["PORT"] = str(self.port)
        if extra_env:
            env.update(extra_env)
        self.logs = []
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(script_path)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._reader = threading.Thread(target=self._read_logs, daemon=True)
        self._reader.start()
        self._wait_ready()

    def _read_logs(self):
        for line in self.proc.stdout:
            self.logs.append(line.rstrip("\n"))

    def _wait_ready(self):
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.05)
        raise RuntimeError(f"Proxy failed to start on port {self.port}. Logs:\n" + "\n".join(self.logs))

    def get_json(self, path, headers=None, timeout=10):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers=headers or {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())

    def post_json(self, body, headers=None, timeout=20):
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps(body).encode("utf-8"),
            hdrs,
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())

    def post_sse(self, body, timeout=20):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps(body).encode("utf-8"),
            {"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        comments = []
        events = []
        done = False
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = r.status
            for raw_line in r:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                if line.startswith(":"):
                    comments.append(line)
                elif line.startswith("data:"):
                    p = line[5:].strip()
                    if p == "[DONE]":
                        done = True
                    else:
                        events.append(json.loads(p))
        return status, comments, events, done

    def clear_logs(self):
        self.logs.clear()

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
        },
    },
]


def _make_tc(name, args, tc_id="call_1"):
    return [{"id": tc_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]


def _send_json_400(handler, msg):
    raw = json.dumps({"error": {"message": msg}}).encode()
    handler.send_response(400)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(raw)


def _send_json_200(handler, model="mock-model", content="ok", tool_calls=None, r_lp=-0.2, ptok=1000, cached_tokens=900):
    msg = {"role": "assistant", "content": content, "reasoning_content": "Clean thinking."}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    obj = {
        "id": "chatcmpl-json",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": "tool_calls" if tool_calls else "stop",
            "logprobs": {"reasoning_content": _make_logprobs(4, r_lp), "content": _make_logprobs(2, -0.05)},
        }],
        "usage": {
            "prompt_tokens": ptok,
            "completion_tokens": 120,
            "total_tokens": ptok + 120,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": 80},
        },
    }
    raw = json.dumps(obj).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(raw)


def run_unit_tests():
    results = []
    for label, path in [("v5.5", V55_PATH), ("v3.3", V33_PATH)]:
        mod = _load_module(f"mod_{label.replace('.', '_')}", path)

        # 1. Loop detector: zero false positives on normal code, math, whitespace
        normal_code = "\n".join(
            f"def compute_metric_{i}(xs, scale={i + 1}):\n    return sum((x * {i + 3} + {i}) for x in xs) / max(1, len(xs) + scale)"
            for i in range(45)
        )
        assert not mod._detect_reasoning_loop(normal_code), f"{label}: false positive on normal code"

        normal_math = "\n".join(
            f"Step {i}: Let a_{i} = ({i}*k + {i*i+1})/(k+{i+2}). Taking derivative w.r.t k gives ({(i+1)*(i+2) - i*i - 1})/(k+{i+2})^2."
            for i in range(45)
        )
        assert not mod._detect_reasoning_loop(normal_math), f"{label}: false positive on normal math"

        indented_code = "\n".join(
            f"                # Branch {i}: validate record_{i} against schema_{i}\n"
            + (" " * 70 + "\n")
            + f"                if record_{i}.get('field_{i}') != expected_{i}:\n"
            + f"                    raise ValueError(f'mismatch at index {i}: {{record_{i}}}')\n"
            for i in range(20)
        )
        assert not mod._detect_reasoning_loop(indented_code), f"{label}: false positive on heavily indented code with 70-space blank lines"

        # Degenerate newline/whitespace loop IS caught by zlib compression ratio < 0.14
        ws_loop = "    \n" * 600
        assert mod._detect_reasoning_loop(ws_loop), f"{label}: missed degenerate whitespace loop"

        # Loop detector: catches 64-char chunk repeated >= 6 times
        chunk64 = "Wait, let me double check whether the index starts at zero or one in this parser. "
        assert len(chunk64) >= 64
        assert mod._detect_reasoning_loop("Initial thought. " + chunk64 * 6), f"{label}: missed 64-char x6 repeat"

        # Loop detector: catches short compression-ratio < 0.14 loop
        short_loop = "Hmm wait. " * 200
        assert mod._detect_reasoning_loop(short_loop), f"{label}: missed low-compression loop"

        # 2. Context compaction unit tests
        small_body = {
            "model": "mock-model",
            "tools": SAMPLE_TOOLS,
            "messages": [{"role": "system", "content": "sys"}] + [{"role": "tool", "content": "x" * 5000} for _ in range(12)],
        }
        out_pro, did_pro = mod._maybe_compact_proactive(small_body)
        assert not did_pro and out_pro is small_body, f"{label}: proactive compaction fired below 85%!"

        # Oversized (>713K chars)
        big_msgs = [{"role": "system", "content": "SYSTEM_PROMPT_" + "S" * 10000}]
        for i in range(12):
            big_msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"HEAD_{i}_" + ("A" * 65000) + f"_TAIL_{i}"})
        for i in range(8):
            big_msgs.append({"role": "tool" if i % 2 else "assistant", "content": f"RECENT_{i}_" + ("R" * 4000)})
        big_body = {"model": "mock-model", "tools": SAMPLE_TOOLS, "messages": big_msgs}
        out_big, did_big = mod._maybe_compact_proactive(big_body)
        assert did_big, f"{label}: proactive compaction did not fire above 85%!"
        assert out_big["messages"][0] == big_msgs[0], f"{label}: messages[0] was mutated!"
        assert out_big["tools"] == SAMPLE_TOOLS, f"{label}: tools schema was mutated!"
        assert out_big["messages"][-8:] == big_msgs[-8:], f"{label}: last 8 messages were mutated!"
        assert "compacted " in out_big["messages"][1]["content"], f"{label}: oldest tool message not compacted!"
        assert out_big["messages"][1]["content"].startswith("HEAD_0_"), f"{label}: compacted prefix lost!"
        assert out_big["messages"][1]["content"].endswith("_TAIL_0"), f"{label}: compacted suffix lost!"
        # Idempotency check on already-compacted message
        c1_len = len(out_big["messages"][1]["content"])
        assert c1_len < 2000, f"{label}: compacted length unexpected: {c1_len}"

        # Dynamic target char reduction from TensorFold's exact 273465-token overflow error
        tf_err = (
            "This server's maximum context length is 262144 tokens, but the rendered prompt has 273465 tokens "
            "and leaves no room for a reply, which exceeds the context window. Compact or shorten the conversation."
        )
        assert mod._calc_compact_target_chars(tf_err) == (273465 - (262144 - 16384)) * 4, f"{label}: wrong dynamic target"
        tf_err_320k = (
            "This server's maximum context length is 262144 tokens, but the rendered prompt has 320000 tokens "
            "and leaves no room for a reply, which exceeds the context window. Compact or shorten the conversation."
        )
        assert mod._calc_compact_target_chars(tf_err_320k) == (320000 - (262144 - 16384)) * 4, f"{label}: wrong 320K target"

        results.append(f"PASS unit/{label}: loop-guard (0 FP, 100% TP) + context-compact invariants + dynamic overflow target")
    return results


def run_e2e_tests():
    results = []
    mock = MockUpstream()
    p55 = ProxyProcess(V55_PATH, mock.port, extra_env={"TOOL_CONSENSUS_N": "4", "TOOL_CONSENSUS_RTOK": "2500"})
    p33 = ProxyProcess(V33_PATH, mock.port, extra_env={"TOOL_CONSENSUS_N": "2", "TOOL_CONSENSUS_RTOK": "6000"})

    try:
        # ------------------------------------------------------------------
        # TEST 1a (v5.5): Quorum-2 Early-Cancellation cancels 10s straggler in <0.5s
        # ------------------------------------------------------------------
        def scen_quorum2_uncertain_c1(handler, idx, body):
            if idx == 0:
                # c1: uncertain -> escalates +3 parallel
                _send_sse_completion(
                    handler, reasoning="Unsure about which file...", tool_calls=_make_tc("read_file", {"path": "wrong.py"}),
                    r_lp=-1.25, rtok=300, ctok=340, ptok=2000, cached_tokens=1800,
                )
            elif idx in (1, 2):
                # 2 fast agreeing clean confident workers with different DeepConf (-0.25 vs -0.04)
                lp = -0.25 if idx == 1 else -0.04
                time.sleep(0.02 if idx == 1 else 0.05)
                _send_sse_completion(
                    handler, reasoning=f"Confident choice idx={idx}", tool_calls=_make_tc("read_file", {"path": "right.py"}, f"call_{idx}"),
                    r_lp=lp, rtok=250, ctok=290, ptok=2000, cached_tokens=1950,
                )
            else:
                # 10-second slow straggler! Must be cancelled immediately when quorum-2 forms!
                def slow_stream():
                    _send_sse_completion(
                        handler, reasoning="Slow straggler " * 40, tool_calls=_make_tc("bash", {"cmd": "sleep 10"}),
                        r_lp=-0.30, rtok=900, ctok=950, chunk_delay=1.0, chunk_size=30,
                        on_disconnect=mock.note_disconnect,
                    )
                slow_stream()

        mock.reset(scen_quorum2_uncertain_c1)
        p55.clear_logs()
        t0 = time.time()
        code, resp = p55.post_json({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Inspect the repo"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        elapsed = time.time() - t0
        assert code == 200, f"Expected 200, got {code}"
        assert elapsed < 0.5, f"Quorum-2 did NOT cancel slow straggler fast enough: {elapsed:.2f}s"
        meta = resp["consensus_meta"]
        assert meta["quorum_cancelled"] is True, f"Expected quorum_cancelled=True, got {meta}"
        assert meta["n_samples"] == 3, f"Expected 3 samples (c1 + 2 agreeing), got {meta['n_samples']}"
        win_tc = resp["choices"][0]["message"]["tool_calls"][0]
        assert json.loads(win_tc["function"]["arguments"]) == {"path": "right.py"}, f"Wrong quorum winner: {win_tc}"
        # Higher DeepConf winner (-0.04 -> call_2) must be picked over (-0.25 -> call_1)!
        assert win_tc["id"] == "call_2", f"Expected higher-DeepConf winner call_2, got {win_tc['id']}"
        assert resp["usage"]["prompt_tokens_details"]["cached_tokens"] == 1800 + 1950 + 1950
        # Give straggler thread a brief beat to notice socket teardown
        time.sleep(0.15)
        assert any("qcancel=1" in ln for ln in p55.logs), f"Missing qcancel=1 telemetry in logs: {p55.logs}"
        results.append(f"PASS e2e/v5.5 Quorum-2 cancels 10s straggler in {elapsed:.3f}s (winner=higher-DeepConf, cached_tokens ok)")

        # ------------------------------------------------------------------
        # TEST 1b (v5.5): Quorum-2 with clean c1 (deep_think) + 1 agreeing worker cancels TWO 10s stragglers!
        # ------------------------------------------------------------------
        def scen_quorum2_deep_c1(handler, idx, body):
            if idx == 0:
                _send_sse_completion(
                    handler, reasoning="Deep clean reasoning.", tool_calls=_make_tc("read_file", {"path": "target.py"}, "call_c1"),
                    r_lp=-0.30, rtok=3000, ctok=3100, ptok=1500, cached_tokens=1400,
                )
            elif idx == 1:
                time.sleep(0.02)
                _send_sse_completion(
                    handler, reasoning="Quick agreeing confirmation.", tool_calls=_make_tc("read_file", {"path": "target.py"}, "call_w1"),
                    r_lp=-0.06, rtok=400, ctok=450, ptok=1500, cached_tokens=1480,
                )
            else:
                # 10s straggler sleeping BEFORE even sending headers!
                time.sleep(10.0)
                _send_sse_completion(handler, reasoning="Never reached", tool_calls=_make_tc("bash", {"cmd": "ls"}))

        mock.reset(scen_quorum2_deep_c1)
        t0 = time.time()
        code, resp = p55.post_json({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Deep check"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        elapsed = time.time() - t0
        assert code == 200 and elapsed < 0.5, f"Quorum-2 (c1+w1) took {elapsed:.2f}s"
        assert resp["consensus_meta"]["quorum_cancelled"] is True
        assert resp["consensus_meta"]["n_samples"] == 2
        assert resp["choices"][0]["message"]["tool_calls"][0]["id"] == "call_w1"
        results.append(f"PASS e2e/v5.5 Quorum-2 (clean c1 + 1 worker) cancels 2 pre-header 10s stragglers in {elapsed:.3f}s")

        # ------------------------------------------------------------------
        # TEST 1c (v5.5): Non-quorum fallback scores all 4 identically to v5.4
        # ------------------------------------------------------------------
        def scen_no_quorum_4way(handler, idx, body):
            # 4 distinct tool calls, idx=2 has highest DeepConf (-0.05)
            paths = ["a.py", "b.py", "best.py", "d.py"]
            lps = [-1.15, -0.45, -0.05, -0.60]
            _send_sse_completion(
                handler, reasoning=f"Candidate {idx}", tool_calls=_make_tc("read_file", {"path": paths[idx]}, f"call_{idx}"),
                r_lp=lps[idx], rtok=200, ctok=250, ptok=1200, cached_tokens=1000,
            )

        mock.reset(scen_no_quorum_4way)
        code, resp = p55.post_json({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Split decision"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200
        assert resp["consensus_meta"]["quorum_cancelled"] is False
        assert resp["consensus_meta"]["n_samples"] == 4
        assert json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"path": "best.py"}
        results.append("PASS e2e/v5.5 Non-quorum 4-way fallback scores all 4 and picks highest-DeepConf winner")

        # ------------------------------------------------------------------
        # TEST 1d (v5.5): Fast-path N=1 + default TOOL_THINK_BUDGET=20480 + chunked TE SSE
        # ------------------------------------------------------------------
        def scen_fast_chunked(handler, idx, body):
            _send_sse_completion(
                handler, reasoning="Quick clean plan.", tool_calls=_make_tc("read_file", {"path": "main.py"}),
                r_lp=-0.18, rtok=350, ctok=400, ptok=2000, cached_tokens=1900, use_chunked_te=True,
            )

        mock.reset(scen_fast_chunked)
        code, resp = p55.post_json({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Read main.py"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200
        assert len(mock.requests) == 1
        assert mock.requests[0]["thinking_budget"] == 20480
        assert mock.requests[0]["answer_max"] == 8192
        assert mock.requests[0]["logprobs"] is True
        assert resp["consensus_meta"]["mode"] == "tool_fast_path"
        assert resp["consensus_meta"]["n_samples"] == 1
        assert resp["consensus_meta"]["quorum_cancelled"] is False
        results.append("PASS e2e/v5.5 Fast-path N=1 + TOOL_THINK_BUDGET=20480 + chunked TE SSE parsing")

        # ------------------------------------------------------------------
        # TEST 2 (v3.3 5090): Uncertainty-Gated N=2 Tool DeepConf
        # ------------------------------------------------------------------
        # 2a: Fast-path N=1 on high-DeepConf
        mock.reset(scen_fast_chunked)
        code, resp = p33.post_json({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Read main.py"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200
        assert len(mock.requests) == 1
        assert mock.requests[0]["thinking_budget"] == 20480
        assert mock.requests[0]["answer_max"] == 8192
        assert mock.requests[0]["logprobs"] is True
        assert resp["consensus_meta"]["mode"] == "tool_fast_path"
        assert resp["consensus_meta"]["n_samples"] == 1
        assert resp["usage"]["prompt_tokens_details"]["cached_tokens"] == 1900

        # 2b: Escalates to N=2 on low-DeepConf and picks higher-DeepConf action
        def scen_5090_low_dc(handler, idx, body):
            if idx == 0:
                _send_sse_completion(
                    handler, reasoning="Very hesitant...", tool_calls=_make_tc("bash", {"cmd": "bad"}, "call_low"),
                    r_lp=-1.30, rtok=900, ctok=950, ptok=3000, cached_tokens=2800,
                )
            else:
                _send_sse_completion(
                    handler, reasoning="Clear and confident.", tool_calls=_make_tc("read_file", {"path": "good.py"}, "call_high"),
                    r_lp=-0.12, rtok=600, ctok=650, ptok=3000, cached_tokens=2950,
                )

        mock.reset(scen_5090_low_dc)
        code, resp = p33.post_json({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Debug bug"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200
        assert len(mock.requests) == 2
        assert resp["consensus_meta"]["n_samples"] == 2
        assert resp["consensus_meta"]["mode"] == "tool_deepconf_5090:uncertain"
        assert resp["choices"][0]["message"]["tool_calls"][0]["id"] == "call_high"
        assert resp["usage"]["prompt_tokens_details"]["cached_tokens"] == 2800 + 2950

        # 2b2: Escalates to N=2 on deep thinking (rtok >= 6000) and picks higher-DeepConf
        def scen_5090_deep_think(handler, idx, body):
            if idx == 0:
                _send_sse_completion(
                    handler, reasoning="Long deep thought...", tool_calls=_make_tc("read_file", {"path": "a.py"}, "call_d1"),
                    r_lp=-0.45, rtok=6500, ctok=6600, ptok=2000, cached_tokens=1900,
                )
            else:
                _send_sse_completion(
                    handler, reasoning="Sharper thought.", tool_calls=_make_tc("read_file", {"path": "b.py"}, "call_d2"),
                    r_lp=-0.10, rtok=1200, ctok=1300, ptok=2000, cached_tokens=1950,
                )

        mock.reset(scen_5090_deep_think)
        code, resp = p33.post_json({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Deep think check"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200 and len(mock.requests) == 2
        assert resp["consensus_meta"]["mode"] == "tool_deepconf_5090:deep_think"
        assert resp["choices"][0]["message"]["tool_calls"][0]["id"] == "call_d2"

        # 2c: SSE streaming on v3.3 with progress comments, reasoning, content, tool_calls, cached_tokens
        mock.reset(scen_5090_low_dc)
        code, comments, events, done = p33.post_sse({
            "model": "mock-model-consensus",
            "messages": [{"role": "user", "content": "Stream debug"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert code == 200 and done
        assert any("[consensus]" in c and "escalated" in c for c in comments), f"Missing SSE progress comment: {comments}"
        rc_stream = "".join((e["choices"][0]["delta"].get("reasoning_content") or "") for e in events if e.get("choices"))
        assert "Clear and confident." in rc_stream
        tc_chunks = [e["choices"][0]["delta"]["tool_calls"] for e in events if e.get("choices") and e["choices"][0]["delta"].get("tool_calls")]
        assert tc_chunks and tc_chunks[0][0]["function"]["name"] == "read_file"
        usage_ev = [e for e in events if e.get("usage")]
        assert usage_ev and usage_ev[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 5750
        assert usage_ev[-1]["consensus_meta"]["n_samples"] == 2

        # 2d: -direct and -verified MUST bypass tool_consensus_5090
        def scen_direct_check(handler, idx, body):
            _send_json_200(handler, tool_calls=_make_tc("bash", {"cmd": "echo hi"}), r_lp=-1.50)

        mock.reset(scen_direct_check)
        code, resp = p33.post_json({
            "model": "mock-model-direct",
            "messages": [{"role": "user", "content": "Direct call"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200 and len(mock.requests) == 1
        assert "logprobs" not in mock.requests[0]
        assert "consensus_meta" not in resp

        mock.reset(scen_direct_check)
        code, resp = p33.post_json({
            "model": "mock-model-verified",
            "messages": [{"role": "user", "content": "Verified with tools"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200 and len(mock.requests) == 1
        assert "consensus_meta" not in resp
        results.append("PASS e2e/v3.3 5090 Tool DeepConf: N=1 fast-path, N=2 low-DeepConf escalation, SSE streaming, -direct/-verified bypass")

        # ------------------------------------------------------------------
        # TEST 3 (BOTH v5.5 & v3.3): Real-Time Loop-Guard aborts runaway SSE loop & succeeds on retry
        # ------------------------------------------------------------------
        for label, proxy in [("v5.5", p55), ("v3.3", p33)]:
            def scen_loop_guard(handler, idx, body):
                if idx == 0:
                    # Runaway rumination loop streamed in chunks!
                    loop_phrase = "Wait, let me re-verify step 1 carefully before calling the tool. Let me check again. "
                    _send_sse_completion(
                        handler,
                        reasoning=loop_phrase * 80,  # ~6,800 chars of pure loop
                        tool_calls=_make_tc("bash", {"cmd": "never"}),
                        r_lp=-0.30,
                        rtok=4000,
                        ctok=4100,
                        chunk_delay=0.01,
                        chunk_size=150,
                        on_disconnect=mock.note_disconnect,
                    )
                else:
                    # Clean retry with tighter soft thinking_budget <= 12288!
                    _send_sse_completion(
                        handler,
                        reasoning="Tight budget landing: directly reading file.",
                        tool_calls=_make_tc("read_file", {"path": "rescued.py"}, "call_rescued"),
                        r_lp=-0.15,
                        rtok=250,
                        ctok=300,
                        ptok=2000,
                        cached_tokens=1950,
                    )

            mock.reset(scen_loop_guard)
            proxy.clear_logs()
            code, resp = proxy.post_json({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "Solve tricky step"}],
                "tools": SAMPLE_TOOLS,
                "max_tokens": 32768,
            })
            assert code == 200, f"{label}: Loop-Guard retry failed with {code}"
            assert len(mock.requests) == 2, f"{label}: Expected 2 upstream calls (aborted loop + 1 retry), got {len(mock.requests)}"
            assert mock.requests[0]["thinking_budget"] == 20480
            assert mock.requests[1]["thinking_budget"] == 12288, f"{label}: Retry thinking_budget={mock.requests[1].get('thinking_budget')}"
            assert mock.requests[1]["answer_max"] == 8192
            assert resp["choices"][0]["message"]["tool_calls"][0]["id"] == "call_rescued"
            time.sleep(0.1)
            assert any("loop-guard: aborted runaway reasoning loop at" in ln for ln in proxy.logs), f"{label}: Missing loop-guard log: {proxy.logs}"
            results.append(f"PASS e2e/{label} Real-Time Loop-Guard aborted runaway SSE stream (disconnects={mock.disconnects}) & succeeded on <=12288 retry")

        # ------------------------------------------------------------------
        # TEST 4 (BOTH v5.5 & v3.3): Prefix-Preserving Context Compaction (400 rescue + KV safety)
        # ------------------------------------------------------------------
        def _build_14msg_convo(bulky_len=20000):
            msgs = [{"role": "system", "content": "SYSTEM_PROMPT_EXACT_PREFIX_" + ("S" * 4000)}]
            for i in range(5):
                msgs.append({
                    "role": "tool",
                    "tool_call_id": f"old_{i}",
                    "content": f"OLD_HEAD_{i}_" + ("X" * bulky_len) + f"_OLD_TAIL_{i}",
                })
            # 8 most recent messages (must remain 100% verbatim!)
            for i in range(8):
                role = "tool" if i % 2 == 1 else "assistant"
                msgs.append({
                    "role": role,
                    "content": f"RECENT_{i}_" + ("Y" * 10000 if role == "tool" else "assistant turn"),
                })
            return msgs

        for label, proxy in [("v5.5", p55), ("v3.3", p33)]:
            # 4a: Reactive HTTP 400 (avail=687 < 4096, simulating 261,457-token openlibrary overflow!)
            def scen_400_compact(handler, idx, body):
                total_chars = sum(len(str(m.get("content") or "")) for m in body["messages"])
                if total_chars > 120000:
                    _send_json_400(handler, "prompt has 261457 tokens; you may request at most 687 reply tokens")
                else:
                    _send_sse_completion(
                        handler,
                        reasoning="Compacted context fits cleanly.",
                        tool_calls=_make_tc("read_file", {"path": "fits.py"}, "call_fit"),
                        r_lp=-0.15,
                        rtok=200,
                        ctok=240,
                        ptok=245000,
                        cached_tokens=200000,
                    )

            msgs_14 = _build_14msg_convo(bulky_len=20000)  # ~144K chars
            mock.reset(scen_400_compact)
            proxy.clear_logs()
            code, resp = proxy.post_json({
                "model": "mock-model",
                "messages": msgs_14,
                "tools": SAMPLE_TOOLS,
                "max_tokens": 32768,
            })
            assert code == 200, f"{label}: 400 context-compact failed: {code} {resp}"
            assert len(mock.requests) == 2, f"{label}: expected 2 calls (400 -> compacted 200), got {len(mock.requests)}"
            retried = mock.requests[1]
            assert retried["messages"][0] == msgs_14[0], f"{label}: system prompt mutated!"
            assert retried["tools"] == mock.requests[0]["tools"], f"{label}: tools schema mutated by compaction!"
            assert retried["messages"][-8:] == msgs_14[-8:], f"{label}: last 8 messages mutated!"
            assert "compacted " in retried["messages"][1]["content"], f"{label}: old tool msg 1 not compacted!"
            assert retried["messages"][1]["content"].startswith("OLD_HEAD_0_")
            assert retried["messages"][1]["content"].endswith("_OLD_TAIL_0")
            assert any("context-compact: freed" in ln for ln in proxy.logs), f"{label}: missing context-compact log"

            # 4b: Also verify -direct passthrough rescues HTTP 400 avail<4096 via compaction!
            def scen_400_direct(handler, idx, body):
                total_chars = sum(len(str(m.get("content") or "")) for m in body["messages"])
                if total_chars > 120000:
                    _send_json_400(handler, "prompt has 261457 tokens; you may request at most 687 reply tokens")
                else:
                    _send_json_200(handler, tool_calls=_make_tc("read_file", {"path": "direct_fit.py"}))

            mock.reset(scen_400_direct)
            code, resp = proxy.post_json({
                "model": "mock-model-direct",
                "messages": msgs_14,
                "tools": SAMPLE_TOOLS,
                "max_tokens": 32768,
            })
            assert code == 200 and len(mock.requests) == 2
            assert mock.requests[1]["messages"][0] == msgs_14[0]
            assert mock.requests[1]["messages"][-8:] == msgs_14[-8:]

            # 4c: KV cache safety — HTTP 400 with avail=8192 (>=4096) clamps max_tokens WITHOUT touching messages!
            def scen_400_clamp_only(handler, idx, body):
                if int(body.get("max_tokens") or 0) > 8192:
                    _send_json_400(handler, "prompt has 253952 tokens; you may request at most 8192 reply tokens")
                else:
                    _send_sse_completion(
                        handler,
                        reasoning="Clamped only, KV intact.",
                        tool_calls=_make_tc("read_file", {"path": "kv_intact.py"}),
                        r_lp=-0.15,
                        rtok=200,
                        ctok=240,
                    )

            mock.reset(scen_400_clamp_only)
            code, resp = proxy.post_json({
                "model": "mock-model",
                "messages": msgs_14,
                "tools": SAMPLE_TOOLS,
                "max_tokens": 32768,
            })
            assert code == 200 and len(mock.requests) == 2
            assert mock.requests[1]["max_tokens"] == 8192
            assert mock.requests[1]["messages"] == msgs_14, f"{label}: KV cache violated on avail>=4096!"

            # 4d: Proactive compaction above 85% (>713K chars) compacts BEFORE first upstream call!
            msgs_pro = _build_14msg_convo(bulky_len=150000)  # ~794K chars > 713,031 limit
            mock.reset(scen_fast_chunked)
            proxy.clear_logs()
            code, resp = proxy.post_json({
                "model": "mock-model",
                "messages": msgs_pro,
                "tools": SAMPLE_TOOLS,
                "max_tokens": 32768,
            })
            assert code == 200 and len(mock.requests) == 1
            sent = mock.requests[0]
            assert sent["messages"][0] == msgs_pro[0], f"{label}: proactive compact mutated messages[0]!"
            assert sent["messages"][-8:] == msgs_pro[-8:], f"{label}: proactive compact mutated last 8!"
            assert "compacted " in sent["messages"][1]["content"], f"{label}: proactive compact did not compact oldest tool!"
            assert any("context-compact: freed" in ln for ln in proxy.logs)

            # 4e: Exact TensorFold 273,465-token "leaves no room for a reply" / "context_length_exceeded" HTTP 400 rescue in ONE retry!
            exact_tf_overflow_msg = (
                "This server's maximum context length is 262144 tokens, but the rendered prompt has 273465 tokens "
                "and leaves no room for a reply, which exceeds the context window. Compact or shorten the conversation."
            )
            msgs_273k = _build_14msg_convo(bulky_len=40000)  # 5 old tool msgs * 40K = 200K + 44K = ~244K chars (<713K proactive limit)

            def _send_tf_overflow_400(handler):
                raw = json.dumps({"error": {"code": "context_length_exceeded", "message": exact_tf_overflow_msg}}).encode()
                handler.send_response(400)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Length", str(len(raw)))
                handler.send_header("Connection", "close")
                handler.end_headers()
                handler.wfile.write(raw)

            def scen_tf_273k_overflow(handler, idx, body):
                total_chars = sum(len(str(m.get("content") or "")) for m in body["messages"])
                # Requires >= 110K chars freed in a SINGLE retry (proving dynamic target >= 110,820 chars!)
                if total_chars > 135000:
                    _send_tf_overflow_400(handler)
                else:
                    _send_sse_completion(
                        handler,
                        reasoning="Rescued from 273K context_length_exceeded in one compaction retry.",
                        tool_calls=_make_tc("read_file", {"path": "rescued_273k.py"}, "call_273k"),
                        r_lp=-0.12,
                        rtok=200,
                        ctok=240,
                        ptok=242000,
                        cached_tokens=200000,
                    )

            mock.reset(scen_tf_273k_overflow)
            proxy.clear_logs()
            code, resp = proxy.post_json({
                "model": "mock-model",
                "messages": msgs_273k,
                "tools": SAMPLE_TOOLS,
                "max_tokens": 32768,
            })
            assert code == 200, f"{label}: 273K leaves-no-room 400 rescue failed: {code} {resp}"
            assert len(mock.requests) == 2, f"{label}: expected 1 compaction retry (2 calls total), got {len(mock.requests)}"
            retried_273k = mock.requests[1]
            orig_chars_273k = sum(len(str(m.get("content") or "")) for m in msgs_273k)
            new_chars_273k = sum(len(str(m.get("content") or "")) for m in retried_273k["messages"])
            assert orig_chars_273k - new_chars_273k >= 110000, f"{label}: dynamic target freed too little: {orig_chars_273k - new_chars_273k}"
            assert retried_273k["messages"][0] == msgs_273k[0], f"{label}: 273K compact mutated messages[0]!"
            assert retried_273k["tools"] == mock.requests[0]["tools"], f"{label}: 273K compact mutated tools!"
            assert retried_273k["messages"][-8:] == msgs_273k[-8:], f"{label}: 273K compact mutated last 8!"
            assert resp["choices"][0]["message"]["tool_calls"][0]["id"] == "call_273k"

            # Also verify -direct passthrough rescues exact 273K "leaves no room for a reply" HTTP 400 in 1 retry
            def scen_tf_273k_direct(handler, idx, body):
                total_chars = sum(len(str(m.get("content") or "")) for m in body["messages"])
                if total_chars > 135000:
                    _send_tf_overflow_400(handler)
                else:
                    _send_json_200(handler, tool_calls=_make_tc("read_file", {"path": "direct_273k.py"}, "call_d273k"))

            mock.reset(scen_tf_273k_direct)
            code, resp = proxy.post_json({
                "model": "mock-model-direct",
                "messages": msgs_273k,
                "tools": SAMPLE_TOOLS,
                "max_tokens": 32768,
            })
            assert code == 200 and len(mock.requests) == 2
            assert mock.requests[1]["messages"][0] == msgs_273k[0]
            assert mock.requests[1]["messages"][-8:] == msgs_273k[-8:]

            results.append(
                f"PASS e2e/{label} Context-Compact: rescued 261K avail<4096 + 273K 'leaves no room for a reply' (tool + -direct, 1 retry, >={orig_chars_273k - new_chars_273k} chars freed), proactive >85%, untouched on avail>=4096"
            )

            # ------------------------------------------------------------------
            # TEST 5 (BOTH v5.5 & v3.3): HTTP 200 SSE in-stream {"error": ...} handling + hollow-stream 502 guard
            # ------------------------------------------------------------------
            def _send_sse_200_error(handler, err_obj):
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream")
                handler.send_header("Cache-Control", "no-cache")
                handler.send_header("Connection", "close")
                handler.end_headers()
                handler.wfile.write(b"data: " + json.dumps(err_obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()

            # 5a: HTTP 200 SSE with TensorFold 273,465-token "leaves no room for a reply" error -> compact + retry -> real 200!
            def scen_sse200_overflow(handler, idx, body):
                total_chars = sum(len(str(m.get("content") or "")) for m in body["messages"])
                if total_chars > 135000:
                    _send_sse_200_error(handler, {"error": {"code": "context_length_exceeded", "message": exact_tf_overflow_msg}})
                else:
                    _send_sse_completion(
                        handler,
                        reasoning="Rescued from HTTP 200 SSE context_length_exceeded.",
                        tool_calls=_make_tc("read_file", {"path": "sse200_compacted.py"}, "call_sse200_c"),
                        r_lp=-0.10,
                        rtok=220,
                        ctok=260,
                        ptok=241000,
                        cached_tokens=190000,
                    )

            mock.reset(scen_sse200_overflow)
            proxy.clear_logs()
            code, resp = proxy.post_json({
                "model": "mock-model",
                "messages": msgs_273k,
                "tools": SAMPLE_TOOLS,
                "max_tokens": 32768,
            })
            assert code == 200, f"{label}: HTTP 200 SSE overflow rescue failed: {code} {resp}"
            assert len(mock.requests) == 2, f"{label}: expected 2 calls (SSE error -> compacted 200), got {len(mock.requests)}"
            assert resp["choices"][0]["message"]["tool_calls"][0]["id"] == "call_sse200_c"
            assert resp["usage"]["prompt_tokens"] == 241000 and resp["usage"]["completion_tokens"] == 260
            assert mock.requests[1]["messages"][0] == msgs_273k[0]
            assert mock.requests[1]["messages"][-8:] == msgs_273k[-8:]

            # 5b: HTTP 200 SSE with "request at most 4096 reply tokens" -> clamp max_tokens=4096 (KV untouched!) -> real 200!
            def scen_sse200_clamp(handler, idx, body):
                if int(body.get("max_tokens") or 0) > 4096:
                    _send_sse_200_error(
                        handler,
                        {"error": {"message": "prompt has 258048 tokens; you may request at most 4096 reply tokens"}},
                    )
                else:
                    _send_sse_completion(
                        handler,
                        reasoning="Clamped from HTTP 200 SSE error with KV intact.",
                        tool_calls=_make_tc("read_file", {"path": "sse200_clamped.py"}, "call_sse200_cl"),
                        r_lp=-0.12,
                        rtok=180,
                        ctok=210,
                        ptok=258048,
                        cached_tokens=250000,
                    )

            mock.reset(scen_sse200_clamp)
            code, resp = proxy.post_json({
                "model": "mock-model",
                "messages": msgs_14,
                "tools": SAMPLE_TOOLS,
                "max_tokens": 32768,
            })
            assert code == 200 and len(mock.requests) == 2
            assert mock.requests[1]["max_tokens"] == 4096
            assert mock.requests[1]["messages"] == msgs_14, f"{label}: SSE 200 clamp mutated messages!"
            assert resp["choices"][0]["message"]["tool_calls"][0]["id"] == "call_sse200_cl"
            assert resp["usage"]["prompt_tokens"] == 258048

            # 5c: Unrecoverable HTTP 200 SSE error MUST return HTTP 400 (NEVER 200!)
            def scen_sse200_fatal(handler, idx, body):
                _send_sse_200_error(handler, {"error": {"code": "invalid_request_error", "message": "bad tool schema"}})

            mock.reset(scen_sse200_fatal)
            try:
                proxy.post_json({
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "trigger error"}],
                    "tools": SAMPLE_TOOLS,
                    "max_tokens": 32768,
                })
                raise AssertionError(f"{label}: unrecoverable SSE error returned HTTP 200!")
            except urllib.error.HTTPError as he:
                assert he.code == 400, f"{label}: expected 400 on unrecoverable SSE error, got {he.code}"
                err_body = json.loads(he.read())
                assert err_body["error"]["code"] == "invalid_request_error"

            # 5d: Hollow HTTP 200 SSE stream (no choices/usage) MUST return HTTP 502 (NEVER hollow 200!)
            def scen_sse200_hollow(handler, idx, body):
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream")
                handler.send_header("Connection", "close")
                handler.end_headers()
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()

            mock.reset(scen_sse200_hollow)
            try:
                proxy.post_json({
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "hollow stream"}],
                    "tools": SAMPLE_TOOLS,
                    "max_tokens": 32768,
                })
                raise AssertionError(f"{label}: hollow SSE stream returned HTTP 200!")
            except urllib.error.HTTPError as he:
                assert he.code == 502, f"{label}: expected 502 on hollow SSE stream, got {he.code}"

            results.append(
                f"PASS e2e/{label} HTTP-200 SSE Error Guard: rescued 273K SSE overflow + 4096 SSE clamp, rejected fatal SSE -> 400 & hollow SSE -> 502"
            )

    finally:
        p55.stop()
        p33.stop()
        mock.stop()

    return results


def run_auth_tests():
    results = []
    secret = "test-secret-token-verify-auth"
    mock = MockUpstream()
    p55 = ProxyProcess(V55_PATH, mock.port, extra_env={"TENSORFOLD_API_KEY": secret})
    p33 = ProxyProcess(V33_PATH, mock.port, extra_env={"TENSORFOLD_API_KEY": secret})
    try:
        def scen_ok(handler, idx, body):
            raw = json.dumps({
                "id": "chatcmpl-auth",
                "object": "chat.completion",
                "model": body.get("model", "mock-model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 16, "completion_tokens": 2, "total_tokens": 18},
            }).encode()
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(raw)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(raw)

        mock.reset(scen_ok)

        for label, proxy in (("v5.5", p55), ("v3.3", p33)):
            # 1. /health MUST succeed unauthenticated
            st, body = proxy.get_json("/health")
            assert st == 200 and body.get("status") == "ok", f"{label}: /health failed: {st} {body}"

            # 2. Missing Bearer token -> 401 on both GET /v1/models and POST /v1/chat/completions
            for call_name, fn in (
                ("GET /v1/models (no auth)", lambda: proxy.get_json("/v1/models")),
                ("GET /v1/models (wrong auth)", lambda: proxy.get_json("/v1/models", headers={"Authorization": "Bearer wrong-token"})),
                ("POST /v1/chat/completions (no auth)", lambda: proxy.post_json({"model": "mock-model-direct", "messages": [{"role": "user", "content": "hi"}]})),
                ("POST /v1/chat/completions (wrong auth)", lambda: proxy.post_json({"model": "mock-model-direct", "messages": [{"role": "user", "content": "hi"}]}, headers={"Authorization": "Bearer wrong-token"})),
            ):
                try:
                    fn()
                    raise AssertionError(f"{label}: {call_name} unexpectedly succeeded without valid Bearer token!")
                except urllib.error.HTTPError as he:
                    assert he.code == 401, f"{label}: {call_name} expected 401, got {he.code}"

            # 3. Valid Bearer token -> 200 on both GET /v1/models and POST /v1/chat/completions
            auth_hdr = {"Authorization": f"Bearer {secret}"}
            st, models = proxy.get_json("/v1/models", headers=auth_hdr)
            assert st == 200 and isinstance(models.get("data"), list), f"{label}: valid GET /v1/models failed: {st}"

            st, resp = proxy.post_json(
                {"model": "mock-model-direct", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32},
                headers=auth_hdr,
            )
            assert st == 200 and resp["choices"][0]["message"]["content"] == "OK", f"{label}: valid POST failed: {st}"

        results.append(
            "PASS e2e/auth: both v5.5 & v3.3 enforce Bearer TENSORFOLD_API_KEY (401 on missing/wrong token, 200 on /health & valid Bearer)"
        )
    finally:
        p55.stop()
        p33.stop()
        mock.stop()
    return results


if __name__ == "__main__":
    all_res = []
    all_res.extend(run_unit_tests())
    all_res.extend(run_e2e_tests())
    all_res.extend(run_auth_tests())
    print("\n=== ALL TESTS PASSED ===")
    for r in all_res:
        print(" ", r)
    print(f"\nTotal passed: {len(all_res)}/{len(all_res)}")
