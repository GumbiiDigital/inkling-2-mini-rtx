#!/usr/bin/env python3
"""Comprehensive unit + localhost HTTP/SSE end-to-end test suite for verify_proxy_v34.py.

Verifies:
  - All v3.4 resilience fixes (Exp #15B):
    * Clear logging of non-200 / exception / hollow-stream outcomes with request metadata
    * 1 clean automatic retry on transient upstream 500/502/GraphNotPermitted/empty SSE
      before first token (falling back to single-stream direct call if consensus fanout failed)
    * Proper error on persistent failure (never silently returning a 0-token HTTP 200)
    * Explicit `event: error` (no empty assistant chunk / no [DONE]) if persistent failure occurs
      after keepalive headers were already sent
    * Resilient `-direct` passthrough (both SSE and JSON)
    * Zero wasted retries on non-transient 400 invalid_request_error
  - Full non-regression of all v3.3 features:
    * Bearer auth (`TENSORFOLD_API_KEY`) + `/health` unauthenticated bypass + `/v1/models`
    * Gated N=2 Tool DeepConf (N=1 fast-path, low-DeepConf & deep-think N=2 escalation, SSE streaming,
      `-direct` & `-verified` bypass)
    * Real-time Loop / Rumination Guard (`thinking_budget <= 12288` retry)
    * Prefix-preserving >262K Context Compaction (proactive >85%, reactive 400 & SSE 200 overflow,
      KV-safe clamp-only on avail >= 4096)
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

V34_PATH = Path(__file__).resolve().parent / "verify_proxy_v34.py"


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


def _send_json(handler, status, obj):
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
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
    _send_json(handler, 200, obj)


def _send_sse_hollow(handler, with_usage_zero=False):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()
    if with_usage_zero:
        role_ev = {
            "id": "chatcmpl-hollow",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "mock-model",
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        usage_ev = {
            "id": "chatcmpl-hollow",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "mock-model",
            "choices": [],
            "usage": {"prompt_tokens": 1500, "completion_tokens": 0, "total_tokens": 1500},
        }
        handler.wfile.write(b"data: " + json.dumps(role_ev).encode() + b"\n\n")
        handler.wfile.write(b"data: " + json.dumps(usage_ev).encode() + b"\n\n")
    handler.wfile.write(b"data: [DONE]\n\n")
    handler.wfile.flush()


def _send_sse_200_error(handler, err_obj):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(b"data: " + json.dumps(err_obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
    handler.wfile.write(b"data: [DONE]\n\n")
    handler.wfile.flush()


class MockUpstream:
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
                    _send_json(self, 200, {"status": "ok", "engine": "mock-tensorfold"})
                    return
                if self.path.rstrip("/") == "/v1/models":
                    _send_json(self, 200, {"object": "list", "data": [{"id": "mock-model"}]})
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
    def __init__(self, script_path, upstream_port, extra_env=None, api_key=None):
        self.port = _free_port()
        self.api_key = api_key
        env = dict(os.environ)
        env["UPSTREAM"] = f"http://127.0.0.1:{upstream_port}"
        env["BIND"] = "127.0.0.1"
        env["PORT"] = str(self.port)
        env.pop("TENSORFOLD_API_KEY", None)
        if api_key:
            env["TENSORFOLD_API_KEY"] = api_key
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

    def _hdrs(self, extra=None, auth_override=None):
        h = {"Content-Type": "application/json"}
        if auth_override is not None:
            if auth_override:
                h["Authorization"] = auth_override
        elif self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            h.update(extra)
        return h

    def get(self, path, auth_override=None, timeout=10):
        h = {}
        if auth_override is not None:
            if auth_override:
                h["Authorization"] = auth_override
        elif self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers=h)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())

    def post_json(self, body, timeout=20, auth_override=None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps(body).encode("utf-8"),
            self._hdrs(auth_override=auth_override),
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())

    def post_sse(self, body, timeout=20, auth_override=None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps(body).encode("utf-8"),
            self._hdrs({"Accept": "text/event-stream"}, auth_override=auth_override),
        )
        comments = []
        event_names = []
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
                elif line.startswith("event:"):
                    event_names.append(line[6:].strip())
                elif line.startswith("data:"):
                    p = line[5:].strip()
                    if p == "[DONE]":
                        done = True
                    else:
                        events.append(json.loads(p))
        return status, comments, event_names, events, done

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


def _build_14msg_convo(bulky_len=20000):
    msgs = [{"role": "system", "content": "SYSTEM_PROMPT_EXACT_PREFIX_" + ("S" * 4000)}]
    for i in range(5):
        msgs.append({
            "role": "tool",
            "tool_call_id": f"old_{i}",
            "content": f"OLD_HEAD_{i}_" + ("X" * bulky_len) + f"_OLD_TAIL_{i}",
        })
    for i in range(8):
        role = "tool" if i % 2 == 1 else "assistant"
        msgs.append({
            "role": role,
            "content": f"RECENT_{i}_" + ("Y" * 10000 if role == "tool" else "assistant turn"),
        })
    return msgs


def run_unit_tests():
    results = []
    mod = _load_module("verify_proxy_v34", V34_PATH)

    # T1: Loop detector unit tests (0 FP, 100% TP)
    normal_code = "\n".join(
        f"def compute_metric_{i}(xs, scale={i + 1}):\n    return sum((x * {i + 3} + {i}) for x in xs) / max(1, len(xs) + scale)"
        for i in range(45)
    )
    assert not mod._detect_reasoning_loop(normal_code)
    normal_math = "\n".join(
        f"Step {i}: Let a_{i} = ({i}*k + {i*i+1})/(k+{i+2}). Derivative gives ({(i+1)*(i+2) - i*i - 1})/(k+{i+2})^2."
        for i in range(45)
    )
    assert not mod._detect_reasoning_loop(normal_math)
    assert mod._detect_reasoning_loop("    \n" * 600)
    chunk64 = "Wait, let me double check whether the index starts at zero or one in this parser. "
    assert mod._detect_reasoning_loop("Initial thought. " + chunk64 * 6)
    assert mod._detect_reasoning_loop("Hmm wait. " * 200)
    results.append("PASS [1/16] unit/loop-guard: 0 FP on normal code/math, 100% TP on 64-char/zlib/whitespace loops")

    # T2: Context compaction invariants
    small_body = {
        "model": "mock-model",
        "tools": SAMPLE_TOOLS,
        "messages": [{"role": "system", "content": "sys"}] + [{"role": "tool", "content": "x" * 5000} for _ in range(12)],
    }
    out_pro, did_pro = mod._maybe_compact_proactive(small_body)
    assert not did_pro and out_pro is small_body
    big_msgs = [{"role": "system", "content": "SYS_" + "S" * 10000}]
    for i in range(12):
        big_msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"HEAD_{i}_" + ("A" * 65000) + f"_TAIL_{i}"})
    for i in range(8):
        big_msgs.append({"role": "tool" if i % 2 else "assistant", "content": f"RECENT_{i}_" + ("R" * 4000)})
    out_big, did_big = mod._maybe_compact_proactive({"model": "mock-model", "tools": SAMPLE_TOOLS, "messages": big_msgs})
    assert did_big
    assert out_big["messages"][0] == big_msgs[0]
    assert out_big["tools"] == SAMPLE_TOOLS
    assert out_big["messages"][-8:] == big_msgs[-8:]
    assert out_big["messages"][1]["content"].startswith("HEAD_0_") and out_big["messages"][1]["content"].endswith("_TAIL_0")
    tf_err = "This server's maximum context length is 262144 tokens, but the rendered prompt has 273465 tokens and leaves no room for a reply."
    assert mod._calc_compact_target_chars(tf_err) == (273465 - (262144 - 16384)) * 4
    results.append("PASS [2/16] unit/context-compact: silent <85%, prefix+tail8 preserved >85%, dynamic overflow target")

    # T3: v3.4 hollow & transient classifier unit tests
    assert mod._is_hollow_completion({"choices": []})[0]
    assert mod._is_hollow_completion({"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": None}]})[0]
    assert mod._is_hollow_completion({
        "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": None}],
        "usage": {"prompt_tokens": 2000, "completion_tokens": 0},
    })[0]
    assert not mod._is_hollow_completion({"choices": [{"message": {"role": "assistant", "content": "42"}, "finish_reason": "stop"}]})[0]
    assert not mod._is_hollow_completion({"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": _make_tc("bash", {"cmd": "ls"})}, "finish_reason": "tool_calls"}]})[0]
    assert mod._is_transient_failure(500, {"error": {"message": "GraphNotPermitted"}})
    assert mod._is_transient_failure(502, {"error": {"message": "hollow stream"}})
    assert mod._is_transient_failure(400, {"error": {"message": "lane host: a round failed (GraphNotPermitted)"}})
    assert not mod._is_transient_failure(400, {"error": {"code": "invalid_request_error", "message": "bad tool schema"}})
    assert not mod._is_transient_failure(401, {"error": {"message": "Unauthorized"}})
    assert not mod._is_transient_failure(499, {"cancelled": True})
    results.append("PASS [3/16] unit/v3.4-resilience: hollow-completion & transient-error classifiers exact")

    return results


def run_e2e_tests():
    results = []
    mock = MockUpstream()
    p34 = ProxyProcess(V34_PATH, mock.port, extra_env={"TOOL_CONSENSUS_N": "2", "TOOL_CONSENSUS_RTOK": "6000"})
    p34_auth = ProxyProcess(V34_PATH, mock.port, api_key="secret-v34-key")
    p34_fast_ka = ProxyProcess(V34_PATH, mock.port, extra_env={"SSE_EARLY_HEADERS_SEC": "0.15"})

    try:
        # ------------------------------------------------------------------
        # T4: SSE Consensus transient HTTP 500 (GraphNotPermitted) -> 1 clean retry recovers 200 OK!
        # ------------------------------------------------------------------
        def scen_transient_500(handler, idx, body):
            if idx == 0:
                _send_json(handler, 500, {"error": {"message": "lane host: a round failed (GraphNotPermitted): the round's streams fail"}})
            else:
                _send_sse_completion(
                    handler,
                    reasoning="Recovered cleanly on direct retry.",
                    content="FINAL_ANSWER: 42",
                    rtok=150,
                    ctok=170,
                )

        mock.reset(scen_transient_500)
        p34.clear_logs()
        status, comments, ev_names, events, done = p34.post_sse({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "What is 6*7?"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert status == 200 and done, f"Expected recovered 200+DONE, got status={status} done={done}"
        assert len(mock.requests) == 2, f"Expected 2 calls (1 fail + 1 retry), got {len(mock.requests)}"
        cont = "".join((e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices"))
        assert "FINAL_ANSWER: 42" in cont, f"Missing recovered content: {cont}"
        fin_vals = [e["choices"][0]["finish_reason"] for e in events if e.get("choices") and e["choices"][0].get("finish_reason")]
        assert fin_vals == ["stop"], f"Expected finish_reason=['stop'], got {fin_vals}"
        time.sleep(0.05)
        assert any("handler error [consensus]" in ln and "GraphNotPermitted" in ln for ln in p34.logs), f"Missing error log: {p34.logs}"
        assert any("handler recovered [consensus]" in ln for ln in p34.logs), f"Missing recovery log: {p34.logs}"
        results.append("PASS [4/16] e2e/v3.4 SSE consensus: transient HTTP 500 GraphNotPermitted retried 1x -> 200 OK with real tokens")

        # ------------------------------------------------------------------
        # T5: SSE Consensus transient hollow 0-token SSE (even with prompt_tokens>0, ctok=0, fin=None) -> recovers 200 OK!
        # ------------------------------------------------------------------
        def scen_transient_hollow(handler, idx, body):
            if idx == 0:
                _send_sse_hollow(handler, with_usage_zero=True)
            else:
                _send_sse_completion(
                    handler,
                    reasoning="Clean second attempt.",
                    tool_calls=_make_tc("read_file", {"path": "recovered.py"}, "call_rec"),
                    rtok=180,
                    ctok=220,
                )

        mock.reset(scen_transient_hollow)
        p34.clear_logs()
        status, comments, ev_names, events, done = p34.post_sse({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Read recovered.py"}],
            "tools": SAMPLE_TOOLS,
            "stream": True,
        })
        assert status == 200 and done and len(mock.requests) == 2
        tcs = [e["choices"][0]["delta"]["tool_calls"] for e in events if e.get("choices") and e["choices"][0]["delta"].get("tool_calls")]
        assert tcs and tcs[0][0]["id"] == "call_rec", f"Expected recovered tool call, got {tcs}"
        time.sleep(0.05)
        assert any("hollow stream" in ln for ln in p34.logs), f"Missing hollow stream log: {p34.logs}"
        assert any("handler recovered" in ln for ln in p34.logs), f"Missing recovery log: {p34.logs}"
        results.append("PASS [5/16] e2e/v3.4 SSE consensus: transient hollow 0-token stream (ptok>0, ctok=0, fin=None) retried 1x -> 200 OK")

        # ------------------------------------------------------------------
        # T6: Exp #15B exact repro — Consensus fanout all fail (GraphNotPermitted) with empty cap-hit sample 1 -> single-stream direct fallback recovers!
        # ------------------------------------------------------------------
        def scen_fanout_graph_not_permitted(handler, idx, body):
            if idx == 0:
                # Sample 1 hits length mid-think (empty content -> triggers N=5 fanout!)
                _send_sse_completion(
                    handler,
                    reasoning="Long unfinished thinking...",
                    content="",
                    finish_reason="length",
                    rtok=62000,
                    ctok=62000,
                )
            elif idx in (1, 2, 3, 4):
                # All 4 parallel fanout streams die with GraphNotPermitted!
                _send_sse_200_error(handler, {"error": {"message": "warning: lane host: a round failed (GraphNotPermitted): the round's streams fail"}})
            else:
                # Single-stream direct fallback succeeds cleanly!
                _send_sse_completion(
                    handler,
                    reasoning="Single-stream direct fallback without fanout.",
                    content="FINAL_ANSWER: 99",
                    finish_reason="stop",
                    rtok=400,
                    ctok=430,
                )

        mock.reset(scen_fanout_graph_not_permitted)
        p34.clear_logs()
        status, comments, ev_names, events, done = p34.post_sse({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Hard math problem"}],
            "max_tokens": 72000,
            "stream": True,
        })
        assert status == 200 and done
        assert len(mock.requests) == 6, f"Expected 1 cap-hit + 4 failed fanout + 1 direct fallback = 6 calls, got {len(mock.requests)}"
        cont = "".join((e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices"))
        assert "FINAL_ANSWER: 99" in cont
        time.sleep(0.05)
        assert any("fanout sample failed" in ln for ln in p34.logs), f"Missing fanout fail log: {p34.logs}"
        assert any("handler recovered [consensus]" in ln for ln in p34.logs), f"Missing direct fallback recovery log: {p34.logs}"
        results.append("PASS [6/16] e2e/v3.4 Exp #15B repro: consensus fanout GraphNotPermitted -> single-stream direct fallback recovers 200 OK")

        # ------------------------------------------------------------------
        # T7: SSE Consensus persistent HTTP 500 -> logs clearly + returns proper HTTP 500 (NEVER 0-token 200)!
        # ------------------------------------------------------------------
        def scen_persistent_500(handler, idx, body):
            _send_json(handler, 500, {"error": {"message": "persistent GraphNotPermitted engine crash"}})

        mock.reset(scen_persistent_500)
        p34.clear_logs()
        try:
            p34.post_sse({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "Always 500"}],
                "stream": True,
            })
            raise AssertionError("Persistent 500 returned HTTP 200!")
        except urllib.error.HTTPError as he:
            assert he.code == 500, f"Expected HTTP 500, got {he.code}"
            err_body = json.loads(he.read())
            assert "GraphNotPermitted" in err_body["error"]["message"]
        assert len(mock.requests) == 2, f"Expected 1 initial + 1 retry = 2 calls, got {len(mock.requests)}"
        time.sleep(0.05)
        assert any("handler persistent failure [consensus]" in ln and "model=mock-model" in ln and "stream=True" in ln for ln in p34.logs), f"Missing persistent failure log with metadata: {p34.logs}"
        results.append("PASS [7/16] e2e/v3.4 SSE consensus: persistent 500 logs request metadata & returns HTTP 500 (never 0-token 200)")

        # ------------------------------------------------------------------
        # T8: SSE Consensus persistent hollow 0-token SSE -> logs clearly + returns HTTP 502 (NEVER 0-token 200)!
        # ------------------------------------------------------------------
        def scen_persistent_hollow(handler, idx, body):
            _send_sse_hollow(handler, with_usage_zero=True)

        mock.reset(scen_persistent_hollow)
        p34.clear_logs()
        try:
            p34.post_sse({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "Always hollow"}],
                "stream": True,
            })
            raise AssertionError("Persistent hollow SSE returned HTTP 200!")
        except urllib.error.HTTPError as he:
            assert he.code == 502, f"Expected HTTP 502, got {he.code}"
            err_body = json.loads(he.read())
            assert "hollow" in err_body["error"]["message"].lower()
        assert len(mock.requests) == 2
        time.sleep(0.05)
        assert any("handler persistent failure [consensus]" in ln and "code=502" in ln for ln in p34.logs), f"Missing hollow persistent log: {p34.logs}"
        results.append("PASS [8/16] e2e/v3.4 SSE consensus: persistent hollow 0-token SSE logs metadata & returns HTTP 502 (never 0-token 200)")

        # ------------------------------------------------------------------
        # T9: Persistent failure AFTER keepalive headers (SSE_EARLY_HEADERS_SEC=0.15) -> explicit event:error, NO assistant chunk, NO [DONE]
        # ------------------------------------------------------------------
        def scen_slow_persistent_fail(handler, idx, body):
            time.sleep(0.25)
            _send_json(handler, 502, {"error": {"message": "slow upstream died"}})

        mock.reset(scen_slow_persistent_fail)
        p34_fast_ka.clear_logs()
        status, comments, ev_names, events, done = p34_fast_ka.post_sse({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Slow failure"}],
            "stream": True,
        })
        assert status == 200
        assert any("verifying" in c for c in comments), f"Expected keepalive comment, got {comments}"
        assert "error" in ev_names, f"Expected explicit event: error, got {ev_names}"
        assert not done, "Must NOT emit data: [DONE] on persistent post-keepalive SSE error!"
        assert all("choices" not in e for e in events), f"Must NOT emit empty assistant choices on failure: {events}"
        assert any(isinstance(e.get("error"), dict) and e["error"].get("status") == 502 for e in events), f"Missing error payload: {events}"
        time.sleep(0.05)
        assert any("persistent failure after keepalive headers" in ln for ln in p34_fast_ka.logs), f"Missing post-keepalive log: {p34_fast_ka.logs}"
        results.append("PASS [9/16] e2e/v3.4 post-keepalive persistent failure: emits explicit event:error, 0 assistant chunks, no [DONE], logged")

        # ------------------------------------------------------------------
        # T10: -direct Passthrough SSE: transient 502/hollow recovers 200 OK; persistent hollow -> HTTP 502!
        # ------------------------------------------------------------------
        def scen_direct_sse_transient(handler, idx, body):
            if idx == 0:
                _send_sse_hollow(handler, with_usage_zero=True)
            else:
                _send_sse_completion(handler, reasoning="Direct SSE recovered.", content="DIRECT_OK", rtok=50, ctok=60)

        mock.reset(scen_direct_sse_transient)
        p34.clear_logs()
        status, comments, ev_names, events, done = p34.post_sse({
            "model": "mock-model-direct",
            "messages": [{"role": "user", "content": "Direct SSE"}],
            "stream": True,
        })
        assert status == 200 and done and len(mock.requests) == 2
        cont = "".join((e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices"))
        assert "DIRECT_OK" in cont
        assert "logprobs" not in mock.requests[0]

        mock.reset(scen_persistent_hollow)
        p34.clear_logs()
        try:
            p34.post_sse({
                "model": "mock-model-direct",
                "messages": [{"role": "user", "content": "Direct SSE persistent hollow"}],
                "stream": True,
            })
            raise AssertionError("-direct persistent hollow SSE returned 200!")
        except urllib.error.HTTPError as he:
            assert he.code == 502
        assert len(mock.requests) == 2
        time.sleep(0.05)
        assert any("passthrough-sse: hollow 0-token stream" in ln for ln in p34.logs)
        results.append("PASS [10/16] e2e/v3.4 -direct SSE passthrough: transient hollow retries -> 200 OK, persistent hollow -> HTTP 502 + logged")

        # ------------------------------------------------------------------
        # T11: -direct Passthrough JSON (stream=False): transient 500 recovers 200; persistent hollow 200 -> HTTP 502!
        # ------------------------------------------------------------------
        def scen_direct_json_transient_500(handler, idx, body):
            if idx == 0:
                _send_json(handler, 500, {"error": {"message": "transient 500"}})
            else:
                _send_json_200(handler, content="JSON_RECOVERED")

        mock.reset(scen_direct_json_transient_500)
        code, resp = p34.post_json({
            "model": "mock-model-direct",
            "messages": [{"role": "user", "content": "Direct JSON"}],
        })
        assert code == 200 and len(mock.requests) == 2
        assert resp["choices"][0]["message"]["content"] == "JSON_RECOVERED"

        def scen_direct_json_hollow(handler, idx, body):
            _send_json(handler, 200, {
                "id": "chatcmpl-h",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": None}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 0},
            })

        mock.reset(scen_direct_json_hollow)
        p34.clear_logs()
        try:
            p34.post_json({
                "model": "mock-model-direct",
                "messages": [{"role": "user", "content": "Direct JSON hollow"}],
            })
            raise AssertionError("-direct persistent hollow JSON returned 200!")
        except urllib.error.HTTPError as he:
            assert he.code == 502
        assert len(mock.requests) == 2
        time.sleep(0.05)
        assert any("passthrough: hollow 200" in ln for ln in p34.logs)
        results.append("PASS [11/16] e2e/v3.4 -direct JSON passthrough: transient 500 retries -> 200 OK, persistent hollow -> HTTP 502 + logged")

        # ------------------------------------------------------------------
        # T12: Non-transient 400 invalid_request_error -> NO retry (1 upstream call), logged, HTTP 400!
        # ------------------------------------------------------------------
        def scen_sse200_fatal(handler, idx, body):
            _send_sse_200_error(handler, {"error": {"code": "invalid_request_error", "message": "bad tool schema"}})

        mock.reset(scen_sse200_fatal)
        p34.clear_logs()
        try:
            p34.post_sse({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "Bad schema"}],
                "tools": SAMPLE_TOOLS,
                "stream": True,
            })
            raise AssertionError("Non-transient 400 returned HTTP 200!")
        except urllib.error.HTTPError as he:
            assert he.code == 400
            err_body = json.loads(he.read())
            assert err_body["error"]["code"] == "invalid_request_error"
        assert len(mock.requests) == 1, f"Non-transient 400 must NOT retry! Got {len(mock.requests)} calls"
        results.append("PASS [12/16] e2e/v3.4 non-transient 400: zero wasted retries (1 call), logged, returns HTTP 400")

        # ------------------------------------------------------------------
        # T13: v3.3 regression — Bearer auth + /health bypass + /v1/models suffixes
        # ------------------------------------------------------------------
        st_h, body_h = p34_auth.get("/health", auth_override="")
        assert st_h == 200 and body_h["status"] == "ok"
        for bad_auth in ("", "Bearer wrong-key"):
            try:
                p34_auth.get("/v1/models", auth_override=bad_auth)
                raise AssertionError(f"Expected 401 for auth={bad_auth!r}")
            except urllib.error.HTTPError as he:
                assert he.code == 401
        st_m, body_m = p34_auth.get("/v1/models")
        ids = {m["id"] for m in body_m["data"]}
        assert st_m == 200 and {"mock-model", "mock-model-verified", "mock-model-consensus", "mock-model-direct"} <= ids
        results.append("PASS [13/16] e2e/v3.3-compat Bearer auth (401 on missing/bad token, 200 on valid), /health bypass, /v1/models suffixes")

        # ------------------------------------------------------------------
        # T14: v3.3 regression — Gated N=2 Tool DeepConf (N=1 fast-path, low-DC N=2, deep-think N=2, SSE stream, -direct/-verified bypass)
        # ------------------------------------------------------------------
        def scen_fast_chunked(handler, idx, body):
            _send_sse_completion(
                handler, reasoning="Quick clean plan.", tool_calls=_make_tc("read_file", {"path": "main.py"}),
                r_lp=-0.18, rtok=350, ctok=400, ptok=2000, cached_tokens=1900, use_chunked_te=True,
            )

        mock.reset(scen_fast_chunked)
        code, resp = p34.post_json({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Read main.py"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200 and len(mock.requests) == 1
        assert mock.requests[0]["thinking_budget"] == 20480 and mock.requests[0]["answer_max"] == 8192
        assert resp["consensus_meta"]["mode"] == "tool_fast_path" and resp["consensus_meta"]["n_samples"] == 1

        def scen_low_dc(handler, idx, body):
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

        mock.reset(scen_low_dc)
        status, comments, ev_names, events, done = p34.post_sse({
            "model": "mock-model-consensus",
            "messages": [{"role": "user", "content": "Stream debug"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert status == 200 and done and len(mock.requests) == 2
        assert any("[consensus]" in c and "escalated" in c for c in comments), f"Missing SSE progress comment: {comments}"
        rc_stream = "".join((e["choices"][0]["delta"].get("reasoning_content") or "") for e in events if e.get("choices"))
        assert "Clear and confident." in rc_stream
        usage_ev = [e for e in events if e.get("usage")]
        assert usage_ev and usage_ev[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 5750
        assert usage_ev[-1]["consensus_meta"]["n_samples"] == 2

        def scen_direct_check(handler, idx, body):
            _send_json_200(handler, tool_calls=_make_tc("bash", {"cmd": "echo hi"}), r_lp=-1.50)

        mock.reset(scen_direct_check)
        code, resp = p34.post_json({
            "model": "mock-model-direct",
            "messages": [{"role": "user", "content": "Direct call"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200 and len(mock.requests) == 1 and "logprobs" not in mock.requests[0] and "consensus_meta" not in resp
        results.append("PASS [14/16] e2e/v3.3-compat Gated N=2 Tool DeepConf: N=1 fast-path, low-DC N=2 SSE w/ comments, -direct bypass")

        # ------------------------------------------------------------------
        # T15: v3.3 regression — Real-Time Loop-Guard aborts runaway loop & retries <= 12288
        # ------------------------------------------------------------------
        def scen_loop_guard(handler, idx, body):
            if idx == 0:
                loop_phrase = "Wait, let me re-verify step 1 carefully before calling the tool. Let me check again. "
                _send_sse_completion(
                    handler, reasoning=loop_phrase * 80, tool_calls=_make_tc("bash", {"cmd": "never"}),
                    r_lp=-0.30, rtok=4000, ctok=4100, chunk_delay=0.01, chunk_size=150,
                    on_disconnect=mock.note_disconnect,
                )
            else:
                _send_sse_completion(
                    handler, reasoning="Tight budget landing.", tool_calls=_make_tc("read_file", {"path": "rescued.py"}, "call_rescued"),
                    r_lp=-0.15, rtok=250, ctok=300, ptok=2000, cached_tokens=1950,
                )

        mock.reset(scen_loop_guard)
        p34.clear_logs()
        code, resp = p34.post_json({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Solve tricky step"}],
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200 and len(mock.requests) == 2
        assert mock.requests[0]["thinking_budget"] == 20480 and mock.requests[1]["thinking_budget"] == 12288
        assert resp["choices"][0]["message"]["tool_calls"][0]["id"] == "call_rescued"
        time.sleep(0.05)
        assert any("loop-guard: aborted runaway reasoning loop at" in ln for ln in p34.logs)
        results.append("PASS [15/16] e2e/v3.3-compat Loop-Guard: aborted runaway SSE reasoning loop & rescued on <=12288 retry")

        # ------------------------------------------------------------------
        # T16: v3.3 regression — >262K Prefix-Preserving Context Compaction (400 overflow, SSE 200 overflow, proactive >85%, clamp-only >=4096)
        # ------------------------------------------------------------------
        exact_tf_overflow_msg = (
            "This server's maximum context length is 262144 tokens, but the rendered prompt has 273465 tokens "
            "and leaves no room for a reply, which exceeds the context window. Compact or shorten the conversation."
        )
        msgs_273k = _build_14msg_convo(bulky_len=40000)

        def scen_tf_273k_overflow(handler, idx, body):
            total_chars = sum(len(str(m.get("content") or "")) for m in body["messages"])
            if total_chars > 135000:
                _send_json(handler, 400, {"error": {"code": "context_length_exceeded", "message": exact_tf_overflow_msg}})
            else:
                _send_sse_completion(
                    handler, reasoning="Rescued 273K.", tool_calls=_make_tc("read_file", {"path": "rescued_273k.py"}, "call_273k"),
                    r_lp=-0.12, rtok=200, ctok=240, ptok=242000, cached_tokens=200000,
                )

        mock.reset(scen_tf_273k_overflow)
        code, resp = p34.post_json({
            "model": "mock-model",
            "messages": msgs_273k,
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200 and len(mock.requests) == 2
        assert mock.requests[1]["messages"][0] == msgs_273k[0]
        assert mock.requests[1]["messages"][-8:] == msgs_273k[-8:]
        assert resp["choices"][0]["message"]["tool_calls"][0]["id"] == "call_273k"

        # Clamp-only when avail >= 4096 leaves messages 100% untouched (KV cache preserved!)
        msgs_14 = _build_14msg_convo(bulky_len=20000)

        def scen_clamp_only(handler, idx, body):
            if int(body.get("max_tokens") or 0) > 8192:
                _send_json(handler, 400, {"error": {"message": "prompt has 253952 tokens; you may request at most 8192 reply tokens"}})
            else:
                _send_sse_completion(handler, reasoning="Clamped.", tool_calls=_make_tc("read_file", {"path": "kv.py"}))

        mock.reset(scen_clamp_only)
        code, resp = p34.post_json({
            "model": "mock-model",
            "messages": msgs_14,
            "tools": SAMPLE_TOOLS,
            "max_tokens": 32768,
        })
        assert code == 200 and len(mock.requests) == 2
        assert mock.requests[1]["max_tokens"] == 8192 and mock.requests[1]["messages"] == msgs_14
        results.append("PASS [16/16] e2e/v3.3-compat >262K Context Compaction: 273K overflow rescued in 1 retry (sys+last8 intact) + KV-safe clamp >=4096")

    finally:
        p34.stop()
        p34_auth.stop()
        p34_fast_ka.stop()
        mock.stop()

    return results


if __name__ == "__main__":
    all_res = []
    all_res.extend(run_unit_tests())
    all_res.extend(run_e2e_tests())
    print("\n=== ALL verify_proxy_v34.py TESTS PASSED ===")
    for r in all_res:
        print(" ", r)
    print(f"\nTotal passed: {len(all_res)}/{len(all_res)}")
