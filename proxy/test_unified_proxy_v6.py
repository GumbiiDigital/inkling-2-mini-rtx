#!/usr/bin/env python3
"""Comprehensive Offline Test Suite for unified_proxy_v6.py (100% Mac-local, stdlib-only).

Spins up isolated ephemeral-port mock HTTP backends (Primary & Secondary) and proxy servers
on 127.0.0.1:0 — zero contact with live GPU endpoints or Docker/Harbor jobs.
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

# Ensure local module import works under `python3 -I -m unittest`
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import unified_proxy_v6 as up6


# ---------------------------------------------------------------------------
# Mock Upstream Helpers (SSE & JSON, Ephemeral Local Ports)
# ---------------------------------------------------------------------------

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}


def make_completion(
    *,
    content: str = "",
    reasoning: str = "thinking briefly",
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    finish_reason: Optional[str] = None,
    r_lp: float = -0.20,
    c_lp: float = -0.10,
    ptok: int = 1000,
    cached_tokens: int = 960,
    rtok: int = 120,
    ctok: int = 160,
    model: str = "Inkling-2-Mini",
) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    fin = finish_reason if finish_reason is not None else ("tool_calls" if tool_calls else "stop")
    r_lps = [{"token": "t", "logprob": r_lp} for _ in range(max(1, min(20, rtok)))] if reasoning else []
    c_lps = [{"token": "a", "logprob": c_lp} for _ in range(6)] if content else []
    lp_obj: Dict[str, Any] = {}
    if r_lps:
        lp_obj["reasoning_content"] = r_lps
    if c_lps:
        lp_obj["content"] = c_lps
    ch: Dict[str, Any] = {"index": 0, "message": msg, "finish_reason": fin}
    if lp_obj:
        ch["logprobs"] = lp_obj
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [ch],
        "usage": {
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "total_tokens": ptok + ctok,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": rtok},
        },
    }


def bash_tc(cmd: str, call_id: str = "call_1", tool_name: str = "bash") -> List[Dict[str, Any]]:
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": tool_name, "arguments": json.dumps({"command": cmd})},
        }
    ]


class MockBackend:
    """Thread-safe ephemeral mock OpenAI backend supporting JSON, SSE, delays, and scripted handlers."""

    def __init__(
        self,
        *,
        models: Optional[List[str]] = None,
        health_payload: Optional[Dict[str, Any]] = None,
        handler: Optional[Callable[[Dict[str, Any], int], Any]] = None,
    ) -> None:
        self.models = models or ["Inkling-2-Mini-Derisked"]
        self.health_payload = health_payload if health_payload is not None else {"status": "ok", "has_0079": True}
        self.handler = handler
        self._lock = threading.Lock()
        self.requests: List[Dict[str, Any]] = []
        self.cancelled_count = 0
        self._server = self._start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def _start(self) -> http.server.ThreadingHTTPServer:
        parent = self

        class _H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *a: Any) -> None:
                pass

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
                self.close_connection = True

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/health":
                    return self._send_json(200, parent.health_payload)
                if self.path.rstrip("/") == "/v1/models":
                    return self._send_json(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in parent.models]})
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(clen)) if clen > 0 else {}
                with parent._lock:
                    idx = len(parent.requests)
                    parent.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})

                spec = parent.handler(body, idx) if parent.handler else make_completion(content="FINAL_ANSWER: 42")

                # Special SSE raw streaming spec: ("sse", [chunk_dicts_or_delays...])
                if isinstance(spec, tuple) and spec[0] == "sse":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        for item in spec[1]:
                            if isinstance(item, (int, float)):
                                time.sleep(float(item))
                                continue
                            if item == "[DONE]":
                                self.wfile.write(b"data: [DONE]\n\n")
                            else:
                                self.wfile.write(b"data: " + json.dumps(item).encode("utf-8") + b"\n\n")
                            self.wfile.flush()
                    except Exception:
                        with parent._lock:
                            parent.cancelled_count += 1
                    self.close_connection = True
                    return

                if isinstance(spec, tuple) and isinstance(spec[0], int):
                    code, payload = spec[0], spec[1]
                    return self._send_json(code, payload)

                return self._send_json(200, spec)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return srv

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class RunningProxy:
    """Context manager spinning up unified_proxy_v6 on an ephemeral local port."""

    def __init__(self, cfg: up6.UnifiedProxyConfig) -> None:
        cfg.port = 0
        cfg.verbose = False
        self.cfg = cfg
        self.server, self.state = up6.create_server(cfg)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def get_json(self, path: str, headers: Optional[Dict[str, str]] = None) -> Tuple[int, Any]:
        req = urllib.request.Request(self.url + path, headers=headers or {}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            finally:
                e.close()

    def post_json(self, path: str, body: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> Tuple[int, Any]:
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            finally:
                e.close()

    def post_sse(self, path: str, body: Dict[str, Any]) -> Tuple[int, List[str]]:
        host, port = self.server.server_address
        conn = http.client.HTTPConnection(host, port, timeout=15)
        conn.request(
            "POST",
            path,
            body=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        lines = [ln.decode("utf-8", "replace").strip() for ln in resp.readlines() if ln.strip()]
        status = resp.status
        conn.close()
        return status, lines

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _agent_msgs(turns: List[Tuple[str, str]], system: str = "You are a coding agent.", task: str = "Fix the bug in app.") -> List[Dict[str, Any]]:
    """Build a tool-calling agent conversation from [(bash_cmd, tool_obs_str), ...]."""
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": task},
    ]
    for idx, (cmd, obs) in enumerate(turns, 1):
        cid = f"call_{idx}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": bash_tc(cmd, call_id=cid)})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": obs})
    return msgs


# ---------------------------------------------------------------------------
# 1. CLI, Config, Endpoints & Auth Tests
# ---------------------------------------------------------------------------

class TestEndpointsAndAuth(unittest.TestCase):
    def test_01_health_endpoint_5090_and_6000(self):
        b1 = MockBackend(health_payload={"status": "ok", "has_0079": True})
        b2 = MockBackend(health_payload={"status": "ok", "has_0079": True})
        p5090 = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        p6000 = RunningProxy(up6.UnifiedProxyConfig(profile="6000", backend=b1.url, secondary_backend=b2.url, engine_has_0079="0"))
        try:
            st1, h1 = p5090.get_json("/health")
            self.assertEqual(st1, 200)
            self.assertEqual(h1["version"], "unified_proxy_v6.2")
            self.assertEqual(h1["profile"], "5090")
            self.assertTrue(h1["engine_has_0079"])
            self.assertFalse(h1["dual_checkpoint_enabled"])
            self.assertFalse(h1["allow_arbiter"])

            st2, h2 = p6000.get_json("/health")
            self.assertEqual(st2, 200)
            self.assertEqual(h2["version"], "unified_proxy_v6.2")
            self.assertEqual(h2["profile"], "6000")
            self.assertFalse(h2["engine_has_0079"])
            self.assertTrue(h2["dual_checkpoint_enabled"])
            self.assertEqual(h2["secondary_backend"], b2.url)
        finally:
            p5090.close()
            p6000.close()
            b1.close()
            b2.close()

    def test_02_models_endpoint_proxies_and_adds_aliases(self):
        b1 = MockBackend(models=["Inkling-2-Mini-Derisked"])
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, data = proxy.get_json("/v1/models")
            self.assertEqual(st, 200)
            ids = {m["id"] for m in data["data"]}
            self.assertIn("Inkling-2-Mini-Derisked", ids)
            self.assertIn("Inkling-2-Mini-Derisked-auto", ids)
            self.assertIn("Inkling-2-Mini-Derisked-consensus", ids)
            self.assertIn("Inkling-2-Mini-Derisked-direct", ids)
        finally:
            proxy.close()
            b1.close()

    def test_03_metrics_endpoint_tracks_counters(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("ls -la")))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("cat README.md", '{"returncode": 0, "output": "ok"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            mst, metrics = proxy.get_json("/metrics")
            self.assertEqual(mst, 200)
            self.assertEqual(metrics["total_requests"], 1)
            self.assertEqual(metrics["agent_requests"], 1)
            self.assertEqual(metrics["tier_counts"]["tier0"], 1)
            self.assertEqual(metrics["upstream_calls_primary"], 1)
            self.assertGreater(metrics["cache_hit_ratio"], 0.9)
        finally:
            proxy.close()
            b1.close()

    def test_04_bearer_auth_enforcement_and_health_bypass(self):
        b1 = MockBackend()
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, api_key="secret-xyz", engine_has_0079="1"))
        try:
            st_h, _ = proxy.get_json("/health")
            self.assertEqual(st_h, 200)
            st_no, _ = proxy.get_json("/metrics")
            self.assertEqual(st_no, 401)
            st_bad, _ = proxy.get_json("/metrics", headers={"Authorization": "Bearer wrong"})
            self.assertEqual(st_bad, 401)
            st_ok, _ = proxy.get_json("/metrics", headers={"Authorization": "Bearer secret-xyz"})
            self.assertEqual(st_ok, 200)
        finally:
            proxy.close()
            b1.close()

    def test_05_cli_parser_and_env_overrides(self):
        parser = up6.build_arg_parser()
        args = parser.parse_args([
            "--profile", "6000",
            "--port", "9999",
            "--backend", "http://127.0.0.1:8889",
            "--secondary-backend", "http://127.0.0.1:8890",
            "--engine-has-0079", "1",
        ])
        with mock.patch.dict(os.environ, {"TIER0_BUDGET": "1536", "LATE_TURN_THRESHOLD": "88", "PRESUBMIT_MAX_INTERCEPTS": "2"}):
            cfg = up6.UnifiedProxyConfig.from_env({
                "profile": args.profile,
                "port": args.port,
                "backend": args.backend,
                "secondary_backend": args.secondary_backend,
                "engine_has_0079": args.engine_has_0079,
            })
        self.assertEqual(cfg.profile, "6000")
        self.assertEqual(cfg.port, 9999)
        self.assertTrue(cfg.has_dual_checkpoint)
        self.assertEqual(cfg.tier0_budget, 1536)
        self.assertEqual(cfg.late_turn_threshold, 88)


# ---------------------------------------------------------------------------
# 2. 4-Tier Turn Classifier Accuracy Tests
# ---------------------------------------------------------------------------

class TestTurnClassifier(unittest.TestCase):
    def setUp(self):
        self.cfg = up6.UnifiedProxyConfig(profile="5090")

    def test_06_initial_turn_is_tier1_never_starved(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Fix bug"}]
        sig = up6.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 1)
        self.assertEqual(sig.reason, "initial_turn")

    def test_07_clean_inspection_turn_is_tier0(self):
        msgs = _agent_msgs([
            ("ls -la src/", '{"returncode": 0, "output": "main.py"}'),
            ("grep -n foo src/main.py", '{"returncode": 0, "output": "12: def foo():"}'),
        ])
        sig = up6.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 0)
        self.assertEqual(sig.last_cmd_kind, "read")
        self.assertTrue(sig.has_clean_exit)

    def test_08_clean_edit_turn_is_tier1_and_marks_unverified(self):
        msgs = _agent_msgs([
            ("cat src/app.py", '{"returncode": 0, "output": "x=1"}'),
            ("sed -i 's/x=1/x=2/' src/app.py", '{"returncode": 0, "output": ""}'),
        ])
        sig = up6.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 1)
        self.assertTrue(sig.has_edit_in_history)
        self.assertFalse(sig.verified_since_last_edit)

    def test_09_nonzero_exit_after_edit_triggers_tier2(self):
        msgs = _agent_msgs([
            ("sed -i 's/a/b/' src/app.py", '{"returncode": 0, "output": ""}'),
            ("pytest tests/test_app.py", '{"returncode": 1, "output": "FAILED tests/test_app.py::test_x - AssertionError"}'),
        ])
        sig = up6.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "post_edit_failure")
        self.assertIn("pytest tests/test_app.py", sig.last_failed_cmds)

    def test_10_stuck_repeated_command_triggers_tier2(self):
        msgs = _agent_msgs([
            ("grep -rn missing_symbol src/", '{"returncode": 0, "output": ""}'),
            ("grep -rn missing_symbol src/", '{"returncode": 0, "output": ""}'),
        ])
        sig = up6.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "stuck_repeated_cmd_or_error")
        self.assertTrue(sig.repeated_cmd_or_error)

    def test_11_consecutive_poll_sleep_turns_trigger_tier2(self):
        msgs = _agent_msgs([
            ("sleep 55 && tail -n 20 /tmp/build.log", '{"returncode": 0, "output": "building..."}'),
            ("sleep 55 && tail -n 20 /tmp/build.log", '{"returncode": 0, "output": "still building..."}'),
        ])
        sig = up6.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "consecutive_poll_loop")
        self.assertEqual(sig.consecutive_poll_turns, 2)

    def test_12_late_trajectory_wrapup_triggers_tier2(self):
        turns = [("sed -i 's/a/b/' f.txt", '{"returncode": 0, "output": ""}')]
        turns += [(f"cat file_{i}.txt", '{"returncode": 0, "output": "ok"}') for i in range(91)]
        msgs = _agent_msgs(turns)
        sig = up6.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.assistant_turns, 92)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "late_trajectory_wrapup")

    def test_13_text_bash_vs_normal_chat_detection(self):
        text_bash_body = {
            "model": "Inkling",
            "messages": [
                {"role": "system", "content": "Emit COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT when finished."},
                {"role": "user", "content": "Solve task"},
            ],
        }
        is_ag, fmt = up6.is_agent_mode(text_bash_body)
        self.assertTrue(is_ag)
        self.assertEqual(fmt, "text_bash")

        normal_chat_body = {
            "model": "Inkling",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
        }
        is_ag2, fmt2 = up6.is_agent_mode(normal_chat_body)
        self.assertFalse(is_ag2)
        self.assertEqual(fmt2, "chat")


# ---------------------------------------------------------------------------
# 3. KV-Prefix Invariance Tests
# ---------------------------------------------------------------------------

class TestKVPrefixInvariance(unittest.TestCase):
    def test_14_kv_invariant_constant_auto_effort_with_0079(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("ls -la")))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            # Turn 0 (Tier 1)
            m0 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Fix"}]
            # Turn 1 (Tier 0 clean read)
            m1 = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            # Turn 2 (Tier 2 post-edit failure)
            m2 = _agent_msgs([
                ("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            for m in (m0, m1, m2):
                st, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m, "tools": [BASH_TOOL], "max_tokens": 32768})
                self.assertEqual(st, 200)

            efforts = [r["body"].get("reasoning_effort") for r in b1.requests]
            self.assertTrue(all(e == "auto" for e in efforts), f"reasoning_effort flipped: {efforts}")
            budgets = [r["body"].get("adaptive_min_budget") for r in b1.requests]
            self.assertEqual(budgets[0], 4096)  # Tier 1
            self.assertEqual(budgets[1], 1024)  # Tier 0
            self.assertEqual(budgets[2], 8192)  # Tier 2
        finally:
            proxy.close()
            b1.close()

    def test_15_kv_invariant_constant_max_effort_v6o_fallback(self):
        b1 = MockBackend(
            health_payload={"status": "ok", "has_0079": False},
            handler=lambda body, i: make_completion(tool_calls=bash_tc("ls -la")),
        )
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="0"))
        try:
            m0 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Fix"}]
            m1 = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            m2 = _agent_msgs([
                ("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            for m in (m0, m1, m2):
                st, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m, "tools": [BASH_TOOL], "max_tokens": 32768})
                self.assertEqual(st, 200)

            efforts = [r["body"].get("reasoning_effort") for r in b1.requests]
            self.assertTrue(all(e == "max" for e in efforts), f"v6o fallback reasoning_effort flipped: {efforts}")
            tbs = [r["body"].get("thinking_budget") for r in b1.requests]
            self.assertEqual(tbs[0], 4096)   # Tier 1
            self.assertEqual(tbs[1], 1024)   # Tier 0
            self.assertEqual(tbs[2], 20480)  # Tier 2
            self.assertTrue(all("adaptive_min_budget" not in r["body"] for r in b1.requests))
        finally:
            proxy.close()
            b1.close()

    def test_16_auto_detect_0079_runtime_400_fallback(self):
        def _handler(body, i):
            if body.get("reasoning_effort") == "auto":
                return (400, {"error": {"message": "invalid reasoning_effort: 'auto' unsupported"}})
            return make_completion(tool_calls=bash_tc("pwd"))

        b1 = MockBackend(health_payload={"status": "ok"}, handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="auto"))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertFalse(proxy.state.engine_has_0079())
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "auto")
            self.assertEqual(b1.requests[1]["body"]["reasoning_effort"], "max")
            self.assertEqual(b1.requests[1]["body"]["thinking_budget"], 1024)
        finally:
            proxy.close()
            b1.close()

    def test_17_canonicalize_tools_and_historical_tool_args_and_json_repair(self):
        raw_body = {
            "model": "Inkling",
            "tools": [
                {"type": "function", "function": {"name": "z_tool", "parameters": {"b": 1, "a": 2}}},
                {"type": "function", "function": {"name": "a_tool", "parameters": {"y": 1, "x": 2}}},
            ],
            "messages": [
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{ "b": 2, "a": 1, }'}}
                ]}
            ],
        }
        canon, changed = up6.canonicalize_request(raw_body)
        self.assertTrue(changed)
        self.assertEqual([t["function"]["name"] for t in canon["tools"]], ["a_tool", "z_tool"])
        self.assertEqual(canon["messages"][0]["tool_calls"][0]["function"]["arguments"], '{"a":1,"b":2}')


# ---------------------------------------------------------------------------
# 4. Tier-0 Suppression & Tier-1 Escalation Tests
# ---------------------------------------------------------------------------

class TestTier0AndTier1(unittest.TestCase):
    def test_18_tier0_suppresses_deepconf_fanout(self):
        # Even with very low logprob (-1.5) and high rtok (8000), Tier 0 must stay N=1!
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("cat b.py"), r_lp=-1.50, rtok=8000))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            self.assertEqual(resp["unified_meta"]["route"], "tier0_deepconf_suppressed")
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["tier0_deepconf_suppressed"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_19_tier0_invalid_tool_call_triggers_single_clean_retry(self):
        def _handler(body, i):
            if i == 0:
                bad_tc = [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{broken json"}}]
                return make_completion(tool_calls=bad_tc)
            return make_completion(tool_calls=bash_tc("cat fixed.py"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)  # Only 1x retry, NOT N=3 fanout
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "cat fixed.py")
            self.assertEqual(b1.requests[1]["body"]["adaptive_min_budget"], 4096)
        finally:
            proxy.close()
            b1.close()

    def test_20_tier0_submit_still_triggers_tier3_presubmit_gate(self):
        def _handler(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))
            # Audit call
            return make_completion(content="APPROVE")

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("git status", '{"returncode": 0, "output": "clean"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)
            self.assertTrue(resp["unified_meta"]["audit"].startswith("approved"))
        finally:
            proxy.close()
            b1.close()

    def test_21_tier1_confident_fast_path_n1(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest"), r_lp=-0.15, rtok=300))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            self.assertEqual(resp["unified_meta"]["route"], "tier1_fast_path")
        finally:
            proxy.close()
            b1.close()

    def test_22_tier1_severe_low_confidence_escalates_posthoc(self):
        def _handler(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("pytest -q"), r_lp=-1.50, rtok=400)
            return make_completion(tool_calls=bash_tc("pytest -v tests/"), r_lp=-0.15, rtok=200)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(b1.requests), 3)
            self.assertIn("tier1_escalated:tier1_low_confidence", resp["unified_meta"]["route"])
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "pytest -v tests/")
        finally:
            proxy.close()
            b1.close()


# ---------------------------------------------------------------------------
# 5. 5090 Tier-2 Consensus, Quorum-2 Early Cancel & Action Arbiter Tests
# ---------------------------------------------------------------------------

class TestProfile5090Consensus(unittest.TestCase):
    def test_23_5090_n3_quorum2_early_cancel_kills_straggler(self):
        lock = threading.Lock()
        counter = [0]

        def _handler(body, _idx):
            with lock:
                n = counter[0]
                counter[0] += 1
            if n < 2:
                return make_completion(tool_calls=bash_tc("pytest tests/test_core.py"), r_lp=-0.18)
            # Slow straggler streaming slowly for 4 seconds — must be cancelled immediately!
            chunk1 = {"id": "slow", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "slow..."}}]}
            return ("sse", [chunk1, 1.5, chunk1, 1.5, chunk1, "[DONE]"])

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/a/b/' core.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED test_core"}'),
            ])
            t0 = time.time()
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            elapsed = time.time() - t0
            self.assertEqual(st, 200)
            self.assertLess(elapsed, 1.2, f"Quorum-2 early cancel did not abort slow lane! elapsed={elapsed:.2f}s")
            self.assertIn(":q2", resp["unified_meta"]["route"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["quorum2_early_cancels"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_24_5090_3way_split_invokes_action_arbiter(self):
        cmds = ["pytest tests/test_a.py", "pytest tests/test_b.py", "git diff core.py"]

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "action arbiter" in sys_txt.lower():
                return make_completion(content="Candidate 2 targets the failing module.\nCHOICE: 2")
            return make_completion(tool_calls=bash_tc(cmds[i % 3]), r_lp=-0.20)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", allow_arbiter=True))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/a/b/' core.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 4)  # 3 candidates + 1 arbiter
            self.assertTrue(resp["unified_meta"]["vote"].startswith("arbiter:"))
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn(args["command"], cmds)
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["arbiter_calls"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_25_bash_action_canonicalization_merges_comments_keeps_edits_distinct(self):
        k1 = up6.normalize_bash_command("# check tests\npytest   -q   tests/a.py\n")
        k2 = up6.normalize_bash_command("pytest -q tests/a.py")
        self.assertEqual(k1, k2)

        e1 = up6.normalize_bash_command("cat <<'EOF' > app.py\nprint(1)\nEOF")
        e2 = up6.normalize_bash_command("cat <<'EOF' > app.py\nprint(2)\nEOF")
        self.assertNotEqual(e1, e2)


# ---------------------------------------------------------------------------
# 6. 6000 Dual-Checkpoint Heterogeneous Consensus Tests
# ---------------------------------------------------------------------------

class TestProfile6000DualCheckpoint(unittest.TestCase):
    def _tier2_msgs(self):
        return _agent_msgs([
            ("sed -i 's/1/2/' mod.py", '{"returncode": 0, "output": ""}'),
            ("pytest", '{"returncode": 1, "output": "FAILED test_mod"}'),
        ])

    def test_26_6000_dual_ab_fast_agreement_commits_at_n2(self):
        b_a = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest -k test_mod")))
        b_b = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("# run failing test\npytest  -k  test_mod")))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Zero-Cool", "messages": self._tier2_msgs(), "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b_a.requests), 1)
            self.assertEqual(len(b_b.requests), 1)
            self.assertIn("dual_fast_agree_n2", resp["unified_meta"]["route"])
            self.assertEqual(resp["unified_meta"]["n_samples"], 2)
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["dual_fast_agreements"], 1)
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_27_6000_dual_disagree_spawns_a2_quorum2_skips_b2(self):
        def _ha(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("cat mod.py"))
            return make_completion(tool_calls=bash_tc("pytest -vv tests/test_mod.py"))

        b_a = MockBackend(handler=_ha)
        b_b = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest -vv tests/test_mod.py")))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Zero-Cool", "messages": self._tier2_msgs(), "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b_a.requests), 2)  # A + A2
            self.assertEqual(len(b_b.requests), 1)  # B only (B2 skipped by Quorum-2!)
            self.assertIn("dual_quorum2_n3", resp["unified_meta"]["route"])
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "pytest -vv tests/test_mod.py")
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_28_6000_dual_full_4way_split_runs_b2_and_arbiter(self):
        def _ha(body, i):
            return make_completion(tool_calls=bash_tc(f"cat file_a_{i}.py"))

        def _hb(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "action arbiter" in sys_txt.lower():
                return make_completion(content="CHOICE: 2")
            return make_completion(tool_calls=bash_tc(f"cat file_b_{i}.py"))

        b_a = MockBackend(handler=_ha)
        b_b = MockBackend(handler=_hb)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1", allow_arbiter=True))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Zero-Cool", "messages": self._tier2_msgs(), "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b_a.requests), 2)  # A + A2
            self.assertEqual(len(b_b.requests), 3)  # B + B2 + Arbiter (prefers secondary)
            self.assertIn("dual_wave2_n4", resp["unified_meta"]["route"])
            self.assertTrue(resp["unified_meta"]["vote"].startswith("arbiter:"))
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_29_6000_without_secondary_degrades_gracefully_to_5090_n3(self):
        b_a = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest -x")))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="6000", backend=b_a.url, secondary_backend="", engine_has_0079="1"))
        try:
            self.assertFalse(proxy.cfg.has_dual_checkpoint)
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Zero-Cool", "messages": self._tier2_msgs(), "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(b_a.requests), 2)
            self.assertNotIn("dual_", resp["unified_meta"]["route"])
        finally:
            proxy.close()
            b_a.close()


# ---------------------------------------------------------------------------
# 7. Anti-Repeat & Anti-Poll Candidate Scoring Tests
# ---------------------------------------------------------------------------

class TestAntiRepeatAndAntiPoll(unittest.TestCase):
    def test_30_anti_repeat_penalizes_already_failed_command(self):
        # 2 candidates repeat the exact failed command, 1 proposes a new diagnostic command!
        def _handler(body, i):
            if i < 2:
                return make_completion(tool_calls=bash_tc("pytest tests/test_bad.py"), r_lp=-0.10)
            return make_completion(tool_calls=bash_tc("python3 -c 'import app; print(app)'"), r_lp=-0.35)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}'),
                ("pytest tests/test_bad.py", '{"returncode": 1, "output": "FAILED tests/test_bad.py"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            # The 2 penalized repeats must NOT early-commit or outvote the non-repeating candidate!
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "python3 -c 'import app; print(app)'")
            _, metrics = proxy.get_json("/metrics")
            self.assertGreaterEqual(metrics["anti_repeat_penalties"], 2)
        finally:
            proxy.close()
            b1.close()

    def test_31_anti_poll_penalizes_sleep_and_blocks_quorum_commit(self):
        def _handler(body, i):
            if i < 2:
                return make_completion(tool_calls=bash_tc("sleep 55 && tail /tmp/build.log"), r_lp=-0.05)
            return make_completion(tool_calls=bash_tc("cat /tmp/build.log | tail -n 100"), r_lp=-0.30)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "running"}'),
                ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "running"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "cat /tmp/build.log | tail -n 100")
            _, metrics = proxy.get_json("/metrics")
            self.assertGreaterEqual(metrics["anti_poll_penalties"], 2)
        finally:
            proxy.close()
            b1.close()

    def test_32_no_false_anti_poll_when_previous_turn_was_not_poll(self):
        cfg = up6.UnifiedProxyConfig(profile="5090")
        state = up6.RuntimeState(cfg)
        msgs = _agent_msgs([("pytest", '{"returncode": 0, "output": "ok"}')])
        sig = up6.classify_agent_turn(msgs, cfg)
        self.assertEqual(sig.consecutive_poll_turns, 0)
        cand = {
            "valid_action": True, "syntax_error": False, "tc_valid": True,
            "natural": True, "panic": False, "r_mean": -0.2, "r_tail512": -0.2,
            "p_ans": 0.9, "norm_cmd": "sleep 5", "action_kind": "poll",
            "weight": 0.0, "penalized": False, "penalty_reason": "",
        }
        up6._apply_agent_penalties_and_weights([cand], sig, state, "tool_calls")
        self.assertFalse(cand["penalized"])
        self.assertGreater(cand["weight"], 0.8)


# ---------------------------------------------------------------------------
# 8. Tier-3 Pre-Submit Adversarial Audit Gate Tests
# ---------------------------------------------------------------------------

class TestTier3PreSubmitAudit(unittest.TestCase):
    def test_33_presubmit_approve_passes_submit_through(self):
        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="APPROVE")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 0, "output": "10 passed"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", args["command"])
            self.assertTrue(resp["unified_meta"]["audit"].startswith("approved"))
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["presubmit_audits"], 1)
            self.assertEqual(metrics["presubmit_approvals"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_34_presubmit_intercept_tool_calls_format_safe(self):
        custom_tool = {
            "type": "function",
            "function": {
                "name": "shell",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
            },
        }

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="INTERCEPT: Tests were not run after the final edit.\n```bash\npytest -q && git diff --stat\n```")
            return make_completion(tool_calls=[{
                "id": "c1", "type": "function",
                "function": {"name": "shell", "arguments": json.dumps({"cmd": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})},
            }])

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [custom_tool]})
            self.assertEqual(st, 200)
            ch0 = resp["choices"][0]
            self.assertEqual(ch0["finish_reason"], "tool_calls")
            tcs = ch0["message"]["tool_calls"]
            self.assertEqual(tcs[0]["function"]["name"], "shell")
            parsed = json.loads(tcs[0]["function"]["arguments"])
            self.assertEqual(parsed, {"cmd": "pytest -q && git diff --stat"})
            ok_tc, _, _ = up6.canonicalize_tool_calls(tcs)
            self.assertTrue(ok_tc)
            self.assertTrue(resp["unified_meta"]["audit"].startswith("intercepted#1"))
        finally:
            proxy.close()
            b1.close()

    def test_35_presubmit_intercept_text_bash_format_safe(self):
        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="INTERCEPT: Verify edge case.\n```bash\npython3 -m unittest\n```")
            return make_completion(content="Done!\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```")

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = [
                {"role": "system", "content": "Emit COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT when done."},
                {"role": "user", "content": "Fix parser bug"},
                {"role": "assistant", "content": "```bash\nsed -i 's/a/b/' p.py\n```"},
                {"role": "user", "content": "returncode: 0"},
            ]
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs})
            self.assertEqual(st, 200)
            ch0 = resp["choices"][0]
            self.assertEqual(ch0["finish_reason"], "stop")
            self.assertNotIn("tool_calls", ch0["message"])
            self.assertIn("```bash\npython3 -m unittest\n```", ch0["message"]["content"])
        finally:
            proxy.close()
            b1.close()

    def test_36_presubmit_hard_max2_intercept_cap_never_traps(self):
        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="INTERCEPT: Check once more.\n```bash\ngit status\n```")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_max_intercepts=2))
        try:
            msgs = _agent_msgs(
                [("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')],
                task="Unique task fingerprint for cap test",
            )
            # 1st submit -> intercepted
            _, r1 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertTrue(r1["unified_meta"]["audit"].startswith("intercepted#1"))
            # 2nd submit -> intercepted
            _, r2 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertTrue(r2["unified_meta"]["audit"].startswith("intercepted#2"))
            # 3rd submit -> MUST bypass cap and emit original submit!
            _, r3 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(r3["unified_meta"]["audit"], "cap_bypass:2")
            args3 = json.loads(r3["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", args3["command"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["presubmit_intercepts"], 2)
            self.assertEqual(metrics["presubmit_cap_bypasses"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_37_6000_dual_routes_presubmit_audit_to_secondary_and_surfaces_red_flags(self):
        captured_audit_prompts: List[str] = []

        def _ha(body, i):
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        def _hb(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                captured_audit_prompts.append(body["messages"][1]["content"])
                return make_completion(content="INTERCEPT: Remove /tmp/shim replace hack.\n```bash\ngit diff go.mod\n```")
            return make_completion(tool_calls=bash_tc("git status"))

        b_a = MockBackend(handler=_ha)
        b_b = MockBackend(handler=_hb)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("go mod edit -replace example.com/pkg=/tmp/shim/", '{"returncode": 0, "output": ""}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Zero-Cool", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(captured_audit_prompts), 1)
            self.assertIn("unverified_edit=True", captured_audit_prompts[0])
            self.assertIn("dirty_shim_red_flag=True", captured_audit_prompts[0])
            self.assertTrue(resp["unified_meta"]["audit"].startswith("intercepted#1"))
        finally:
            proxy.close()
            b_a.close()
            b_b.close()


# ---------------------------------------------------------------------------
# 9. Non-Tool / General Chat & Reasoning Mode Tests
# ---------------------------------------------------------------------------

class TestNonToolMode(unittest.TestCase):
    def test_38_5090_nontool_auto_fast_path_n1(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(content="FINAL_ANSWER: 42", r_lp=-0.10, rtok=150))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            body = {"model": "Inkling", "reasoning_effort": "auto", "messages": [{"role": "user", "content": "6 * 7?"}]}
            st, resp = proxy.post_json("/v1/chat/completions", body)
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "auto")
            self.assertEqual(resp["unified_meta"]["mode"], "nontool_fast_path")
        finally:
            proxy.close()
            b1.close()

    def test_39_5090_nontool_v6o_low_to_max_escalation_on_syntax_error(self):
        def _handler(body, i):
            if body.get("reasoning_effort") == "low":
                return make_completion(content="```python\ndef f(:\n    return 1\n```", r_lp=-0.10, rtok=100)
            return make_completion(content="```python\ndef f():\n    return 1\n```", r_lp=-0.12, rtok=300)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="0"))
        try:
            body = {"model": "Inkling", "reasoning_effort": "auto", "messages": [{"role": "user", "content": "Write f()"}]}
            st, resp = proxy.post_json("/v1/chat/completions", body)
            self.assertEqual(st, 200)
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "low")
            self.assertEqual(b1.requests[1]["body"]["reasoning_effort"], "max")
            self.assertIn("def f():", resp["choices"][0]["message"]["content"])
            self.assertIn("python_syntax_error", resp["unified_meta"]["escalation_reasons"])
        finally:
            proxy.close()
            b1.close()

    def test_40_6000_nontool_dual_gated_v2_fast_vs_escalate(self):
        def _ha(body, i):
            if i == 0:
                return make_completion(content="FINAL_ANSWER: 10", r_lp=-0.10, rtok=100)
            if i == 1:
                # Uncertain on 2nd request -> triggers dual escalation
                return make_completion(content="FINAL_ANSWER: 99", r_lp=-1.40, rtok=200)
            return make_completion(content="FINAL_ANSWER: 100", r_lp=-0.15, rtok=200)

        b_a = MockBackend(handler=_ha)
        b_b = MockBackend(handler=lambda body, i: make_completion(content="FINAL_ANSWER: 100", r_lp=-0.12, rtok=200))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1"))
        try:
            # Request 1: fast-path N=1 on Primary (Secondary untouched!)
            st1, r1 = proxy.post_json("/v1/chat/completions", {"model": "Zero-Cool", "messages": [{"role": "user", "content": "5+5?"}]})
            self.assertEqual(st1, 200)
            self.assertEqual(len(b_b.requests), 0)
            self.assertEqual(r1["unified_meta"]["mode"], "nontool_fast_path")

            # Request 2: uncertain Primary -> escalates to Secondary + A2 -> Quorum-2 picks 100!
            st2, r2 = proxy.post_json("/v1/chat/completions", {"model": "Zero-Cool", "messages": [{"role": "user", "content": "Hard math"}]})
            self.assertEqual(st2, 200)
            self.assertEqual(len(b_b.requests), 1)
            self.assertIn("100", r2["choices"][0]["message"]["content"])
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_41_nontool_run_python_and_v57_empty_answer_escape_hatch(self):
        def _handler(body, i):
            has_py_tool = bool(body.get("tools"))
            if has_py_tool:
                # Simulate all run_python candidates truncating empty!
                return make_completion(content="", reasoning="running out of budget...", finish_reason="length", rtok=4096)
            # Closed-book escape hatch (use_py=False -> no tools!) succeeds cleanly!
            return make_completion(content="FINAL_ANSWER: 777", reasoning="direct solve", finish_reason="stop", rtok=200)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", nontool_py_tool=True))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "Compute X"}]})
            self.assertEqual(st, 200)
            self.assertEqual(resp["unified_meta"]["mode"], "nontool_py_empty_escape_hatch")
            self.assertIn("777", resp["choices"][0]["message"]["content"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["py_escape_hatches"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_42_nontool_run_python_executes_tool_and_returns_verified_answer(self):
        def _handler(body, i):
            msgs = body.get("messages") or []
            if any(m.get("role") == "tool" for m in msgs):
                tool_out = [m["content"] for m in msgs if m.get("role") == "tool"][-1].strip()
                return make_completion(content=f"FINAL_ANSWER: {tool_out}", r_lp=-0.10, rtok=80)
            return make_completion(
                content="",
                tool_calls=[{"id": "py1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "6 * 7"})}}],
                finish_reason="tool_calls",
            )

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", nontool_py_tool=True))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "Compute 6*7"}]})
            self.assertEqual(st, 200)
            self.assertIn("42", resp["choices"][0]["message"]["content"])
        finally:
            proxy.close()
            b1.close()

    def test_43_direct_suffix_passthrough(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(content="raw direct answer"))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling-direct", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st, 200)
            self.assertEqual(b1.requests[0]["body"]["model"], "Inkling")
            self.assertEqual(resp["choices"][0]["message"]["content"], "raw direct answer")
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["passthrough_requests"], 1)
        finally:
            proxy.close()
            b1.close()


# ---------------------------------------------------------------------------
# 10. Battle-Tested Resilience, LOOP_GUARD, CONTEXT_COMPACT & SSE Tests
# ---------------------------------------------------------------------------

class TestResilienceAndStreaming(unittest.TestCase):
    def test_44_hollow_stream_1x_retry_recovers(self):
        def _handler(body, i):
            if i == 0:
                return ("sse", ["[DONE]"])  # Hollow 0-token SSE!
            return make_completion(content="FINAL_ANSWER: recovered")

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)
            self.assertIn("recovered", resp["choices"][0]["message"]["content"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["hollow_retries"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_45_backend_failover_primary_to_secondary(self):
        b_a = MockBackend(handler=lambda body, i: (502, {"error": {"message": "primary down"}}))
        b_b = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("ls")))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("pwd", '{"returncode": 0, "output": "/repo"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Zero-Cool", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b_a.requests), 1)
            self.assertEqual(len(b_b.requests), 1)
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["backend_failovers"], 1)
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_46_unexpected_proxy_exception_falls_back_cleanly_never_500(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(content="fallback succeeded"))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            with mock.patch.object(up6, "handle_nontool_request", side_effect=RuntimeError("boom")):
                st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st, 200)
            self.assertEqual(resp["choices"][0]["message"]["content"], "fallback succeeded")
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["direct_fallbacks"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_47_loop_guard_aborts_runaway_reasoning_and_retries(self):
        loop_chunk = "Wait let me re-check the exact same invariant over and over again! " * 6

        def _handler(body, i):
            if i == 0:
                chunks = [
                    {"id": "lg", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": loop_chunk}}]}
                    for _ in range(10)
                ]
                chunks.append("[DONE]")
                return ("sse", chunks)
            return make_completion(content="FINAL_ANSWER: clean_after_abort")

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", loop_guard=True))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "solve"}]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)
            self.assertLessEqual(b1.requests[1]["body"]["thinking_budget"], 12288)
            self.assertIn("clean_after_abort", resp["choices"][0]["message"]["content"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["loop_guard_aborts"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_48_context_compact_triggers_only_above_85pct_and_preserves_prefix_and_tail(self):
        cfg = up6.UnifiedProxyConfig(profile="5090", context_window=262144, context_compact=True)
        state = up6.RuntimeState(cfg)

        # Normal prompt (< 85% of 262K) MUST NOT be compacted
        small_msgs = [{"role": "system", "content": "SYS"}] + [
            {"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 5000} for i in range(12)
        ]
        out_small, compacted_small = up6.maybe_compact_proactive({"messages": small_msgs, "tools": [BASH_TOOL]}, state)
        self.assertFalse(compacted_small)
        self.assertEqual(out_small["messages"], small_msgs)

        # Oversized prompt (> 85% of 262K ~ 713K chars) MUST compact old tool msgs while preserving [0], tools, and last 8 verbatim!
        huge_msgs = [{"role": "system", "content": "SYS_EXACT"}]
        for i in range(12):
            huge_msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"HEAD_{i}_" + ("Z" * 80000) + f"_TAIL_{i}"})
        out_big, compacted_big = up6.maybe_compact_proactive({"messages": huge_msgs, "tools": [BASH_TOOL]}, state)
        self.assertTrue(compacted_big)
        self.assertEqual(out_big["messages"][0]["content"], "SYS_EXACT")
        self.assertEqual(out_big["tools"], [BASH_TOOL])
        self.assertEqual(out_big["messages"][-8:], huge_msgs[-8:])
        self.assertIn("compacted", out_big["messages"][1]["content"])

    def test_49_sse_client_streaming_emits_tool_calls_usage_and_done(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(reasoning="checking", tool_calls=bash_tc("git status")))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            st, lines = proxy.post_sse(
                "/v1/chat/completions",
                {
                    "model": "Inkling",
                    "messages": msgs,
                    "tools": [BASH_TOOL],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(lines[-1], "data: [DONE]")
            events = [json.loads(ln[5:].strip()) for ln in lines if ln.startswith("data:") and ln[5:].strip() != "[DONE]"]
            has_tc = any((ev.get("choices") or [{}])[0].get("delta", {}).get("tool_calls") for ev in events if ev.get("choices"))
            has_usage = any(isinstance(ev.get("usage"), dict) for ev in events)
            self.assertTrue(has_tc)
            self.assertTrue(has_usage)
        finally:
            proxy.close()
            b1.close()


# ---------------------------------------------------------------------------
# 11. v6.2 Upgrade Tests (Villains #1-#4: Arbiter Off, Semantic Bash,
#     Watermark Compaction, Diff-Aware Pre-Submit Audit, Active Poll Breaker)
# ---------------------------------------------------------------------------

class TestV62Upgrades(unittest.TestCase):
    def test_50_arbiter_disabled_by_default_3way_split_deterministic_winner(self):
        # 3 distinct actions: poll (high lp), repeat-failed (high lp), productive new action (moderate lp)
        def _handler(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("sleep 30 && tail /tmp/run.log"), r_lp=-0.05, rtok=80)
            if i == 1:
                return make_completion(tool_calls=bash_tc("pytest tests/test_core.py"), r_lp=-0.05, rtok=90)
            return make_completion(tool_calls=bash_tc("git diff src/core.py"), r_lp=-0.30, rtok=120)

        b1 = MockBackend(handler=_handler)
        cfg = up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1")
        self.assertFalse(cfg.allow_arbiter)
        proxy = RunningProxy(cfg)
        try:
            msgs = _agent_msgs([
                ("sed -i 's/a/b/' src/core.py", '{"returncode": 0, "output": ""}'),
                ("pytest tests/test_core.py", '{"returncode": 1, "output": "FAILED test_core"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            # ZERO arbiter call (strictly 3 upstream calls!)
            self.assertEqual(len(b1.requests), 3)
            self.assertEqual(resp["unified_meta"]["version"], "v6.2")
            self.assertEqual(resp["unified_meta"]["vote"], "weighted:1/3")
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "git diff src/core.py")
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["arbiter_calls"], 0)
        finally:
            proxy.close()
            b1.close()

    def test_51_semantic_bash_normalization_forms_quorum2_early_cancel(self):
        # Verify semantic normalization directly
        k1 = up6.normalize_bash_command('cd /workspace/app && pytest  -k  "test_alpha"   # run target')
        k2 = up6.normalize_bash_command("pytest -k 'test_alpha'")
        k3 = up6.normalize_bash_command("pytest -k test_alpha")
        self.assertEqual(k1, k2)
        self.assertEqual(k2, k3)
        # Preserve quote semantics when $ variable expansion differs
        self.assertNotEqual(
            up6.normalize_bash_command('echo "$HOME"'),
            up6.normalize_bash_command("echo '$HOME'"),
        )
        # Merge plain literal string quote style
        self.assertEqual(
            up6.normalize_bash_command("grep -rn 'hello world' src/"),
            up6.normalize_bash_command('grep -rn "hello world" src/ # find string'),
        )

        # End-to-end Quorum-2 early cancel via semantic bash equivalence
        lock = threading.Lock()
        counter = [0]

        def _handler(body, _idx):
            with lock:
                n = counter[0]
                counter[0] += 1
            if n == 0:
                return make_completion(tool_calls=bash_tc('cd /repo && pytest -k "test_alpha" # check'), r_lp=-0.18)
            if n == 1:
                return make_completion(tool_calls=bash_tc("pytest   -k 'test_alpha'"), r_lp=-0.20)
            chunk = {"id": "slow", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "slow..."}}]}
            return ("sse", [chunk, 1.5, chunk, 1.5, "[DONE]"])

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            t0 = time.time()
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            elapsed = time.time() - t0
            self.assertEqual(st, 200)
            self.assertLess(elapsed, 1.2, f"Semantic Quorum-2 early cancel failed! elapsed={elapsed:.2f}s")
            self.assertIn(":q2", resp["unified_meta"]["route"])
            self.assertTrue(resp["unified_meta"]["vote"].startswith("quorum:"))
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["quorum2_early_cancels"], 1)
            self.assertEqual(metrics["arbiter_calls"], 0)
        finally:
            proxy.close()
            b1.close()

    def test_52_tier1_stricter_escalation_keeps_thorough_edit_n1(self):
        # A thorough Tier-1 edit with 8000 rtok and confident logprob (-0.25) MUST NOT escalate!
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest -q"), r_lp=-0.25, rtok=8000))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("sed -i 's/a/b/' mod.py", '{"returncode": 0, "output": ""}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            self.assertEqual(resp["unified_meta"]["route"], "tier1_fast_path")
        finally:
            proxy.close()
            b1.close()

    def test_53_watermark_quantized_compaction_92pct_and_bit_exact_prefix(self):
        cfg = up6.UnifiedProxyConfig(profile="5090", context_window=262144, context_compact=True, verbose=False)
        state = up6.RuntimeState(cfg)
        # 92% threshold check: 262144 * 0.92 * 3.2 = 771,751 chars
        self.assertGreater(cfg.context_compact_char_limit, 770000)

        # Prompt at ~88% (740K chars) MUST NOT trigger proactive compaction!
        mid_msgs = [{"role": "system", "content": "SYS_92"}, {"role": "user", "content": "Task 92pct check"}]
        for i in range(18):
            mid_msgs.append({"role": "tool", "tool_call_id": f"m{i}", "content": "A" * 41000})  # ~738K chars
        out_mid, did_mid = up6.maybe_compact_proactive({"messages": mid_msgs, "tools": [BASH_TOOL]}, state)
        self.assertFalse(did_mid)
        self.assertEqual(state.metrics.context_compactions, 0)

        # Prompt > 92% (~840K chars across 24 msgs) triggers compaction pinned to quantized watermark (multiple of 8!)
        turn1_msgs = [{"role": "system", "content": "SYS_WM"}, {"role": "user", "content": "Task watermark invariance"}]
        for i in range(22):
            turn1_msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": f"H{i}_" + ("B" * 39000) + f"_T{i}"})
        out1, did1 = up6.maybe_compact_proactive({"messages": turn1_msgs, "tools": [BASH_TOOL]}, state)
        self.assertTrue(did1)
        fp = up6.conversation_fingerprint(turn1_msgs)
        wm1, pl1 = state.compaction_watermarks.get(fp)
        self.assertEqual(wm1 % 8, 0)
        self.assertGreaterEqual(wm1, 8)
        self.assertEqual(state.metrics.context_compactions, 1)

        # Turn 2: client resends FULL uncompacted turn1_msgs + 2 new small messages -> BIT-EXACT SAME PREFIX!
        turn2_msgs = list(turn1_msgs) + [
            {"role": "assistant", "content": "", "tool_calls": bash_tc("git status", call_id="c23")},
            {"role": "tool", "tool_call_id": "c23", "content": '{"returncode": 0, "output": "clean"}'},
        ]
        out2, did2 = up6.maybe_compact_proactive({"messages": turn2_msgs, "tools": [BASH_TOOL]}, state)
        self.assertTrue(did2)
        self.assertEqual(out2["messages"][: len(turn1_msgs)], out1["messages"])
        self.assertEqual(state.compaction_watermarks.get(fp), (wm1, pl1))
        self.assertEqual(state.metrics.context_compactions, 1)  # Watermark did NOT shift!
        self.assertEqual(state.metrics.context_compaction_reuses, 1)

        # Turn 3: another 2 messages -> STILL bit-exact prefix!
        turn3_msgs = list(turn2_msgs) + [
            {"role": "assistant", "content": "", "tool_calls": bash_tc("pytest", call_id="c24")},
            {"role": "tool", "tool_call_id": "c24", "content": '{"returncode": 0, "output": "ok"}'},
        ]
        out3, did3 = up6.maybe_compact_proactive({"messages": turn3_msgs, "tools": [BASH_TOOL]}, state)
        self.assertTrue(did3)
        self.assertEqual(out3["messages"][: len(turn2_msgs)], out2["messages"])
        self.assertEqual(state.metrics.context_compactions, 1)

    def test_54_no_duplicate_compaction_across_n3_candidates_and_clamp_first_400(self):
        # 1) Verify clamp-first in recover_from_400
        cfg = up6.UnifiedProxyConfig(profile="5090", context_window=262144, context_compact=True, verbose=False)
        state = up6.RuntimeState(cfg)
        msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Clamp first test"}] + [
            {"role": "tool", "tool_call_id": f"c{i}", "content": "X" * 10000} for i in range(16)
        ]
        body = {"messages": msgs, "max_tokens": 32768}
        err_tight = "maximum context length is 262144 tokens, prompt has 259500 tokens, request at most 2644 reply tokens"
        rec, did_compact = up6.recover_from_400(body, err_tight, state, allow_compact=True)
        self.assertIsNotNone(rec)
        self.assertFalse(did_compact)
        self.assertEqual(rec["max_tokens"], 2644)
        self.assertEqual(rec["messages"], msgs)
        self.assertEqual(state.metrics.context_compactions, 0)

        # True overflow with no clamp room falls back to compaction
        err_overflow = "rendered prompt has 266000 tokens, exceeds the context window of 262144 tokens"
        rec2, did_compact2 = up6.recover_from_400(body, err_overflow, state, allow_compact=True)
        self.assertIsNotNone(rec2)
        self.assertTrue(did_compact2)
        self.assertEqual(state.metrics.context_compactions, 1)

        # 2) Verify proactive compaction runs ONLY ONCE across an N=3 Tier-2 consensus request (NOT inside upstream_stream_collect!)
        b1 = MockBackend(handler=lambda b, i: make_completion(tool_calls=bash_tc(f"cat f{i}.py")))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            huge_turns = [("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')]
            for i in range(20):
                huge_turns.append((f"cat log_{i}.txt", '{"returncode": 0, "output": "' + ("Z" * 42000) + '"}'))
            huge_turns.append(("pytest", '{"returncode": 1, "output": "FAILED test_a"}'))
            hmsgs = _agent_msgs(huge_turns, task="Single compaction across N=3 test")
            st, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": hmsgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 3)
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["context_compactions"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_55_presubmit_audit_diff_aware_yarn_jest_and_verdict_format(self):
        captured: List[str] = []

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                captured.append(body["messages"][1]["content"])
                return make_completion(content="VERDICT: APPROVE")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs(
                [
                    ("sed -i 's/oldVal/newVal/' src/widget.ts", '{"returncode": 0, "output": ""}'),
                    ("git diff src/widget.ts", '{"returncode": 0, "output": "diff --git a/src/widget.ts b/src/widget.ts\\n@@ -1,2 +1,2 @@\\n-const x = oldVal;\\n+const x = newVal;"}'),
                    ("yarn jest src/widget.test.ts --runInBand", '{"returncode": 0, "output": "Tests: 14 passed, 14 total"}'),
                ],
                task="Update widget.ts to use newVal and ensure unit tests pass.",
            )
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(captured), 1)
            ap = captured[0]
            self.assertIn("Update widget.ts to use newVal", ap)
            self.assertIn("diff --git a/src/widget.ts b/src/widget.ts", ap)
            self.assertIn("+const x = newVal;", ap)
            self.assertIn("yarn jest src/widget.test.ts", ap)
            self.assertIn("Tests: 14 passed", ap)
            self.assertIn("verified_since_last_edit=True", ap)
            self.assertIn("unverified_edit=False", ap)
            self.assertEqual(resp["unified_meta"]["audit"], "approved:approved")

            # Also test VERDICT: INTERCEPT parser directly
            ok, reason, cmd = up6._parse_audit_decision(
                "VERDICT: INTERCEPT: Missing null check edge case.\n```bash\npytest -k test_null\n```"
            )
            self.assertTrue(ok)
            self.assertIn("Missing null check", reason)
            self.assertEqual(cmd, "pytest -k test_null")
        finally:
            proxy.close()
            b1.close()

    def test_56_dirty_shim_detection_and_general_test_command_recognition(self):
        cfg = up6.UnifiedProxyConfig(profile="5090")
        # Dirty shims MUST be flagged
        for bad_cmd in (
            "mkdir -p third_party/pkg && cat <<'EOF' > third_party/pkg/stub.go\npackage pkg\nEOF",
            "go work init . ./local_stub",
            "echo 'go 1.22' > go.work",
            "ln -sf /tmp/fake_dep ./vendor/dep",
        ):
            sig = up6.classify_agent_turn(_agent_msgs([(bad_cmd, '{"returncode": 0, "output": ""}')]), cfg)
            self.assertTrue(sig.dirty_shim_flag, f"Expected dirty_shim_flag=True for: {bad_cmd}")

        # Normal read of third_party/ MUST NOT false-positive
        clean_sig = up6.classify_agent_turn(_agent_msgs([("ls -la third_party/", '{"returncode": 0, "output": "ok"}')]), cfg)
        self.assertFalse(clean_sig.dirty_shim_flag)

        # All major test runners recognized cleanly
        for tcmd in (
            "yarn jest src/a.test.tsx",
            "npm test",
            "pytest -q tests/",
            "go test ./pkg/...",
            "cargo test --lib",
            "python3 -m unittest discover",
            "node --test tests/a.js",
            "make test",
            "timeout 120 go test ./...",
        ):
            self.assertEqual(up6.classify_bash_command(tcmd), "test", f"Expected 'test' for: {tcmd}")

    def test_57_active_poll_loop_breaker_interleaved_polls_triggers_1x_nonpoll_retry(self):
        # Interleaved polls across last 8 turns (consecutive_poll_turns == 0, recent_poll_turns == 2!)
        msgs = _agent_msgs([
            ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "still running"}'),
            ("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}'),
            ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "still running"}'),
            ("cat app.py", '{"returncode": 0, "output": "x=2"}'),
        ])
        cfg = up6.UnifiedProxyConfig(profile="5090")
        sig = up6.classify_agent_turn(msgs, cfg)
        self.assertEqual(sig.consecutive_poll_turns, 0)
        self.assertEqual(sig.recent_poll_turns, 2)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "interleaved_poll_loop")

        def _handler(body, i):
            last_msg = (body.get("messages") or [{}])[-1].get("content", "")
            if "do not run another sleep/poll command" in last_msg:
                return make_completion(tool_calls=bash_tc("pytest -q tests/test_app.py"), r_lp=-0.15, rtok=100)
            # All 3 consensus candidates stubbornly propose another poll!
            return make_completion(tool_calls=bash_tc(f"sleep {40 + i} && tail /tmp/build.log"), r_lp=-0.10, rtok=100)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            # 3 consensus calls + 1 constrained non-poll retry = 4 total
            self.assertEqual(len(b1.requests), 4)
            self.assertEqual(b1.requests[3]["body"]["thinking_budget"], 1024)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "pytest -q tests/test_app.py")
            self.assertIn("+poll_breaker", resp["unified_meta"]["vote"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["poll_loop_breaks"], 1)
            self.assertGreaterEqual(metrics["anti_poll_penalties"], 3)
        finally:
            proxy.close()
            b1.close()

    def test_58_active_poll_loop_breaker_capped_at_one_retry(self):
        msgs = _agent_msgs([
            ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "running"}'),
            ("cat app.py", '{"returncode": 0, "output": "ok"}'),
            ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "running"}'),
        ])
        # Even the 1x retry still returns a poll -> must NOT loop past 1 retry!
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc(f"sleep {30 + i}"), r_lp=-0.12))
        proxy = RunningProxy(up6.UnifiedProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 4)  # 3 consensus + strictly max 1 poll-breaker retry
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["poll_loop_breaks"], 0)
        finally:
            proxy.close()
            b1.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
