#!/usr/bin/env python3
"""inkling-verify v3.4: an OpenAI-compatible front for the engine (5090).
- Model "<id>" (DEFAULT_CONSENSUS=1) and "<id>-consensus" run Adaptive Consensus v3.4:
  * Agentic tool-calling requests (caller supplies `tools`, `TOOL_CONSENSUS_ENABLE=1`):
    Uncertainty-Gated N=2 Tool DeepConf (`TOOL_CONSENSUS_N=2`, `TOOL_CONSENSUS_RTOK=6000`,
    soft `TOOL_THINK_BUDGET=20480`, `answer_max=8192`). Fast-path N=1 on routine clean confident
    valid tool calls; escalates +1 only on low DeepConf, invalid/missing tool call, cap-hit/panic,
    or deep thinking (>= 6000 tok), supporting both JSON and clean SSE streaming.
  * Non-tool requests: Adaptive Consensus v3 (2/2 early-stop, 2-wave cap-hit fanout, 112K escape).
- Model "<id>-direct" passes through unchanged to UPSTREAM (never runs tool/text consensus).
- Model "<id>-verified" drafts a reply and verifies Python modules in a locked-down container
  (never runs tool consensus).
- Real-Time Loop / Rumination Guard (`LOOP_GUARD=1`): monitors incoming `reasoning_content` SSE
  chunks, aborts runaway repetition loops immediately, and retries once with `thinking_budget <= 12288`.
- Prefix-Preserving Context Compaction (`CONTEXT_COMPACT=1`, `CONTEXT_WINDOW=262144`): triggers ONLY
  above 85% context window or on HTTP 400 with `avail < 4096` reply tokens, preserving `messages[0]`,
  `tools`, and the most recent 8 messages 100% verbatim.
- Stream & Upstream Resilience (`UPSTREAM_RETRY_ONCE=1`, v3.4):
  * Always logs non-200, exception, and hollow-stream (`0` tokens / `finish_reason=None`) outcomes
    with full request metadata.
  * Never silently returns a 0-token HTTP 200. If an upstream stream fails before any content,
    reasoning, or tool_calls token is flushed to the client (e.g., transient 500/502/GraphNotPermitted/
    empty stream), performs 1 clean automatic retry (falling back to a single-stream direct call if
    consensus fanout failed) before emitting a proper error.
"""
import concurrent.futures
import hmac
import http.client
import http.server
import json
import math
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from collections import defaultdict

E = os.environ.get
UP = E("UPSTREAM", "http://127.0.0.1:8899").rstrip("/")
PORT = int(E("PORT", "8897"))
API_KEY = E("TENSORFOLD_API_KEY", "").strip()
WORK = E("WORK", "/tmp/inkling-verify")
SUFFIX = "-verified"
CONSENSUS_SUFFIX = "-consensus"
DIRECT_SUFFIX = "-direct"
DEFAULT_CONSENSUS = E("DEFAULT_CONSENSUS", "1").lower() not in ("0", "false", "no", "off")

TOOL_CONSENSUS_ENABLE = E("TOOL_CONSENSUS_ENABLE", "1").lower() not in ("0", "false", "no", "off")
TOOL_CONSENSUS_N = max(1, int(E("TOOL_CONSENSUS_N", "2")))
TOOL_CONSENSUS_RTOK = int(E("TOOL_CONSENSUS_RTOK", "6000"))
TOOL_CONSENSUS_ANSWER_MAX = int(E("TOOL_CONSENSUS_ANSWER_MAX", "8192"))
TOOL_THINK_BUDGET = int(E("TOOL_THINK_BUDGET", "20480"))
CONSENSUS_DC_MEAN_THR = float(E("CONSENSUS_DC_MEAN_THR", "-0.92"))
CONSENSUS_DC_TAIL_THR = float(E("CONSENSUS_DC_TAIL_THR", "-1.10"))
CONSENSUS_DC_BETA = float(E("CONSENSUS_DC_BETA", "5.0"))

LOOP_GUARD = E("LOOP_GUARD", "1").lower() not in ("0", "false", "no", "off")
CONTEXT_COMPACT = E("CONTEXT_COMPACT", "1").lower() not in ("0", "false", "no", "off")
CONTEXT_WINDOW = int(E("CONTEXT_WINDOW", "262144"))
CONTEXT_COMPACT_CHAR_LIMIT = int(CONTEXT_WINDOW * 0.85 * 3.2)
UPSTREAM_RETRY_ONCE = E("UPSTREAM_RETRY_ONCE", "1").lower() not in ("0", "false", "no", "off")
SSE_EARLY_HEADERS_SEC = float(E("SSE_EARLY_HEADERS_SEC", "15.0"))

CONSENSUS_N = max(2, int(E("CONSENSUS_N", "3")))
CONSENSUS_MAX_N = max(CONSENSUS_N, int(E("CONSENSUS_MAX_N", "5")))
CONSENSUS_TRIGGER = int(E("CONSENSUS_TRIGGER_TOKENS", "12000"))
CONSENSUS_LONGCTX_PROMPT = int(E("CONSENSUS_LONGCTX_PROMPT", "24000"))
CONSENSUS_LONGCTX_TRIGGER = int(E("CONSENSUS_LONGCTX_TRIGGER", "2000"))
CONSENSUS_BUDGET = int(E("CONSENSUS_BUDGET", "62000"))
CONSENSUS_FOCUSED_BUDGET = int(E("CONSENSUS_FOCUSED_BUDGET", "52000"))
CONSENSUS_ESCAPE_BUDGET = int(E("CONSENSUS_ESCAPE_BUDGET", "112000"))
CONSENSUS_ANSWER_MAX = int(E("CONSENSUS_ANSWER_MAX", "4096"))
CONSENSUS_WARN1_CAP = int(E("CONSENSUS_WARN1_CAP", "32768"))
CONSENSUS_LOWCONF_PROB = float(E("CONSENSUS_LOWCONF_PROB", "0.72"))
CONSENSUS_SELF_AUDIT_RTOK = int(E("CONSENSUS_SELF_AUDIT_RTOK", "8000"))
IMAGE = E("SANDBOX_IMAGE", "python:3.12-slim")
ROUNDS = int(E("VERIFY_ROUNDS", "3"))
DRAFT_BUDGET = int(E("DRAFT_BUDGET", "32000"))
FINDER_BUDGET = int(E("FINDER_BUDGET", "12000"))
FIXER_BUDGET = int(E("FIXER_BUDGET", "32000"))
FINDER_CALLS = int(E("FINDER_CALLS", "10"))
FIXER_CALLS = int(E("FIXER_CALLS", "12"))
MIN_CODE = int(E("VERIFY_MIN_CODE_CHARS", "400"))

RUN = {"type": "function", "function": {"name": "run_python", "description": "Run a Python 3 script in the project directory (the module under review is importable from it). Returns stdout and stderr, cut to 4000 characters. 30 second limit, no network, standard library only.",
       "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "the complete script"}}, "required": ["code"]}}}
WRITE = {"type": "function", "function": {"name": "write_module", "description": "Replace the module file with new source. Always pass the COMPLETE file, never a fragment or a diff.",
         "parameters": {"type": "object", "properties": {"source": {"type": "string", "description": "the complete new module source"}}, "required": ["source"]}}}
FINDER = ("You are a test engineer. You review ONE Python module against the request it was written for and find real bugs in it. "
          "Work by evidence: write test scripts and run them with run_python (the module file {mod} is importable as `{name}`). "
          "Prefer randomized differential tests against a tiny brute-force reference model (a dict, a sorted list, a plain string), with many operations and a fixed seed, "
          "plus the edge cases the request names (empty input, out-of-range arguments, required exceptions, invariants, complexity limits). "
          "When a test fails, shrink it to a short reproducer. You may make at most {n} tool calls. "
          "Report a bug only when a script you ran actually failed because of the module, not because of a mistake in your own test: re-check a failing test against the request before you blame the module. "
          "The first line of your final message must be exactly `VERDICT: BUGS` or `VERDICT: CLEAN`. After VERDICT: BUGS list every bug: a minimal reproducing script, expected versus actual behaviour, and the function you suspect. "
          "After VERDICT: CLEAN say in two lines what you tested. A correct module is a normal outcome: do not invent problems. Do not rewrite the module yourself.")
FIXER = ("You are the engineer who owns the Python module {mod} (importable as `{name}`). You receive the request it was written for, its current source and a bug report from a tester. "
         "Fix every reported bug, and anything else you find wrong against the request, while keeping the exact API names. "
         "The full source is in the message: do not spend tool calls printing or re-reading the file. Decide the fix by reasoning, then your FIRST tool call must be write_module with the COMPLETE corrected file. "
         "After that use run_python to verify: re-run the reported reproducers and a randomized differential test against a brute-force reference. "
         "If verification fails, fix and write again. You may make at most {n} tool calls; make sure the file on disk is your best version before you stop. "
         "Finish with a short message that starts with DONE.")
DEBUG = E("VERIFY_DEBUG", "") == "1"
BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_TRANSIENT_ERR_RE = re.compile(
    r"(?:GraphNotPermitted|round failed|streams?\s+fail|hollow stream|without choices|"
    r"empty upstream stream|upstream stream failed|upstream failed|connection reset|"
    r"broken pipe|remote end closed|bad gateway|service unavailable|internal server error)",
    re.I,
)


def _err_summary(obj, max_len=240):
    if isinstance(obj, dict):
        err = obj.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("type") or err.get("code") or json.dumps(err, ensure_ascii=False)
            return str(msg)[:max_len]
        if err is not None:
            return str(err)[:max_len]
    try:
        return json.dumps(obj, ensure_ascii=False)[:max_len]
    except Exception:
        return str(obj)[:max_len]


def _req_meta(body, data_len=0):
    if not isinstance(body, dict):
        return f"bytes={data_len}"
    return (
        f"model={body.get('model')} stream={bool(body.get('stream'))} "
        f"tools={len(body.get('tools') or [])} msgs={len(body.get('messages') or [])} bytes={data_len}"
    )


def _base_model_name(mname: str) -> str:
    s = str(mname or "")
    for suf in (CONSENSUS_SUFFIX, DIRECT_SUFFIX, SUFFIX):
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


def _is_hollow_completion(obj):
    """Return (True, reason) when a 200 chat completion carries 0 content/reasoning/tool_calls tokens."""
    if not isinstance(obj, dict):
        return True, "non-dict completion payload"
    if isinstance(obj.get("error"), dict) or obj.get("object") == "error":
        return True, f"embedded error payload: {_err_summary(obj, 160)}"
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return True, "missing or empty choices"
    ch0 = choices[0] or {}
    msg = ch0.get("message") or {}
    has_content = bool(msg.get("content"))
    has_reasoning = bool(msg.get("reasoning_content") or msg.get("reasoning"))
    has_tcs = bool(msg.get("tool_calls"))
    if not (has_content or has_reasoning or has_tcs):
        fin = ch0.get("finish_reason")
        ctok = ((obj.get("usage") or {}).get("completion_tokens") or 0)
        return True, f"hollow 0-token completion (ctok={ctok}, finish_reason={fin})"
    return False, ""


def _is_transient_failure(code, j):
    """Classify whether an upstream error or hollow completion is eligible for 1 clean retry."""
    if code == 499:
        return False
    if code in (500, 502, 503, 504):
        return True
    if code == 200:
        hollow, _ = _is_hollow_completion(j)
        return hollow
    if code in (401, 403, 404, 422):
        return False
    if code == 400 and _TRANSIENT_ERR_RE.search(_err_summary(j, 400)):
        return True
    return False


def _canon_obj(x):
    if isinstance(x, dict):
        return {k: _canon_obj(x[k]) for k in sorted(x.keys())}
    if isinstance(x, list):
        return [_canon_obj(v) for v in x]
    return x


def _canonicalize_request(body):
    """Stabilize KV-prefix-sensitive fields (tools order/schema + historical tool_call args) without altering semantics."""
    if not isinstance(body, dict):
        return body, False
    changed = False
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        canon_tools = [_canon_obj(t) for t in tools]
        canon_tools.sort(key=lambda t: str((t.get("function") or {}).get("name") if isinstance(t, dict) else ""))
        if canon_tools != tools:
            body = dict(body)
            body["tools"] = canon_tools
            changed = True
    msgs = body.get("messages")
    if isinstance(msgs, list) and msgs:
        new_msgs = None
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            tcs = m.get("tool_calls")
            if not isinstance(tcs, list) or not tcs:
                continue
            new_tcs = None
            for j, tc in enumerate(tcs):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            canon_args = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                            if canon_args != args:
                                if new_tcs is None:
                                    new_tcs = list(tcs)
                                ntc = dict(tc)
                                nfn = dict(fn)
                                nfn["arguments"] = canon_args
                                ntc["function"] = nfn
                                new_tcs[j] = ntc
                    except Exception:
                        pass
            if new_tcs is not None:
                if new_msgs is None:
                    new_msgs = list(msgs)
                nm = dict(m)
                nm["tool_calls"] = new_tcs
                new_msgs[i] = nm
        if new_msgs is not None:
            if not changed:
                body = dict(body)
            body["messages"] = new_msgs
            changed = True
    return body, changed


_CTX_MAX_REPLY_RE = re.compile(r"request at most (\d+) reply tokens", re.I)
_CTX_OVERFLOW_RE = re.compile(r"(?:leaves no room for a reply|exceeds the context window|context_length_exceeded)", re.I)
_CTX_MAX_LEN_RE = re.compile(r"maximum context length is (\d+) tokens", re.I)
_CTX_PROMPT_TOK_RE = re.compile(r"(?:rendered prompt|prompt) has (\d+) tokens", re.I)


def _msg_content_len(m):
    c = m.get("content")
    total = 0
    if isinstance(c, str):
        total += len(c)
    elif isinstance(c, list):
        for p in c:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                total += len(p["text"])
    r = m.get("reasoning_content") or m.get("reasoning")
    if isinstance(r, str):
        total += len(r)
    for tc in (m.get("tool_calls") or []):
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                total += len(fn["arguments"])
    return total


def _estimate_prompt_chars(body):
    if not isinstance(body, dict):
        return 0
    total = 0
    for m in (body.get("messages") or []):
        if isinstance(m, dict):
            total += _msg_content_len(m)
    tools = body.get("tools")
    if tools:
        try:
            total += len(json.dumps(tools, ensure_ascii=False))
        except Exception:
            pass
    return total


def _compact_str(s: str, min_len: int = 3000, head: int = 1000, tail: int = 800):
    if len(s) <= min_len:
        return s, 0
    removed = len(s) - (head + tail)
    if removed <= 100:
        return s, 0
    marker = f"\n...[compacted {removed} chars to stay within 262K context]...\n"
    new_s = s[:head] + marker + s[-tail:]
    freed = max(0, len(s) - len(new_s))
    return new_s, freed


def _compact_context(body, target_free=48000, allow_second_pass=False):
    """Prefix-preserving compaction of old bulky tool/user tool-result messages.
    Preserves messages[0] (system), tools schema, and the most recent 8 messages 100% verbatim.
    """
    if not CONTEXT_COMPACT or not isinstance(body, dict):
        return body, 0, 0
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) <= 9:
        return body, 0, 0
    end_idx = len(msgs) - 8
    cur_msgs = list(msgs)
    freed_total = 0
    compacted_indices = set()

    passes = [(3000, 1000, 800)]
    if allow_second_pass:
        passes.append((1200, 400, 300))

    for min_len, head, tail in passes:
        if freed_total >= target_free:
            break
        for i in range(1, end_idx):
            if freed_total >= target_free:
                break
            m = cur_msgs[i]
            if not isinstance(m, dict):
                continue
            if m.get("role") not in ("tool", "user"):
                continue
            c = m.get("content")
            if isinstance(c, str):
                if len(c) > min_len:
                    nc, freed = _compact_str(c, min_len=min_len, head=head, tail=tail)
                    if freed > 0:
                        nm = dict(m)
                        nm["content"] = nc
                        cur_msgs[i] = nm
                        freed_total += freed
                        compacted_indices.add(i)
            elif isinstance(c, list):
                new_parts = None
                msg_freed = 0
                for j, part in enumerate(c):
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        txt = part["text"]
                        if len(txt) > min_len:
                            ntxt, freed = _compact_str(txt, min_len=min_len, head=head, tail=tail)
                            if freed > 0:
                                if new_parts is None:
                                    new_parts = list(c)
                                np = dict(part)
                                np["text"] = ntxt
                                new_parts[j] = np
                                msg_freed += freed
                if new_parts is not None:
                    nm = dict(m)
                    nm["content"] = new_parts
                    cur_msgs[i] = nm
                    freed_total += msg_freed
                    compacted_indices.add(i)

    if not compacted_indices:
        return body, 0, 0
    out = dict(body)
    out["messages"] = cur_msgs
    log(f"context-compact: freed {freed_total} chars across {len(compacted_indices)} old tool messages")
    return out, freed_total, len(compacted_indices)


def _maybe_compact_proactive(body):
    """Compact ONLY when estimated prompt chars exceed 85% of CONTEXT_WINDOW (~710K chars for 262K)."""
    if not CONTEXT_COMPACT or not isinstance(body, dict):
        return body, False
    est = _estimate_prompt_chars(body)
    if est <= CONTEXT_COMPACT_CHAR_LIMIT:
        return body, False
    target = max(48000, est - CONTEXT_COMPACT_CHAR_LIMIT + 48000)
    compacted, freed, _ = _compact_context(body, target_free=target)
    return compacted, freed > 0


def _clamp_reply_tokens_from_400(body, raw_text):
    """If upstream returned HTTP 400 because prompt+max_tokens > context_window, clamp reply tokens to available room."""
    if not isinstance(body, dict):
        return None
    m = _CTX_MAX_REPLY_RE.search(raw_text or "")
    if not m:
        return None
    avail = int(m.group(1))
    if avail < 64:
        return None
    cur_mt = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
    if cur_mt > 0 and cur_mt <= avail:
        return None
    clamped = dict(body)
    if "max_completion_tokens" in clamped:
        clamped["max_completion_tokens"] = avail
    if "max_tokens" in clamped or "max_completion_tokens" not in clamped:
        clamped["max_tokens"] = avail
    if "thinking_budget" in clamped and int(clamped["thinking_budget"] or 0) >= avail:
        clamped["thinking_budget"] = max(0, avail - 512)
    if "answer_max" in clamped and int(clamped["answer_max"] or 0) > avail:
        clamped["answer_max"] = avail
    log(f"context-clamp: clamped max_tokens {cur_mt or 'default'} -> {avail} to fit context window")
    return clamped


def _calc_compact_target_chars(raw_text, avail=None):
    m_max = _CTX_MAX_LEN_RE.search(raw_text or "")
    m_ptok = _CTX_PROMPT_TOK_RE.search(raw_text or "")
    ctx_win = int(m_max.group(1)) if m_max else CONTEXT_WINDOW
    ptok = int(m_ptok.group(1)) if m_ptok else ((ctx_win - avail) if avail is not None else 0)
    if ptok > 0:
        tok_to_free = max(16384, ptok - (ctx_win - 16384))
        return max(64000, tok_to_free * 4)
    return 64000


def _recover_from_400(body, raw_text, allow_compact=True):
    """Recover from HTTP 400 context-window error:
    - Compact on overflow ('leaves no room for a reply' / 'exceeds the context window' / 'context_length_exceeded')
      OR when 'request at most N reply tokens' has avail < 4096.
    - Otherwise clamp reply tokens when avail >= 4096.
    """
    if not isinstance(body, dict):
        return None, False
    txt = raw_text or ""
    m = _CTX_MAX_REPLY_RE.search(txt)
    is_overflow = bool(_CTX_OVERFLOW_RE.search(txt))
    if not m and not is_overflow:
        return None, False
    avail = int(m.group(1)) if m else None
    if allow_compact and CONTEXT_COMPACT and (is_overflow or (avail is not None and avail < 4096)):
        target_free = _calc_compact_target_chars(txt, avail=avail)
        compacted, freed, _ = _compact_context(body, target_free=target_free, allow_second_pass=True)
        if freed > 0:
            return compacted, True
    if m:
        clamped = _clamp_reply_tokens_from_400(body, txt)
        if clamped is not None:
            return clamped, False
    return None, False


def _detect_reasoning_loop(reas_tail: str) -> bool:
    """Detect pathological repetition loops in the sliding window of reasoning_content.
    Triggers if any non-whitespace 64-char chunk repeats >= 6 times in last 3,000 chars
    OR last 1,500 chars has zlib compression ratio < 0.14.
    """
    if not reas_tail or len(reas_tail) < 384:
        return False
    win = reas_tail[-3000:]
    if len(win) >= 1500:
        tail_b = win[-1500:].encode("utf-8", "ignore")
        if len(tail_b) >= 1500 and (len(zlib.compress(tail_b, 1)) / len(tail_b)) < 0.14:
            return True
    if len(win) >= 64 * 6:
        seen = set()
        limit = len(win) - 63
        for i in range(0, limit, 16):
            sub = win[i : i + 64]
            if sub in seen:
                continue
            seen.add(sub)
            if len("".join(sub.split())) < 32:
                continue
            if win.count(sub) >= 6:
                return True
    return False


def _tail_from_parts(parts, max_chars=3000):
    buf = []
    n = 0
    for p in reversed(parts):
        buf.append(p)
        n += len(p)
        if n >= max_chars:
            break
    s = "".join(reversed(buf))
    return s[-max_chars:] if len(s) > max_chars else s


class CancelGroup:
    """Coordinates instant cancellation of parallel upstream HTTP connections."""
    def __init__(self):
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._conns = set()

    def is_set(self):
        return self.event.is_set()

    def register(self, conn):
        with self._lock:
            if self.event.is_set():
                self._close_conn(conn)
                return False
            self._conns.add(conn)
            return True

    def unregister(self, conn):
        with self._lock:
            self._conns.discard(conn)

    @staticmethod
    def _close_conn(conn):
        try:
            s = getattr(conn, "sock", None)
            if s is not None:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                try:
                    s.close()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass

    def cancel(self):
        with self._lock:
            self.event.set()
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            self._close_conn(conn)


def _open_upstream_conn(timeout):
    parsed = urllib.parse.urlsplit(UP)
    host = parsed.hostname or "127.0.0.1"
    if parsed.scheme == "https":
        port = parsed.port or 443
        conn = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        port = parsed.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    base_path = parsed.path.rstrip("/")
    return conn, base_path


def upstream_stream_collect(path, body, auth, timeout=3600, cancel_group=None, _loop_retry=False, _compact_retries=0):
    """Call upstream using SSE streaming, supporting instant socket cancellation, real-time Loop-Guard,
    and prefix-preserving Context Compaction + Context-Clamp on HTTP 400.
    """
    if cancel_group is not None and cancel_group.is_set():
        return 499, {"cancelled": True}

    req_body = dict(body)
    req_body, _ = _maybe_compact_proactive(req_body)
    req_body["stream"] = True
    req_body["stream_options"] = {"include_usage": True}

    data = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
    hdrs = {
        "Authorization": auth or "",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }

    conn, base_path = _open_upstream_conn(timeout)
    loop_aborted = False
    loop_chars = 0
    sse_error = None
    try:
        conn.connect()
        if cancel_group is not None and not cancel_group.register(conn):
            return 499, {"cancelled": True}
        conn.request("POST", base_path + path, body=data, headers=hdrs)
        resp = conn.getresponse()
        status = resp.status
        ctype = (resp.getheader("Content-Type") or "").lower()

        if status != 200:
            raw = resp.read()
            if cancel_group is not None:
                cancel_group.unregister(conn)
            conn.close()
            if status == 400 and _compact_retries < 3:
                recovered, _ = _recover_from_400(
                    req_body, raw.decode(errors="replace"), allow_compact=(_compact_retries < 2)
                )
                if recovered is not None:
                    return upstream_stream_collect(
                        path,
                        recovered,
                        auth,
                        timeout=timeout,
                        cancel_group=cancel_group,
                        _loop_retry=_loop_retry,
                        _compact_retries=_compact_retries + 1,
                    )
            try:
                err_obj = json.loads(raw)
            except Exception:
                err_obj = {"error": {"message": raw[:500].decode(errors="replace")}}
            log(f"upstream-sse: non-200 status={status} model={req_body.get('model')} err={_err_summary(err_obj)}")
            return status, err_obj

        if "text/event-stream" not in ctype:
            raw = resp.read()
            parsed_json = json.loads(raw)
            if isinstance(parsed_json, dict) and (isinstance(parsed_json.get("error"), dict) or parsed_json.get("object") == "error"):
                sse_error = parsed_json
            else:
                hollow, hreason = _is_hollow_completion(parsed_json)
                if hollow:
                    log(f"upstream-sse: hollow non-SSE 200 model={req_body.get('model')} reason={hreason}")
                    return 502, {"error": {"message": f"verify proxy: {hreason}", "type": "hollow_stream"}}
                return 200, parsed_json

        cid = None
        created = int(time.time())
        model = req_body.get("model", "")
        role = "assistant"
        content_parts = []
        reas_parts = []
        reas_len = 0
        last_loop_check = 0
        finish_reason = None
        usage_obj = None
        lp_content = []
        lp_reasoning = []
        tc_map = {}

        while sse_error is None:
            if cancel_group is not None and cancel_group.is_set():
                return 499, {"cancelled": True}
            raw_line = resp.readline()
            if not raw_line:
                break
            if cancel_group is not None and cancel_group.is_set():
                return 499, {"cancelled": True}
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            if not isinstance(ev, dict):
                continue
            if isinstance(ev.get("error"), dict) or ev.get("object") == "error":
                sse_error = ev
                break
            if ev.get("id") and not cid:
                cid = ev["id"]
            if ev.get("created"):
                created = ev["created"]
            if ev.get("model"):
                model = ev["model"]
            if isinstance(ev.get("usage"), dict):
                usage_obj = ev["usage"]

            choices = ev.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0] or {}
            if ch0.get("finish_reason") is not None:
                finish_reason = ch0["finish_reason"]

            lp = ch0.get("logprobs")
            if isinstance(lp, dict):
                if isinstance(lp.get("content"), list):
                    lp_content.extend(lp["content"])
                r_lp = lp.get("reasoning_content") if isinstance(lp.get("reasoning_content"), list) else lp.get("reasoning")
                if isinstance(r_lp, list):
                    lp_reasoning.extend(r_lp)

            delta = ch0.get("delta") or {}
            if delta.get("role"):
                role = delta["role"]
            r_delta = delta.get("reasoning_content")
            if r_delta is None:
                r_delta = delta.get("reasoning")
            if isinstance(r_delta, str) and r_delta:
                reas_parts.append(r_delta)
                reas_len += len(r_delta)
                if LOOP_GUARD and (not _loop_retry) and reas_len >= 1500 and (reas_len - last_loop_check >= 256):
                    last_loop_check = reas_len
                    if _detect_reasoning_loop(_tail_from_parts(reas_parts, 3000)):
                        loop_aborted = True
                        loop_chars = reas_len
                        break
            c_delta = delta.get("content")
            if isinstance(c_delta, str) and c_delta:
                content_parts.append(c_delta)
            tc_deltas = delta.get("tool_calls")
            if isinstance(tc_deltas, list):
                for pos, tcd in enumerate(tc_deltas):
                    if not isinstance(tcd, dict):
                        continue
                    idx = tcd.get("index", pos)
                    entry = tc_map.get(idx)
                    if entry is None:
                        entry = {
                            "id": tcd.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                            "type": tcd.get("type") or "function",
                            "function": {"name": "", "arguments": ""},
                        }
                        tc_map[idx] = entry
                    else:
                        if tcd.get("id"):
                            entry["id"] = tcd["id"]
                        if tcd.get("type"):
                            entry["type"] = tcd["type"]
                    fn = tcd.get("function") or {}
                    if isinstance(fn.get("name"), str) and fn["name"]:
                        entry["function"]["name"] += fn["name"]
                    if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                        entry["function"]["arguments"] += fn["arguments"]

        if loop_aborted or sse_error is not None:
            CancelGroup._close_conn(conn)
        else:
            has_payload = bool(content_parts or reas_parts or tc_map)
            ctok = (usage_obj.get("completion_tokens") or 0) if isinstance(usage_obj, dict) else 0
            if not has_payload:
                log(
                    f"upstream-sse: hollow stream model={model} ctok={ctok} finish_reason={finish_reason} "
                    f"ptok={(usage_obj or {}).get('prompt_tokens') if isinstance(usage_obj, dict) else None}"
                )
                return 502, {
                    "error": {
                        "message": f"upstream SSE stream closed with 0 tokens (hollow stream, finish_reason={finish_reason})",
                        "type": "hollow_stream",
                    }
                }
            msg = {"role": role, "content": "".join(content_parts)}
            if reas_parts:
                msg["reasoning_content"] = "".join(reas_parts)
            if tc_map:
                msg["tool_calls"] = [tc_map[k] for k in sorted(tc_map.keys())]
            choice_out = {
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason or ("tool_calls" if tc_map else "stop"),
            }
            if lp_content or lp_reasoning:
                lp_out = {}
                if lp_content:
                    lp_out["content"] = lp_content
                if lp_reasoning:
                    lp_out["reasoning_content"] = lp_reasoning
                choice_out["logprobs"] = lp_out
            out = {
                "id": cid or ("chatcmpl-" + uuid.uuid4().hex),
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [choice_out],
            }
            if usage_obj is not None:
                out["usage"] = usage_obj
            return 200, out
    except Exception as e:
        if cancel_group is not None and cancel_group.is_set():
            return 499, {"cancelled": True}
        log(f"upstream-sse: exception model={req_body.get('model')} err={type(e).__name__}: {e}")
        return 502, {"error": {"message": f"verify proxy: upstream stream failed: {e}", "type": "upstream_exception"}}
    finally:
        if cancel_group is not None:
            cancel_group.unregister(conn)
        try:
            conn.close()
        except Exception:
            pass

    if sse_error is not None:
        if _compact_retries < 3:
            recovered, _ = _recover_from_400(
                req_body, json.dumps(sse_error, ensure_ascii=False), allow_compact=(_compact_retries < 2)
            )
            if recovered is not None:
                return upstream_stream_collect(
                    path,
                    recovered,
                    auth,
                    timeout=timeout,
                    cancel_group=cancel_group,
                    _loop_retry=_loop_retry,
                    _compact_retries=_compact_retries + 1,
                )
        err_status = 400
        if isinstance(sse_error.get("error"), dict):
            st = sse_error["error"].get("status") or sse_error["error"].get("status_code")
            if isinstance(st, int) and 400 <= st <= 599:
                err_status = st
            elif _TRANSIENT_ERR_RE.search(_err_summary(sse_error, 400)):
                err_status = 502
        elif _TRANSIENT_ERR_RE.search(_err_summary(sse_error, 400)):
            err_status = 502
        log(f"upstream-sse: in-stream error status={err_status} model={req_body.get('model')} err={_err_summary(sse_error)}")
        return err_status, sse_error

    if loop_aborted:
        log(f"loop-guard: aborted runaway reasoning loop at {loop_chars} chars")
        if cancel_group is not None and cancel_group.is_set():
            return 499, {"cancelled": True}
        retry_body = dict(body)
        cur_tb = int(retry_body.get("thinking_budget") or 0)
        new_tb = min(cur_tb if cur_tb > 0 else 16384, 12288)
        mt = int(retry_body.get("max_tokens") or retry_body.get("max_completion_tokens") or 0)
        if mt > 0 and new_tb >= mt:
            new_tb = max(1024, mt - 1024)
        retry_body["thinking_budget"] = new_tb
        retry_body["answer_max"] = 8192
        return upstream_stream_collect(
            path,
            retry_body,
            auth,
            timeout=timeout,
            cancel_group=cancel_group,
            _loop_retry=True,
            _compact_retries=_compact_retries,
        )
    return 502, {"error": {"message": "verify proxy: empty upstream stream"}}


def upstream(path, body, auth, timeout=3600, _compact_retries=0):
    if body is not None:
        body, _ = _maybe_compact_proactive(body)
    payload = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    req = urllib.request.Request(UP + path, payload, {"Authorization": auth or "", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        raw = e.read()
        if e.code == 400 and body is not None and _compact_retries < 3:
            recovered, _ = _recover_from_400(body, raw.decode(errors="replace"), allow_compact=(_compact_retries < 2))
            if recovered is not None:
                return upstream(path, recovered, auth, timeout=timeout, _compact_retries=_compact_retries + 1)
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": {"message": raw[:500].decode(errors="replace")}}
    except Exception as e:
        return 502, {"error": {"message": f"verify proxy: upstream failed: {e}"}}


def _single_stream_direct_fallback(body, auth, timeout=3600):
    """Execute 1 clean single-stream direct call to UPSTREAM (no parallel consensus fanout)."""
    req = dict(body)
    req["model"] = _base_model_name(body.get("model", ""))
    req.pop("stream_options", None)
    req.pop("seed", None)
    code, j = upstream_stream_collect("/v1/chat/completions", req, auth, timeout=timeout)
    if code == 200:
        hollow, hreason = _is_hollow_completion(j)
        if hollow:
            return 502, {"error": {"message": f"verify proxy: direct fallback {hreason}", "type": "hollow_stream"}}
        j = dict(j)
        j["model"] = body.get("model", req["model"])
    return code, j


def run_script(d, code, timeout=30):
    with open(os.path.join(d, "_t.py"), "w") as f:
        f.write("import sys; sys.path.insert(0, '/work')\n" + code)
    os.chmod(os.path.join(d, "_t.py"), 0o644)
    name = "ivs-" + uuid.uuid4().hex[:12]
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--memory", "1g", "--memory-swap", "1g", "--cpus", "2", "--pids-limit", "128", "--read-only",
           "--tmpfs", "/tmp:size=64m", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534", "-e", "PYTHONDONTWRITEBYTECODE=1",
           "-v", f"{d}:/work:ro", "-w", "/tmp", IMAGE, "timeout", str(timeout), "python", "-B", "/work/_t.py"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 20)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return f"TIMEOUT: the script ran longer than {timeout} seconds and was killed"
    if r.returncode == 124:
        return f"TIMEOUT: the script ran longer than {timeout} seconds and was killed"
    out = (r.stdout[-2500:] + ("\n[stderr]\n" + r.stderr[-1500:] if r.stderr.strip() else "")).strip() or "(no output)"
    return f"exit code {r.returncode}\n{out}"


def agent(role, d, mod, user, auth, model, effort, seed, usage, note):
    n_calls = FINDER_CALLS if role == "finder" else FIXER_CALLS
    budget = FINDER_BUDGET if role == "finder" else FIXER_BUDGET
    tools = [RUN] if role == "finder" else [WRITE, RUN]
    msgs = [{"role": "system", "content": (FINDER if role == "finder" else FIXER).format(mod=mod, name=mod[:-3], n=n_calls)}, {"role": "user", "content": user}]
    calls = 0
    wrote = 0
    scripts = 0
    while True:
        over = calls >= n_calls
        b = {"model": model, "messages": msgs, "max_tokens": budget + (8000 if role == "finder" else 16000), "temperature": 0.7, "top_k": 20, "seed": seed + calls, "reasoning_effort": effort, "thinking_budget": budget}
        b["tools"] = tools
        if over:
            last = ("You have used all your tool calls. Write your final message now. First line exactly `VERDICT: BUGS` or `VERDICT: CLEAN`; after BUGS, for every bug that a script you ran demonstrated: a minimal reproducing script, expected versus actual behaviour, and the function you suspect."
                    if role == "finder" else "You have used all your tool calls. " + ("Reply with DONE." if wrote else "You never saved a fix: reply now with the COMPLETE corrected module in ONE ```python code block."))
            b["messages"] = msgs + [{"role": "user", "content": last}]
            b["tool_choice"] = "none"
        code, j = upstream("/v1/chat/completions", b, auth)
        if code != 200:
            return "", calls, wrote, scripts, f"{code} {str(j)[:200]}"
        u = j.get("usage") or {}
        usage["prompt_tokens"] += u.get("prompt_tokens") or 0
        usage["completion_tokens"] += u.get("completion_tokens") or 0
        m = j["choices"][0]["message"]
        tcs = m.get("tool_calls") or []
        if not tcs or over:
            return m.get("content") or "", calls, wrote, scripts, None
        asst_entry = {"role": "assistant", "content": m.get("content"), "tool_calls": tcs}
        if m.get("reasoning_content"):
            asst_entry["reasoning_content"] = m["reasoning_content"]
        msgs.append(asst_entry)
        for tc in tcs:
            calls += 1
            fn = tc["function"]["name"]
            out = None
            try:
                args = json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]
            except Exception as e:
                args = None
                out = f"ERROR: tool arguments are not valid JSON ({e})"
            if args is not None:
                if fn == "run_python" and isinstance(args.get("code"), str):
                    out = run_script(d, args["code"])
                    scripts += 1
                elif fn == "write_module" and role == "fixer" and isinstance(args.get("source"), str) and len(args["source"]) > 200:
                    with open(os.path.join(d, mod), "w") as f:
                        f.write(args["source"])
                    os.chmod(os.path.join(d, mod), 0o644)
                    wrote += 1
                    out = f"written: {mod}, {len(args['source'].splitlines())} lines"
                elif fn == "write_module":
                    out = "ERROR: write_module needs the complete module source in `source`" if role == "fixer" else "ERROR: you are the tester; you cannot change the module"
                else:
                    out = f"ERROR: unknown tool or bad arguments for {fn}"
            left = n_calls - calls
            out += f"\n[tool calls left: {left}]" + ("" if left > 2 else " Wrap up: " + ("write your final VERDICT message next." if role == "finder" else ("make sure the corrected file is saved with write_module." if not wrote else "finish with DONE.")))
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
        note(f"{'tester' if role == 'finder' else 'fixer'}: {calls} tool calls so far")


def text_of(messages):
    parts = []
    for m in messages:
        if m.get("role") not in ("system", "user"):
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
        if c:
            parts.append(f"[{m['role']}]\n{c}")
    return "\n\n".join(parts)[-80000:]


def verified(body, auth, note):
    """The verified reply for one request: (status, response json)."""
    model = body["model"][: -len(SUFFIX)]
    req = dict(body, model=model, stream=False)
    req.pop("stream_options", None)
    effort = req.setdefault("reasoning_effort", "high")
    budget = req.setdefault("thinking_budget", DRAFT_BUDGET)
    req["max_tokens"] = max(int(req.get("max_tokens") or req.get("max_completion_tokens") or 0), int(budget) + 8000)
    req.pop("max_completion_tokens", None)
    note("drafting")
    code, j = upstream("/v1/chat/completions", req, auth)
    if code != 200:
        return code, j
    j["model"] = body["model"]
    msg = j["choices"][0]["message"]
    content = msg.get("content") or ""
    blocks = BLOCK.findall(content)
    draft = max(blocks, key=len) if blocks else ""
    if body.get("tools") or len(draft) < MIN_CODE or msg.get("tool_calls"):
        return 200, j
    spec = text_of(body.get("messages") or [])
    names = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{0,40})\.py\b", spec)
    mod = (names[-1] if names else "solution") + ".py"
    d = os.path.join(WORK, uuid.uuid4().hex[:16])
    os.makedirs(d)
    os.chmod(d, 0o755)
    with open(os.path.join(d, mod), "w") as f:
        f.write(draft)
    os.chmod(os.path.join(d, mod), 0o644)
    usage = {"prompt_tokens": (j.get("usage") or {}).get("prompt_tokens") or 0, "completion_tokens": (j.get("usage") or {}).get("completion_tokens") or 0}
    trail = []
    t0 = time.time()
    scripts_total = 0
    fixes = 0
    verdict = "round limit reached without a clean verdict"
    try:
        for rnd in range(1, ROUNDS + 1):
            src = open(os.path.join(d, mod)).read()
            u = f"THE REQUEST\n{spec}\n\nCURRENT SOURCE of {mod}\n```python\n{src}\n```\n"
            note(f"round {rnd}: tester at work")
            report, fc, _, sc, err = agent("finder", d, mod, u + "\nTest the module and give your verdict.", auth, model, effort, 7000 + rnd * 100, usage, note)
            scripts_total += sc
            head = report.strip().upper()[:60]
            clean = head.startswith("VERDICT: CLEAN") or (not head.startswith("VERDICT: BUGS") and "NO BUGS FOUND" in report.upper()[:300])
            if err:
                trail.append(f"round {rnd}: tester failed ({err[:80]})")
                verdict = "tester failed"
                break
            if clean:
                trail.append(f"round {rnd}: tester ran {sc} scripts, verdict CLEAN")
                verdict = "clean"
                break
            trail.append(f"round {rnd}: tester ran {sc} scripts, verdict BUGS")
            note(f"round {rnd}: fixer at work")
            done, xc, wrote, sc2, err = agent("fixer", d, mod, u + "\nTESTER'S REPORT\n" + (report or "(no report; review and test the module yourself)") + "\n\nFix the module.", auth, model, effort, 8000 + rnd * 100, usage, note)
            scripts_total += sc2
            if not wrote:
                bl = BLOCK.findall(done or "")
                if bl and len(max(bl, key=len)) > MIN_CODE:
                    with open(os.path.join(d, mod), "w") as f:
                        f.write(max(bl, key=len))
                    wrote = 1
            fixes += 1 if wrote else 0
            trail.append(f"round {rnd}: fixer {'saved a fix' if wrote else 'saved nothing'}{' (' + err[:80] + ')' if err else ''}, ran {sc2} scripts")
        final = open(os.path.join(d, mod)).read()
    finally:
        subprocess.run(["rm", "-rf", d], capture_output=True)
    summary = f"[verified by tester and fixer agents: {verdict}; {len(trail)} step(s), {scripts_total} test scripts run, {fixes} fix(es) applied, {round(time.time() - t0)} s]"
    if final.strip() != draft.strip():
        content = content.replace(draft, final if final.endswith("\n") else final + "\n", 1)
    msg["content"] = content + "\n\n" + summary
    msg["reasoning_content"] = ((msg.get("reasoning_content") or "") + "\n\n[verify]\n" + "\n".join(trail)).strip()
    j["usage"] = dict(j.get("usage") or {}, prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"], total_tokens=usage["prompt_tokens"] + usage["completion_tokens"])
    j["verify"] = {"verdict": verdict, "rounds": trail, "scripts": scripts_total, "fixes": fixes, "seconds": round(time.time() - t0), "module": mod}
    log("verified:", verdict, "|", "; ".join(trail))
    return 200, j


_FA_RE = re.compile(r"(?im)^\s*FINAL_ANSWER\s*[:：]\s*(.+?)\s*$")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(\{.*?\})\s*```", re.S)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_FENCE_ANY_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n.*?```", re.S)
_ARBITER_SYS = (
    "You are an impartial accuracy arbiter. You are given a user request and independent candidate "
    "answers (A, B, C, ...) from the same model. Verify their reasoning and final outputs carefully for "
    "mathematical, logical, factual, and edge-case correctness, pick the single most accurate candidate, "
    "and end your response with a single line: CHOICE: <letter>."
)
_SELF_AUDIT_SYS = (
    "You are a strict, conservative accuracy reviewer checking a draft answer against the user's request. "
    "Check carefully for concrete, indisputable bugs (e.g. modulo/division by zero, missing edge cases, "
    "off-by-one errors, inverted conditions, wrong formulas, or violated constraints). "
    "Do NOT rewrite for style, formatting, or minor preferences. "
    "If you find a concrete, indisputable bug, output ONLY the complete corrected final answer in the exact "
    "format requested by the user. Otherwise, output exactly: VERIFIED_OK"
)


def _normalize_scalar(val):
    val = val.strip().rstrip(".").strip()
    m_box = re.match(r"^\\boxed\{(.+)\}$", val)
    if m_box:
        val = m_box.group(1).strip()
    val = val.strip("$").strip().replace(",", "")
    if len(val) == 1 and val.upper() in "ABCDEFGHIJ":
        return "L:" + val.upper()
    if re.fullmatch(r"-?\d+", val):
        return "I:" + str(int(val))
    return "S:" + re.sub(r"\s+", " ", val.lower())


def _extract_vote_key(text):
    if not text or not text.strip():
        return None
    ms = _FA_RE.findall(text)
    if ms:
        return _normalize_scalar(ms[-1])
    fences = _JSON_FENCE_RE.findall(text)
    if fences:
        try:
            obj = json.loads(fences[-1])
            if isinstance(obj, dict):
                return "J:" + json.dumps(obj, sort_keys=True)
        except Exception:
            pass
    tail = "\n".join(text.strip().splitlines()[-4:])
    bx = _BOXED_RE.findall(tail)
    if bx:
        return _normalize_scalar(bx[-1])
    return None


def _extract_deepconf_vals(ch):
    """Return raw list of reasoning_content logprobs from choices[0]."""
    lp_obj = (ch or {}).get("logprobs")
    if not isinstance(lp_obj, dict):
        return []
    r_items = lp_obj.get("reasoning_content")
    if not isinstance(r_items, list) or not r_items:
        return []
    vals = []
    for it in r_items:
        if not isinstance(it, dict):
            continue
        lp = it.get("logprob")
        if isinstance(lp, (int, float)) and math.isfinite(lp) and lp <= 0.0:
            vals.append(float(lp))
    return vals


def _summarize_deepconf(vals):
    if not vals:
        return None, None, None
    n = len(vals)
    r_mean = sum(vals) / n
    tail = vals[-512:]
    r_tail512 = sum(tail) / len(tail)
    w = 128
    if n >= w:
        s = sum(vals[:w])
        wmeans = [s / w]
        for i in range(w, n):
            s += vals[i] - vals[i - w]
            wmeans.append(s / w)
        wmeans.sort()
        k = max(1, len(wmeans) // 10)
        r_bot10 = sum(wmeans[:k]) / k
    else:
        r_bot10 = r_mean
    return round(r_mean, 4), round(r_tail512, 4), round(r_bot10, 4)


def _r_conf(c):
    if c.get("r_mean") is not None and c.get("r_tail512") is not None:
        return 0.5 * (c["r_mean"] + c["r_tail512"])
    if c.get("r_mean") is not None:
        return c["r_mean"]
    return None


def _canonicalize_tool_calls(tool_calls):
    """Validate and canonicalize OpenAI tool_calls. Returns (all_valid: bool, key: str | None)."""
    if not isinstance(tool_calls, list) or not tool_calls:
        return False, None
    norm = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            return False, None
        fn = tc.get("function")
        if not isinstance(fn, dict):
            return False, None
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return False, None
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            parsed = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                return False, None
        else:
            return False, None
        norm.append((name.strip(), parsed))
    try:
        return True, "TC:" + json.dumps(norm, sort_keys=True, separators=(",", ":"))
    except Exception:
        return False, None


def _extract_answer_prob(ch, content):
    """Extract mean token probability p_ans = exp(mean(logprob)) over the final-answer span."""
    lp_obj = (ch or {}).get("logprobs")
    if not isinstance(lp_obj, dict):
        return None
    raw_items = lp_obj.get("content")
    if not isinstance(raw_items, list) or not raw_items:
        return None
    items = []
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        tok_s = it.get("token")
        if not isinstance(tok_s, str):
            continue
        lp = it.get("logprob")
        if isinstance(lp, (int, float)) and math.isfinite(lp) and lp <= 1e-3:
            lp_val = min(0.0, float(lp))
        else:
            lp_val = None
        items.append((tok_s, lp_val))
    if not items:
        return None

    joined = "".join(t for t, _ in items)
    if content and len(joined) > len(content):
        c_idx = joined.rfind(content)
        if c_idx > 0:
            pos = 0
            trimmed = []
            for t, lp in items:
                end = pos + len(t)
                if end > c_idx:
                    trimmed.append((t, lp))
                pos = end
            if trimmed:
                items = trimmed
                joined = "".join(t for t, _ in items)

    span = None
    fa_matches = list(_FA_RE.finditer(joined))
    if fa_matches:
        m = fa_matches[-1]
        s0, s1 = m.start(1), m.end(1)
        bm = _BOXED_RE.search(joined, s0, s1)
        if bm:
            s0, s1 = bm.start(1), bm.end(1)
        while s0 < s1 and joined[s0] in " \t\r\n$(":
            s0 += 1
        while s1 > s0 and joined[s1 - 1] in " \t\r\n$).":
            s1 -= 1
        if s0 < s1:
            span = (s0, s1)
    else:
        tail_start = max(0, len(joined) - 400)
        bx_matches = list(_BOXED_RE.finditer(joined, tail_start))
        if bx_matches:
            m = bx_matches[-1]
            s0, s1 = m.start(1), m.end(1)
            while s0 < s1 and joined[s0] in " \t\r\n$(":
                s0 += 1
            while s1 > s0 and joined[s1 - 1] in " \t\r\n$).":
                s1 -= 1
            if s0 < s1:
                span = (s0, s1)

    if span is not None:
        s0, s1 = span
        selected_lps = []
        pos = 0
        for t, lp in items:
            end = pos + len(t)
            if end > s0 and pos < s1 and t.strip() and lp is not None:
                selected_lps.append(lp)
            pos = end
        if not selected_lps:
            return None
    else:
        non_ws = [lp for t, lp in items if t.strip() and lp is not None]
        if not non_ws:
            return None
        selected_lps = non_ws[-16:]

    mean_lp = sum(selected_lps) / len(selected_lps)
    try:
        p = math.exp(max(-50.0, min(0.0, mean_lp)))
        return round(p, 4) if math.isfinite(p) else None
    except Exception:
        return None


def tool_consensus_5090(body, base_model, auth, note):
    """Uncertainty-Gated N=2 Tool DeepConf for 5090 (default / -consensus only).
    Fast-path N=1 on clean, confident valid tool calls; escalates +1 sample ONLY on low DeepConf,
    invalid/missing tool call, cap-hit/panic, or deep thinking (>= TOOL_CONSENSUS_RTOK).
    """
    t0 = time.time()
    caller_want_logprobs = bool(body.get("logprobs"))
    req = dict(body, model=base_model, stream=False)
    req.pop("stream_options", None)
    req, _ = _maybe_compact_proactive(req)

    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    req.pop("max_completion_tokens", None)
    explicit_tb = "thinking_budget" in req
    tool_tb = int(req["thinking_budget"]) if explicit_tb else (
        min(max_tok - TOOL_CONSENSUS_ANSWER_MAX, TOOL_THINK_BUDGET) if max_tok >= 24576 else 0
    )
    tool_choice = req.get("tool_choice")
    tools_allowed = tool_choice != "none"
    tools_required = tool_choice == "required" or isinstance(tool_choice, dict)

    def _one_tool():
        r = dict(req)
        r.pop("seed", None)
        r["logprobs"] = True
        if tool_tb > 0 and not explicit_tb:
            r["thinking_budget"] = tool_tb
            if "answer_max" not in r:
                r["answer_max"] = TOOL_CONSENSUS_ANSWER_MAX
        code, j = upstream_stream_collect("/v1/chat/completions", r, auth)
        if code in (400, 422) and "logprob" in str(j).lower() and not caller_want_logprobs:
            r.pop("logprobs", None)
            code, j = upstream_stream_collect("/v1/chat/completions", r, auth)
        if code != 200:
            return {"code": code, "j": j}
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        cont = msg.get("content") or ""
        reas = msg.get("reasoning_content") or ""
        tcs = msg.get("tool_calls") or []
        fin = ch.get("finish_reason")
        u = j.get("usage") or {}
        ptok = u.get("prompt_tokens") or 0
        ctok = u.get("completion_tokens") or 0
        cached_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        rtok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or ctok
        lp_vals = _extract_deepconf_vals(ch)
        r_mean, r_tail512, r_bot10 = _summarize_deepconf(lp_vals)
        p_ans = _extract_answer_prob(ch, cont)
        tc_valid, tc_key = _canonicalize_tool_calls(tcs)
        has_text = bool(cont.strip())
        if tc_valid:
            key = tc_key
            valid_action = True
        elif (not tcs) and has_text and (not tools_required):
            key = "TXT:" + re.sub(r"\s+", " ", cont.strip())[:500]
            valid_action = True
        else:
            key = None
            valid_action = False
        capped = (fin == "length") or (tool_tb > 0 and rtok >= tool_tb - 256)
        panic = ("[Budget reached" in reas) or ("Budget reached" in reas)
        natural = (fin in ("tool_calls", "stop")) and (not capped)
        uncertain = (
            (r_mean is not None and r_mean < CONSENSUS_DC_MEAN_THR)
            or (r_tail512 is not None and r_tail512 < CONSENSUS_DC_TAIL_THR)
        )
        return {
            "code": 200,
            "j": j,
            "ptok": ptok,
            "ctok": ctok,
            "cached_tokens": cached_tok,
            "rtok": rtok,
            "fin": fin,
            "tc_valid": tc_valid,
            "has_tcs": bool(tcs),
            "valid_action": valid_action,
            "key": key,
            "natural": natural,
            "panic": panic,
            "capped": capped,
            "uncertain": uncertain,
            "r_mean": r_mean,
            "r_tail512": r_tail512,
            "r_bot10": r_bot10,
            "p_ans": p_ans,
            "weight": 0.0,
        }

    c1 = _one_tool()
    if c1["code"] != 200:
        return c1["code"], c1["j"]
    cands = [c1]
    mode = "tool_fast_path"

    fast_ok = (
        c1["valid_action"]
        and (c1["tc_valid"] or (not tools_allowed))
        and c1["natural"]
        and (not c1["panic"])
        and (not c1["uncertain"])
        and (c1["rtok"] < TOOL_CONSENSUS_RTOK)
    )

    if not fast_ok and TOOL_CONSENSUS_N > 1:
        extra = TOOL_CONSENSUS_N - 1
        reason = (
            "invalid_tc"
            if not c1["valid_action"]
            else ("no_tc" if (tools_allowed and not c1["tc_valid"]) else ("uncertain" if c1["uncertain"] else ("deep_think" if c1["rtok"] >= TOOL_CONSENSUS_RTOK else "capped_or_panic")))
        )
        note(f"tool turn escalated ({reason}, rtok={c1['rtok']}, dc={c1['r_mean']}) -> +{extra} sample")
        if extra == 1:
            c2 = _one_tool()
            if c2["code"] == 200:
                cands.append(c2)
            else:
                log(f"tool_consensus_5090: escalated sample failed code={c2['code']} err={_err_summary(c2['j'])}")
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=extra) as ex:
                for f in [ex.submit(_one_tool) for _ in range(extra)]:
                    c = f.result()
                    if c["code"] == 200:
                        cands.append(c)
                    else:
                        log(f"tool_consensus_5090: escalated sample failed code={c['code']} err={_err_summary(c['j'])}")
        mode = f"tool_deepconf_5090:{reason}"

    clean_confs = [_r_conf(c) for c in cands if c["valid_action"] and c["natural"] and (not c["panic"]) and _r_conf(c) is not None]
    max_rc = max(clean_confs) if clean_confs else None
    for c in cands:
        if not c["valid_action"]:
            c["weight"] = 0.02
            continue
        tc_mult = 1.0 if (c["tc_valid"] or not tools_allowed) else 0.65
        if c["natural"] and (not c["panic"]):
            rc = _r_conf(c)
            dc_w = max(0.05, math.exp(CONSENSUS_DC_BETA * (rc - max_rc))) if (rc is not None and max_rc is not None) else 1.0
            ans_mod = (0.85 + 0.15 * c["p_ans"]) if c["p_ans"] is not None else 1.0
            c["weight"] = round(dc_w * ans_mod * tc_mult, 4)
        elif c["natural"] and c["panic"]:
            c["weight"] = round(0.25 * tc_mult, 4)
        else:
            c["weight"] = round(0.15 * tc_mult, 4)

    by_key = defaultdict(list)
    for idx, c in enumerate(cands):
        by_key[c["key"] if c["key"] is not None else f"INVALID:{idx}"].append(c)

    ranked = []
    for k, grp in by_key.items():
        wsum = round(sum(c["weight"] for c in grp), 4)
        v_tc = sum(1 for c in grp if c["tc_valid"])
        cln = sum(1 for c in grp if c["valid_action"] and c["natural"] and (not c["panic"]))
        best_rc = max((_r_conf(c) for c in grp if _r_conf(c) is not None), default=-1.0)
        best_c = max(
            grp,
            key=lambda c: (
                1 if c["tc_valid"] else 0,
                1 if (c["valid_action"] and c["natural"] and not c["panic"]) else 0,
                c["weight"],
                _r_conf(c) if _r_conf(c) is not None else -9.0,
                -c["rtok"],
            ),
        )
        ranked.append((wsum, v_tc, cln, best_rc, len(grp), -best_c["rtok"], k, best_c))
    ranked.sort(reverse=True)
    winner = ranked[0][7]
    win_cnt = ranked[0][4]

    out = json.loads(json.dumps(winner["j"]))
    out["model"] = body["model"]
    if not caller_want_logprobs:
        for ch in out.get("choices") or []:
            if isinstance(ch, dict):
                ch.pop("logprobs", None)
    out["usage"] = {
        "prompt_tokens": sum(c["ptok"] for c in cands),
        "completion_tokens": sum(c["ctok"] for c in cands),
        "total_tokens": sum(c["ptok"] + c["ctok"] for c in cands),
        "prompt_tokens_details": {"cached_tokens": sum(c["cached_tokens"] for c in cands)},
        "completion_tokens_details": {"reasoning_tokens": sum(c["rtok"] for c in cands)},
    }
    out["consensus_meta"] = {
        "version": "v3.4-tool",
        "mode": mode,
        "n_samples": len(cands),
        "agreement": f"{win_cnt}/{len(cands)}",
        "cached_tokens": [c["cached_tokens"] for c in cands],
        "rtoks": [c["rtok"] for c in cands],
        "r_mean": [c["r_mean"] for c in cands],
        "weights": [c["weight"] for c in cands],
        "wall_s": round(time.time() - t0, 2),
    }
    log(
        f"tool_consensus_5090: mode={mode} agree={win_cnt}/{len(cands)} n={len(cands)} "
        f"ptok={[c['ptok'] for c in cands]} cached={[c['cached_tokens'] for c in cands]} "
        f"rtoks={[c['rtok'] for c in cands]} rm={[c['r_mean'] for c in cands]} "
        f"tc={[int(c['tc_valid']) for c in cands]} {round(time.time() - t0, 1)}s"
    )
    return 200, out


def _pick_consensus_arbiter(spec, cands, auth, base_model, usage, note):
    labels = ["A", "B", "C", "D", "E"][:len(cands)]
    parts = [f"USER REQUEST\n{spec[:24000]}\n"]
    for lab, c in zip(labels, cands):
        if c.get("natural") and not c.get("panic"):
            tag = "natural"
        elif c.get("panic"):
            tag = "natural-brief"
        else:
            tag = "budget-capped"
        conf_str = f", conf={c['p_ans']:.2f}" if c.get("p_ans") is not None else ""
        cont = c.get("content") or ""
        reas = c.get("reasoning") or ""
        if len(cont) < 1500 and reas:
            body_txt = f"[Final reasoning excerpt]\n{reas[-2500:]}\n\n[Final answer]\n{cont}"
        else:
            body_txt = cont[:12000]
        parts.append(f"=== CANDIDATE {lab} ({c['tok']} tok, {tag}{conf_str}) ===\n{body_txt}\n")
    parts.append("Select the single most accurate candidate. End with: CHOICE: <letter>")
    req = {
        "model": base_model,
        "messages": [
            {"role": "system", "content": _ARBITER_SYS},
            {"role": "user", "content": "\n".join(parts)},
        ],
        "reasoning_effort": "high",
        "thinking_budget": 8000,
        "answer_max": 2048,
        "max_tokens": 10048,
        "stream": False,
    }
    note(f"running consensus arbiter ({len(cands)} candidates)")
    code, j = upstream("/v1/chat/completions", req, auth)
    if code == 200:
        u = j.get("usage") or {}
        usage["prompt_tokens"] += u.get("prompt_tokens") or 0
        usage["completion_tokens"] += u.get("completion_tokens") or 0
        usage["cached_tokens"] = usage.get("cached_tokens", 0) + ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        txt = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        m = re.findall(r"(?i)CHOICE\s*[:：]\s*([A-E])\b", txt)
        if m and m[-1].upper() in labels:
            return labels.index(m[-1].upper()), f"arbiter:{m[-1].upper()}"
    best_i = min(
        range(len(cands)),
        key=lambda i: (
            0 if (cands[i].get("natural") and not cands[i].get("panic")) else (1 if cands[i].get("natural") else 2),
            0 if cands[i]["fin"] == "stop" else 1,
            -(cands[i].get("p_ans") or 0.0),
            cands[i]["tok"],
        ),
    )
    return best_i, "arbiter_fallback"


def _self_audit_freeform(orig_messages, first, auth, base_model, usage, note):
    """Conservative single-pass self-audit formatted as a continuation turn to reuse prompt+draft KV cache."""
    draft = first.get("content") or ""
    if not draft.strip():
        return draft, False
    asst_msg = {"role": "assistant", "content": draft}
    if first.get("reasoning"):
        asst_msg["reasoning_content"] = first["reasoning"]
    audit_user = (
        f"{_SELF_AUDIT_SYS}\n\n"
        "Check your draft answer above strictly for indisputable concrete bugs. "
        "Reply with ONLY the complete corrected answer if a concrete bug exists, else reply exactly: VERIFIED_OK"
    )
    req = {
        "model": base_model,
        "messages": list(orig_messages) + [asst_msg, {"role": "user", "content": audit_user}],
        "reasoning_effort": "high",
        "thinking_budget": 4000,
        "answer_max": 2048,
        "max_tokens": 6048,
        "stream": False,
    }
    note(f"running conservative self-audit on free-form draft ({first['rtok'] or first['tok']} tok)")
    code, j = upstream("/v1/chat/completions", req, auth)
    if code != 200:
        return draft, False
    u = j.get("usage") or {}
    usage["prompt_tokens"] += u.get("prompt_tokens") or 0
    usage["completion_tokens"] += u.get("completion_tokens") or 0
    usage["cached_tokens"] = usage.get("cached_tokens", 0) + ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ch = (j.get("choices") or [{}])[0]
    if ch.get("finish_reason") != "stop":
        return draft, False
    txt = ((ch.get("message") or {}).get("content") or "").strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return draft, False

    def _is_ok_line(ln):
        cleaned = ln.strip("`*_.!:()[] \t").upper()
        return cleaned == "VERIFIED_OK" or cleaned.startswith("VERIFIED_OK ")

    if _is_ok_line(lines[0]) or _is_ok_line(lines[-1]):
        return draft, False
    if _FENCE_ANY_RE.search(draft) and not _FENCE_ANY_RE.search(txt):
        return draft, False
    if txt.strip() == draft.strip():
        return draft, False
    return txt, True


def consensus(body, auth, note):
    """Adaptive Consensus v3.3: Uncertainty-Gated N=2 Tool DeepConf + 2/2 early-stop, 2-wave cap-hit fanout, 112K escape."""
    t0 = time.time()
    base_model = body["model"][: -len(CONSENSUS_SUFFIX)] if body["model"].endswith(CONSENSUS_SUFFIX) else body["model"]
    caller_want_logprobs = bool(body.get("logprobs"))
    req = dict(body, model=base_model, stream=False)
    req.pop("stream_options", None)
    if req.get("tools"):
        if TOOL_CONSENSUS_ENABLE:
            return tool_consensus_5090(body, base_model, auth, note)
        code, j = upstream("/v1/chat/completions", req, auth)
        if code == 200:
            j["model"] = body["model"]
        return code, j
    req, _ = _maybe_compact_proactive(req)
    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    req.pop("max_completion_tokens", None)
    if max_tok <= 0:
        max_tok = 72000
        req["max_tokens"] = max_tok
    explicit_tb = "thinking_budget" in req
    deep_budget = int(req["thinking_budget"]) if explicit_tb else (min(CONSENSUS_BUDGET, max_tok - 3500) if max_tok >= 32000 else 0)
    focused_budget = deep_budget if explicit_tb else (min(CONSENSUS_FOCUSED_BUDGET, deep_budget) if deep_budget > 0 else 0)

    def _one(sb, max_tokens_override=None, is_escape=False):
        r = dict(req)
        r.pop("seed", None)
        if sb > 0:
            r["thinking_budget"] = sb
            if "answer_max" not in r:
                r["answer_max"] = CONSENSUS_ANSWER_MAX
        if max_tokens_override is not None:
            r["max_tokens"] = max(int(r.get("max_tokens") or 0), max_tokens_override)
        r["logprobs"] = True
        call_fn = upstream_stream_collect if LOOP_GUARD else upstream
        code, j = call_fn("/v1/chat/completions", r, auth)
        if code in (400, 422) and "logprob" in str(j).lower():
            r.pop("logprobs", None)
            code, j = call_fn("/v1/chat/completions", r, auth)
        if code != 200:
            return {
                "ok": False, "code": code, "j": j, "content": "", "reasoning": "",
                "tok": 999999, "rtok": 0, "atok": 0, "fin": None, "key": None,
                "ptok": 0, "ctok": 0, "cached_tok": 0, "budget": sb, "natural": False, "panic": False,
                "p_ans": None, "weight": 0.0, "escape": is_escape,
            }
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        u = j.get("usage") or {}
        cont = msg.get("content") or ""
        reas = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tok = u.get("completion_tokens") or 999999
        rtok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("reasoning_tokens") or 0
        atok = max(0, tok - rtok) if (rtok > 0 and tok < 999999) else 0
        fin = ch.get("finish_reason")
        forced_close = bool(sb) and ((rtok >= sb - 32) if rtok else (tok >= sb - 32))
        natural = (fin == "stop") and (not forced_close) and bool(cont.strip())
        warn1_at = min(int(sb * 0.60), CONSENSUS_WARN1_CAP) if sb > 0 else 0
        panic = bool(natural and sb > 0 and rtok > 0 and (rtok >= warn1_at - 100) and (atok <= 20))
        p_ans = _extract_answer_prob(ch, cont)

        if is_escape:
            if natural and not panic:
                weight = 1.5
            elif natural and panic:
                weight = 0.90
            elif fin == "stop" and cont.strip():
                weight = 0.25
            else:
                weight = 0.10
        else:
            if natural and not panic:
                weight = round(0.75 + 0.25 * p_ans, 4) if p_ans is not None else 1.0
            elif natural and panic:
                weight = 0.60
            elif fin == "stop" and cont.strip():
                weight = 0.25
            else:
                weight = 0.10

        return {
            "ok": True,
            "code": 200,
            "j": j,
            "content": cont,
            "reasoning": reas,
            "tok": tok,
            "rtok": rtok,
            "atok": atok,
            "fin": fin,
            "key": _extract_vote_key(cont),
            "ptok": u.get("prompt_tokens") or 0,
            "ctok": u.get("completion_tokens") or 0,
            "cached_tok": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            "budget": sb,
            "natural": natural,
            "panic": panic,
            "p_ans": p_ans,
            "weight": weight,
            "escape": is_escape,
        }

    fanout_stats = {"attempted": 0, "ok": 0, "failed": 0}

    def _fanout(budgets):
        if not budgets:
            return
        fanout_stats["attempted"] += len(budgets)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(budgets)) as ex:
            futs = [ex.submit(_one, sb) for sb in budgets]
            for fut in concurrent.futures.as_completed(futs):
                c = fut.result()
                if c["ok"]:
                    fanout_stats["ok"] += 1
                    usage["prompt_tokens"] += c["ptok"]
                    usage["completion_tokens"] += c["ctok"]
                    usage["cached_tokens"] += c.get("cached_tok", 0)
                    cands.append(c)
                else:
                    fanout_stats["failed"] += 1
                    log(
                        f"consensus: fanout sample failed code={c.get('code')} "
                        f"budget={c.get('budget')} err={_err_summary(c.get('j'))}"
                    )

    note("sample 1 (deep)")
    first = _one(deep_budget)
    if not first["ok"]:
        return first["code"], first["j"]

    usage = {"prompt_tokens": first["ptok"], "completion_tokens": first["ctok"], "cached_tokens": first.get("cached_tok", 0)}
    cands = [first]
    is_longctx = first["ptok"] >= CONSENSUS_LONGCTX_PROMPT
    trig = CONSENSUS_LONGCTX_TRIGGER if is_longctx else CONSENSUS_TRIGGER
    low_conf = (first["key"] is not None) and (first["p_ans"] is not None) and (first["p_ans"] < CONSENSUS_LOWCONF_PROB)
    is_hard = (trig <= 0) or (first["tok"] >= trig) or (not first["natural"]) or first["panic"] or low_conf
    early_stopped_2of2 = False
    escape_used = False
    self_audit_status = None

    if first["key"] is None:
        if not first["natural"] and CONSENSUS_N > 1:
            n_extra = max(1, CONSENSUS_MAX_N - 1)
            budgets = [focused_budget if (i % 2 == 0) else deep_budget for i in range(n_extra)]
            note(f"free-form cap-hit ({first['tok']} tok): fanning out +{len(budgets)} parallel samples")
            _fanout(budgets)
        else:
            eff_rtok = first["rtok"] if first["rtok"] > 0 else first["tok"]
            if CONSENSUS_SELF_AUDIT_RTOK > 0 and eff_rtok >= CONSENSUS_SELF_AUDIT_RTOK:
                audited_txt, changed = _self_audit_freeform(body.get("messages") or [], first, auth, base_model, usage, note)
                if changed:
                    first = dict(first)
                    first["j"] = json.loads(json.dumps(first["j"]))
                    first["j"]["choices"][0]["message"]["content"] = audited_txt
                    first["j"]["choices"][0].pop("logprobs", None)
                    first["content"] = audited_txt
                    first["p_ans"] = None
                    cands[0] = first
                    self_audit_status = "fix"
                else:
                    self_audit_status = "ok"
    elif is_hard and CONSENSUS_N > 1:
        if first["natural"] and not first["panic"] and is_longctx:
            note(f"longctx hesitation ({first['tok']} tok >= {trig}, ptok={first['ptok']}): fanning out +2 parallel -> N=3")
            _fanout([focused_budget, deep_budget])
            keyed3 = [c for c in cands if c["key"] is not None]
            uniq3 = {c["key"] for c in keyed3}
            clean3 = sum(1 for c in keyed3 if c["natural"] and not c["panic"])
            if (len(uniq3) > 1 or clean3 < 2) and CONSENSUS_MAX_N > len(cands):
                n_extra = CONSENSUS_MAX_N - len(cands)
                budgets = [deep_budget if (i % 2 == 0) else focused_budget for i in range(n_extra)]
                note(f"longctx split/unclean ({len(uniq3)} keys, {clean3} clean): escalating +{n_extra} -> N={len(cands) + n_extra}")
                _fanout(budgets)
        elif first["natural"] and not first["panic"]:
            reason = f"low_conf({first['p_ans']:.2f})" if (first["tok"] < trig and low_conf) else f"{first['tok']} tok >= {trig}"
            note(f"hard task ({reason}, ptok={first['ptok']}): probing sample 2 (focused {focused_budget})")
            probe = _one(focused_budget)
            if probe["ok"]:
                usage["prompt_tokens"] += probe["ptok"]
                usage["completion_tokens"] += probe["ctok"]
                usage["cached_tokens"] += probe.get("cached_tok", 0)
                cands.append(probe)
            if probe["ok"] and probe["natural"] and (not probe["panic"]) and probe["key"] == first["key"]:
                early_stopped_2of2 = True
                note(f"2/2 clean natural agreement ({first['key']}): early stop")
            elif CONSENSUS_MAX_N > len(cands):
                n_extra = CONSENSUS_MAX_N - len(cands)
                budgets = [deep_budget if (i % 2 == 0) else focused_budget for i in range(n_extra)]
                note(f"probe disagreed/capped: fanning out +{n_extra} parallel samples -> N={len(cands) + n_extra}")
                _fanout(budgets)
        else:
            n_extra = max(1, CONSENSUS_MAX_N - 1)
            budgets = [focused_budget if (i % 2 == 0) else deep_budget for i in range(n_extra)]
            tag0 = "panic" if first["panic"] else "cap-hit"
            note(f"{tag0} on sample 1 ({first['tok']} tok): fast 2-wave fanout +{len(budgets)} parallel -> N={1 + len(budgets)}")
            _fanout(budgets)

    if (
        len(cands) > 1
        and sum(1 for c in cands if c["natural"]) == 0
        and (not explicit_tb)
        and deep_budget > 0
        and CONSENSUS_ESCAPE_BUDGET > deep_budget
    ):
        note(f"zero natural convergence across {len(cands)} samples: firing {CONSENSUS_ESCAPE_BUDGET} deep-runway escape hatch")
        esc = _one(
            CONSENSUS_ESCAPE_BUDGET,
            max_tokens_override=CONSENSUS_ESCAPE_BUDGET + CONSENSUS_ANSWER_MAX,
            is_escape=True,
        )
        if esc["ok"]:
            usage["prompt_tokens"] += esc["ptok"]
            usage["completion_tokens"] += esc["ctok"]
            usage["cached_tokens"] += esc.get("cached_tok", 0)
            cands.append(esc)
            escape_used = True

    if fanout_stats["attempted"] > 0 and fanout_stats["ok"] == 0 and not (first.get("content") or "").strip():
        log(
            f"consensus: all {fanout_stats['attempted']} fanout samples failed and sample 1 had empty content "
            f"(fin={first.get('fin')}, tok={first.get('tok')})"
        )
        return 502, {
            "error": {
                "message": f"verify proxy: consensus fanout failed ({fanout_stats['failed']}/{fanout_stats['attempted']} streams failed)",
                "type": "fanout_failed",
            }
        }

    if len(cands) == 1:
        chosen = cands[0]
        if self_audit_status == "fix":
            mode = "self_audit_fix"
        elif self_audit_status == "ok":
            mode = "self_audit_ok"
        else:
            mode = "fast_path"
        agreement = "1/1"
    else:
        keyed = [c for c in cands if c["key"] is not None]
        if len(keyed) >= 2:
            by_key = defaultdict(list)
            for c in keyed:
                by_key[c["key"]].append(c)
            ranked = []
            for k, grp in by_key.items():
                wsum = round(sum(c["weight"] for c in grp), 4)
                clean_ncnt = sum(1 for c in grp if c["natural"] and not c["panic"])
                ncnt = sum(1 for c in grp if c["natural"])
                best_c = min(
                    grp,
                    key=lambda c: (
                        0 if (c["natural"] and not c["panic"]) else (1 if c["natural"] else 2),
                        0 if c["fin"] == "stop" else 1,
                        -(c["p_ans"] or 0.0),
                        c["tok"],
                    ),
                )
                ranked.append((wsum, clean_ncnt, ncnt, len(grp), -best_c["tok"], k, best_c))
            ranked.sort(reverse=True)
            top_w = ranked[0][0]
            top_key = ranked[0][5]
            tied = [r for r in ranked if top_w - r[0] <= 0.05]

            nat_keyed = [c for c in keyed if c["natural"]]
            total_nat_w = sum(c["weight"] for c in nat_keyed)
            top_nat_w = sum(c["weight"] for c in by_key[top_key] if c["natural"])
            weak_plurality = (
                len(cands) >= 4
                and len(nat_keyed) >= 3
                and len(ranked) >= 2
                and total_nat_w > 0
                and (top_nat_w < 0.5 * total_nat_w)
            )

            if len(tied) >= 2:
                spec = text_of(body.get("messages") or [])
                reps = [r[6] for r in tied[:4]]
                idx, amode = _pick_consensus_arbiter(spec, reps, auth, base_model, usage, note)
                chosen = reps[idx]
                mode = f"tie_{amode}"
                agreement = f"{len(by_key[chosen['key']])}/{len(cands)}(w={sum(c['weight'] for c in by_key[chosen['key']]):.2f})"
            elif weak_plurality:
                spec = text_of(body.get("messages") or [])
                reps = [r[6] for r in ranked[:4]]
                idx, amode = _pick_consensus_arbiter(spec, reps, auth, base_model, usage, note)
                chosen = reps[idx]
                mode = f"plurality_{amode}"
                agreement = f"{len(by_key[chosen['key']])}/{len(cands)}(w={sum(c['weight'] for c in by_key[chosen['key']]):.2f})"
            else:
                chosen = ranked[0][6]
                mode = "wvote_early2" if early_stopped_2of2 else ("wvote_escape" if escape_used else "wvote")
                agreement = f"{ranked[0][3]}/{len(cands)}(w={top_w:.2f})"
        else:
            spec = text_of(body.get("messages") or [])
            idx, mode = _pick_consensus_arbiter(spec, cands, auth, base_model, usage, note)
            chosen = cands[idx]
            agreement = f"arbiter/{len(cands)}"

    out = json.loads(json.dumps(chosen["j"]))
    if not caller_want_logprobs:
        for ch in out.get("choices") or []:
            if isinstance(ch, dict):
                ch.pop("logprobs", None)
    out["model"] = body["model"]
    out_usage = dict(
        out.get("usage") or {},
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        total_tokens=usage["prompt_tokens"] + usage["completion_tokens"],
    )
    ptd = dict(out_usage.get("prompt_tokens_details") or {})
    ptd["cached_tokens"] = usage.get("cached_tokens", 0)
    out_usage["prompt_tokens_details"] = ptd
    out["usage"] = out_usage
    out["consensus"] = {
        "version": "3.4",
        "n": len(cands),
        "mode": mode,
        "agreement": agreement,
        "tokens": [c["tok"] for c in cands],
        "budgets": [c["budget"] for c in cands],
        "natural": [c["natural"] for c in cands],
        "panic": [c["panic"] for c in cands],
        "p_ans": [c["p_ans"] for c in cands],
        "weights": [c["weight"] for c in cands],
        "escape_used": escape_used,
        "self_audit": self_audit_status,
        "keys": [c["key"] for c in cands],
        "seconds": round(time.time() - t0, 2),
    }
    log(
        f"consensus: mode={mode} agree={agreement} n={len(cands)} "
        f"toks={[c['tok'] for c in cands]} nat={[int(c['natural']) for c in cands]} "
        f"panic={[int(c['panic']) for c in cands]} p_ans={[c['p_ans'] for c in cands]} "
        f"keys={[c['key'] for c in cands]} {round(time.time() - t0, 1)}s"
    )
    return 200, out


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _passthrough_chat_stream(self, cur_body, hdrs, data_len):
        """Resilient SSE passthrough for /v1/chat/completions.
        Buffers initial SSE frames until the first real content/reasoning/tool_calls token arrives.
        If upstream fails (500/502/GraphNotPermitted/empty stream) BEFORE any real token is flushed,
        performs 1 clean automatic retry before returning a proper non-200 JSON error.
        """
        max_transient_retries = 1 if UPSTREAM_RETRY_ONCE else 0
        transient_retries = 0
        compact_retries = 0
        last_code = 502
        last_err = {"error": {"message": "verify proxy: upstream stream failed"}}

        while True:
            payload = json.dumps(cur_body, ensure_ascii=False).encode("utf-8")
            req_hdrs = dict(hdrs)
            req_hdrs["Content-Type"] = "application/json"
            req_hdrs["Accept"] = "text/event-stream"
            req_hdrs["Connection"] = "close"
            conn, base_path = _open_upstream_conn(3600)
            flushed = False
            try:
                conn.connect()
                conn.request("POST", base_path + self.path, body=payload, headers=req_hdrs)
                resp = conn.getresponse()
                status = resp.status
                ctype = (resp.getheader("Content-Type") or "").lower()

                if status != 200:
                    raw = resp.read()
                    conn.close()
                    if status == 400 and compact_retries < 3:
                        recovered, _ = _recover_from_400(
                            cur_body, raw.decode(errors="replace"), allow_compact=(compact_retries < 2)
                        )
                        if recovered is not None:
                            cur_body = recovered
                            compact_retries += 1
                            continue
                    try:
                        err_obj = json.loads(raw)
                    except Exception:
                        err_obj = {"error": {"message": raw[:500].decode(errors="replace")}}
                    last_code, last_err = status, err_obj
                    log(f"passthrough-sse: non-200 ({_req_meta(cur_body, data_len)}) status={status} err={_err_summary(err_obj)}")
                    if transient_retries < max_transient_retries and _is_transient_failure(status, err_obj):
                        transient_retries += 1
                        log(f"passthrough-sse: transient status={status} before first token -> retry {transient_retries}/{max_transient_retries}")
                        continue
                    self.send_json(status, err_obj)
                    self.close_connection = True
                    return

                if "text/event-stream" not in ctype:
                    raw = resp.read()
                    conn.close()
                    try:
                        parsed = json.loads(raw)
                    except Exception:
                        parsed = {"error": {"message": raw[:500].decode(errors="replace")}}
                    hollow, hreason = _is_hollow_completion(parsed)
                    if hollow:
                        last_code = 502
                        last_err = {"error": {"message": f"verify proxy: {hreason}", "type": "hollow_stream"}}
                        log(f"passthrough-sse: hollow non-SSE 200 ({_req_meta(cur_body, data_len)}) reason={hreason}")
                        if transient_retries < max_transient_retries:
                            transient_retries += 1
                            log(f"passthrough-sse: retrying after hollow non-SSE 200 ({transient_retries}/{max_transient_retries})")
                            continue
                        self.send_json(last_code, last_err)
                        self.close_connection = True
                        return
                    self.send_json(200, parsed)
                    self.close_connection = True
                    return

                buffered_raw = []
                sse_error = None
                saw_real_token = False
                finish_reason = None

                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not flushed:
                        if line.startswith("data:"):
                            p = line[5:].strip()
                            if p == "[DONE]":
                                buffered_raw.append(raw_line)
                                break
                            try:
                                ev = json.loads(p)
                            except Exception:
                                ev = None
                            if isinstance(ev, dict):
                                if isinstance(ev.get("error"), dict) or ev.get("object") == "error":
                                    sse_error = ev
                                    break
                                chs = ev.get("choices") or []
                                if chs and isinstance(chs[0], dict):
                                    if chs[0].get("finish_reason") is not None:
                                        finish_reason = chs[0]["finish_reason"]
                                    d = chs[0].get("delta") or {}
                                    if d.get("content") or d.get("reasoning_content") or d.get("reasoning") or d.get("tool_calls"):
                                        saw_real_token = True
                        buffered_raw.append(raw_line)
                        if saw_real_token:
                            self.send_response(200)
                            self.send_header("Content-Type", resp.getheader("Content-Type") or "text/event-stream")
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            for b_line in buffered_raw:
                                self.wfile.write(b_line)
                            self.wfile.flush()
                            buffered_raw.clear()
                            flushed = True
                    else:
                        self.wfile.write(raw_line)
                        self.wfile.flush()

                conn.close()
                if flushed:
                    self.close_connection = True
                    return

                if sse_error is not None:
                    if compact_retries < 3:
                        recovered, _ = _recover_from_400(
                            cur_body, json.dumps(sse_error, ensure_ascii=False), allow_compact=(compact_retries < 2)
                        )
                        if recovered is not None:
                            cur_body = recovered
                            compact_retries += 1
                            continue
                    err_status = 400
                    if isinstance(sse_error.get("error"), dict):
                        st = sse_error["error"].get("status") or sse_error["error"].get("status_code")
                        if isinstance(st, int) and 400 <= st <= 599:
                            err_status = st
                        elif _TRANSIENT_ERR_RE.search(_err_summary(sse_error, 400)):
                            err_status = 502
                    elif _TRANSIENT_ERR_RE.search(_err_summary(sse_error, 400)):
                        err_status = 502
                    last_code, last_err = err_status, sse_error
                    log(f"passthrough-sse: in-stream error before first token ({_req_meta(cur_body, data_len)}) status={err_status} err={_err_summary(sse_error)}")
                    if transient_retries < max_transient_retries and _is_transient_failure(err_status, sse_error):
                        transient_retries += 1
                        log(f"passthrough-sse: retrying after in-stream error ({transient_retries}/{max_transient_retries})")
                        continue
                    self.send_json(err_status, sse_error)
                    self.close_connection = True
                    return

                # Stream closed with zero real tokens (hollow stream)!
                last_code = 502
                last_err = {
                    "error": {
                        "message": f"verify proxy: upstream SSE stream closed with 0 tokens (hollow stream, finish_reason={finish_reason})",
                        "type": "hollow_stream",
                    }
                }
                log(f"passthrough-sse: hollow 0-token stream ({_req_meta(cur_body, data_len)}) finish_reason={finish_reason}")
                if transient_retries < max_transient_retries:
                    transient_retries += 1
                    log(f"passthrough-sse: retrying after hollow stream ({transient_retries}/{max_transient_retries})")
                    continue
                self.send_json(last_code, last_err)
                self.close_connection = True
                return
            except Exception as e:
                try:
                    conn.close()
                except Exception:
                    pass
                log(f"passthrough-sse: exception ({_req_meta(cur_body, data_len)}) flushed={flushed} err={type(e).__name__}: {e}")
                if flushed:
                    self.close_connection = True
                    return
                last_code = 502
                last_err = {"error": {"message": f"verify proxy: upstream stream failed: {e}", "type": "upstream_exception"}}
                if transient_retries < max_transient_retries:
                    transient_retries += 1
                    log(f"passthrough-sse: retrying after exception ({transient_retries}/{max_transient_retries})")
                    continue
                self.send_json(last_code, last_err)
                self.close_connection = True
                return

    def passthrough(self, data, parsed_body=None):
        hdrs = {k: v for k, v in self.headers.items() if k.lower() in ("authorization", "content-type", "accept")}
        data_len = len(data) if data else 0
        if parsed_body is not None:
            compacted, did_proactive = _maybe_compact_proactive(parsed_body)
            if did_proactive:
                parsed_body = compacted
                data = json.dumps(parsed_body, ensure_ascii=False).encode()
            if self.path.rstrip("/") == "/v1/chat/completions" and parsed_body.get("stream"):
                return self._passthrough_chat_stream(parsed_body, hdrs, data_len)
        is_chat = (self.path.rstrip("/") == "/v1/chat/completions" and parsed_body is not None)
        req = urllib.request.Request(UP + self.path, data, hdrs, method=self.command)
        err_raw = None
        cur_body = parsed_body
        r = None
        transient_retries = 0
        max_transient_retries = 1 if (is_chat and UPSTREAM_RETRY_ONCE) else 0
        compact_retries = 0
        while True:
            try:
                r = urllib.request.urlopen(req, timeout=3600)
                err_raw = None
                if is_chat:
                    raw_ok = r.read()
                    try:
                        parsed_ok = json.loads(raw_ok)
                    except Exception:
                        parsed_ok = None
                    if parsed_ok is not None:
                        hollow, hreason = _is_hollow_completion(parsed_ok)
                        if hollow:
                            log(f"passthrough: hollow 200 ({_req_meta(cur_body, data_len)}) reason={hreason}")
                            if transient_retries < max_transient_retries:
                                transient_retries += 1
                                log(f"passthrough: retrying after hollow 200 ({transient_retries}/{max_transient_retries})")
                                continue
                            self.send_json(502, {"error": {"message": f"verify proxy: {hreason}", "type": "hollow_stream"}})
                            self.close_connection = True
                            return
                    self.send_response(r.status)
                    self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(raw_ok)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw_ok)
                    self.wfile.flush()
                    self.close_connection = True
                    return
                break
            except urllib.error.HTTPError as e:
                r = e
                err_raw = e.read()
                if e.code == 400 and cur_body is not None and compact_retries < 3:
                    recovered, _ = _recover_from_400(cur_body, err_raw.decode(errors="replace"), allow_compact=(compact_retries < 2))
                    if recovered is not None:
                        cur_body = recovered
                        compact_retries += 1
                        req = urllib.request.Request(
                            UP + self.path,
                            json.dumps(cur_body, ensure_ascii=False).encode(),
                            hdrs,
                            method=self.command,
                        )
                        continue
                if is_chat:
                    try:
                        err_obj = json.loads(err_raw)
                    except Exception:
                        err_obj = {"error": {"message": err_raw[:500].decode(errors="replace")}}
                    log(f"passthrough: non-200 ({_req_meta(cur_body, data_len)}) status={e.code} err={_err_summary(err_obj)}")
                    if transient_retries < max_transient_retries and _is_transient_failure(e.code, err_obj):
                        transient_retries += 1
                        log(f"passthrough: transient status={e.code} -> retry {transient_retries}/{max_transient_retries}")
                        continue
                break
            except Exception as e:
                if is_chat:
                    log(f"passthrough: exception ({_req_meta(cur_body, data_len)}) err={type(e).__name__}: {e}")
                    if transient_retries < max_transient_retries:
                        transient_retries += 1
                        log(f"passthrough: retrying after exception ({transient_retries}/{max_transient_retries})")
                        continue
                return self.send_json(502, {"error": {"message": f"verify proxy: upstream failed: {e}"}})
        self.send_response(r.status if hasattr(r, "status") else r.code)
        self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
        self.send_header("Connection", "close")
        self.end_headers()
        if err_raw is not None:
            self.wfile.write(err_raw)
            self.wfile.flush()
        else:
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        self.close_connection = True

    def _check_auth(self):
        if not API_KEY or self.path.rstrip("/") == "/health":
            return True
        auth = (self.headers.get("Authorization") or "").strip()
        expected = f"Bearer {API_KEY}"
        if hmac.compare_digest(auth, expected):
            return True
        self.send_json(401, {"error": {"message": "Unauthorized"}})
        return False

    def do_GET(self):
        if not self._check_auth():
            return
        if self.path.rstrip("/") == "/v1/models":
            code, j = upstream("/v1/models", None, self.headers.get("Authorization"), 30)
            if code == 200 and isinstance(j.get("data"), list):
                base_list = [m for m in list(j["data"]) if isinstance(m, dict) and "id" in m]
                no_ver = self.headers.get("X-Inkling-No-Verify") == "1"
                extra = [] if no_ver else [dict(m, id=m["id"] + SUFFIX) for m in base_list]
                j["data"] += extra + [dict(m, id=m["id"] + CONSENSUS_SUFFIX) for m in base_list] + [dict(m, id=m["id"] + DIRECT_SUFFIX) for m in base_list]
            return self.send_json(code, j)
        self.passthrough(None)

    def _run_handler_resilient(self, handler, tag, body, auth, data_len, note_fn):
        """Run consensus/verify handler with structured error/hollow logging and 1x single-stream direct fallback."""
        t0 = time.time()
        try:
            code, j = handler(body, auth, note_fn)
        except Exception as e:
            code, j = 500, {"error": {"message": f"verify proxy: {type(e).__name__}: {e}", "type": "proxy_exception"}}

        if code == 200:
            hollow, hreason = _is_hollow_completion(j)
            if hollow:
                code = 502
                j = {"error": {"message": f"verify proxy: {hreason}", "type": "hollow_stream"}}

        if code != 200:
            log(f"handler error [{tag}] ({_req_meta(body, data_len)}): code={code} err={_err_summary(j)} {time.time() - t0:.1f}s")
            if UPSTREAM_RETRY_ONCE and _is_transient_failure(code, j):
                log(f"handler retry [{tag}] ({_req_meta(body, data_len)}): transient failure -> 1x single-stream direct fallback")
                try:
                    note_fn("transient upstream error -> retrying 1x single-stream direct fallback")
                except Exception:
                    pass
                r_code, r_j = _single_stream_direct_fallback(body, auth)
                r_hollow, r_hreason = (False, "") if r_code != 200 else _is_hollow_completion(r_j)
                if r_code == 200 and not r_hollow:
                    log(f"handler recovered [{tag}] ({_req_meta(body, data_len)}): 200 OK via single-stream direct fallback {time.time() - t0:.1f}s")
                    return 200, r_j
                if r_hollow:
                    r_code = 502
                    r_j = {"error": {"message": f"verify proxy: direct fallback {r_hreason}", "type": "hollow_stream"}}
                log(f"handler persistent failure [{tag}] ({_req_meta(body, data_len)}): retry failed code={r_code} err={_err_summary(r_j)} {time.time() - t0:.1f}s")
                return r_code, r_j
        return code, j

    def do_POST(self):
        if not self._check_auth():
            return
        data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if DEBUG:
            log(f"POST {self.path} len={self.headers.get('Content-Length')} te={self.headers.get('Transfer-Encoding')} expect={self.headers.get('Expect')} ua={self.headers.get('User-Agent')}")
        try:
            body = json.loads(data) if self.path.rstrip("/") == "/v1/chat/completions" else None
        except Exception:
            body = None
        mname = str((body or {}).get("model", ""))
        is_ver = mname.endswith(SUFFIX)
        is_dir = mname.endswith(DIRECT_SUFFIX)
        is_con = mname.endswith(CONSENSUS_SUFFIX)
        if not body:
            return self.passthrough(data)
        body, canon_changed = _canonicalize_request(body)
        if is_dir:
            body = dict(body, model=mname[: -len(DIRECT_SUFFIX)])
            return self.passthrough(json.dumps(body, ensure_ascii=False).encode(), body)
        if not is_ver and body.get("tools") and (not TOOL_CONSENSUS_ENABLE or not (is_con or DEFAULT_CONSENSUS)):
            if is_con:
                body = dict(body, model=mname[: -len(CONSENSUS_SUFFIX)])
                return self.passthrough(json.dumps(body, ensure_ascii=False).encode(), body)
            return self.passthrough(json.dumps(body, ensure_ascii=False).encode() if canon_changed else data, body)
        if not (is_ver or is_con or DEFAULT_CONSENSUS):
            return self.passthrough(json.dumps(body, ensure_ascii=False).encode() if canon_changed else data, body)
        if is_ver and self.headers.get("X-Inkling-No-Verify") == "1":
            return self.send_json(403, {"error": {"message": "Model not enabled on external endpoint"}})
        handler = verified if is_ver else consensus
        tag = "verify" if is_ver else "consensus"
        auth = self.headers.get("Authorization")
        log(f"request: {body.get('model')} stream={bool(body.get('stream'))} tools={len(body.get('tools') or [])} messages={len(body.get('messages') or [])} bytes={len(data)} keys={sorted(k for k in body if k not in ('messages', 'tools'))}")
        if not body.get("stream"):
            code, j = self._run_handler_resilient(handler, tag, body, auth, len(data), lambda s: None)
            return self.send_json(code, j)

        lock = threading.Lock()
        alive = [True]
        headers_sent = [False]
        pending_notes = []
        stop_tick = threading.Event()
        cid = "chatcmpl-" + uuid.uuid4().hex

        def _ensure_sse_headers_locked():
            if headers_sent[0]:
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            headers_sent[0] = True
            for raw_note in pending_notes:
                self.wfile.write(raw_note)
            pending_notes.clear()
            self.wfile.flush()

        def note_sse(s):
            raw_note = f": [{tag}] {s}\n\n".encode("utf-8")
            with lock:
                if not alive[0]:
                    return
                if headers_sent[0]:
                    try:
                        self.wfile.write(raw_note)
                        self.wfile.flush()
                    except Exception:
                        alive[0] = False
                else:
                    pending_notes.append(raw_note)

        def emit(delta=None, finish=None, raw=None, extra=None):
            with lock:
                if not alive[0]:
                    return
                try:
                    _ensure_sse_headers_locked()
                    if raw is not None:
                        self.wfile.write(raw)
                    else:
                        o = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": body["model"], "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
                        if extra:
                            o.update(extra)
                        self.wfile.write(b"data: " + json.dumps(o, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                except Exception:
                    alive[0] = False

        def tick():
            wait_s = max(0.05, SSE_EARLY_HEADERS_SEC)
            while not stop_tick.wait(wait_s):
                wait_s = 15.0
                with lock:
                    if not alive[0] or stop_tick.is_set():
                        return
                    try:
                        _ensure_sse_headers_locked()
                        self.wfile.write(b": verifying\n\n")
                        self.wfile.flush()
                    except Exception:
                        alive[0] = False
                        return

        threading.Thread(target=tick, daemon=True).start()
        code, j = self._run_handler_resilient(handler, tag, body, auth, len(data), note_sse)
        stop_tick.set()

        if code != 200:
            with lock:
                alive[0] = False
                if not headers_sent[0]:
                    self.send_json(code, j)
                else:
                    log(f"sse-handler: persistent failure after keepalive headers ({_req_meta(body, len(data))}) code={code} err={_err_summary(j)}")
                    err_payload = dict(j) if isinstance(j, dict) else {"error": {"message": str(j)}}
                    if not isinstance(err_payload.get("error"), dict):
                        err_payload = {"error": {"message": _err_summary(err_payload)}}
                    err_payload["error"] = dict(err_payload["error"], status=code)
                    try:
                        self.wfile.write(b"event: error\ndata: " + json.dumps(err_payload, ensure_ascii=False).encode("utf-8") + b"\n\n")
                        self.wfile.flush()
                    except Exception:
                        pass
            self.close_connection = True
            return

        emit({"role": "assistant"})
        m = j["choices"][0]["message"]
        rc = m.get("reasoning_content") or ""
        for i in range(0, len(rc), 400):
            emit({"reasoning_content": rc[i : i + 400]})
        c = m.get("content") or ""
        for i in range(0, len(c), 400):
            emit({"content": c[i : i + 400]})
        tcs = m.get("tool_calls") or []
        if tcs:
            tcs_delta = []
            for idx, tc in enumerate(tcs):
                fn = tc.get("function") or {}
                tcs_delta.append({
                    "index": idx,
                    "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                    "type": tc.get("type") or "function",
                    "function": {
                        "name": fn.get("name") or "",
                        "arguments": fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {}, ensure_ascii=False),
                    },
                })
            emit({"tool_calls": tcs_delta})
        emit({}, j["choices"][0].get("finish_reason") or ("tool_calls" if tcs else "stop"))
        if (body.get("stream_options") or {}).get("include_usage"):
            extra_u = {"choices": [], "usage": j.get("usage")}
            if j.get("consensus_meta") is not None:
                extra_u["consensus_meta"] = j.get("consensus_meta")
            emit(extra=extra_u)
        emit(raw=b"data: [DONE]\n\n")
        with lock:
            alive[0] = False
        self.close_connection = True


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    log(
        f"inkling-verify (v3.4) on :{PORT} -> {UP}; default_consensus={DEFAULT_CONSENSUS}; "
        f"TOOL_EN={int(TOOL_CONSENSUS_ENABLE)}, TOOL_N={TOOL_CONSENSUS_N}, TOOL_RTOK={TOOL_CONSENSUS_RTOK}, "
        f"TOOL_TB={TOOL_THINK_BUDGET}, LOOP_GUARD={int(LOOP_GUARD)}, CTX_COMPACT={int(CONTEXT_COMPACT)}@{CONTEXT_WINDOW}, "
        f"RETRY_ONCE={int(UPSTREAM_RETRY_ONCE)}; sandbox {IMAGE}; rounds {ROUNDS}"
    )
    http.server.ThreadingHTTPServer((E("BIND", "127.0.0.1"), PORT), H).serve_forever()
