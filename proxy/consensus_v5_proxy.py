#!/usr/bin/env python3
"""Standalone OpenAI-compatible Consensus v5.3 (Default-On + Agentic Tool DeepConf + Python-Verified 3-Wave DeepConf) proxy for TensorFold v6f.

- Model "<id>" (DEFAULT_CONSENSUS=1) and "<id>-consensus" run Consensus v5.3 automatically.
- Model "<id>-direct" passes through unchanged to UPSTREAM (:8889) as raw single-pass inference.
- Agentic tool-calling requests (caller supplies `tools`):
  * Requests native `v6f` logprobs + soft thinking landing (`thinking_budget`, `answer_max=8192`).
  * Fast path (N=1, ~0% overhead) on routine, clean, high-DeepConf valid tool calls (`rtok < 2500`,
    `r_mean >= -0.92`, `r_tail512 >= -1.10`).
  * Adaptive DeepConf Wave (+3 parallel -> N=4 on warm VRAM prompt cache) fires automatically on
    DeepConf uncertainty, deep reasoning turns (`rtok >= 2500`), missing/malformed tool calls, or cap-hits,
    ranking canonical tool-call clusters by Sharpened Relative DeepConf (`beta=5.0`).
- Non-tool requests (math, coding, reasoning, QA, long-context):
  * Isolated sandboxed `run_python` tool (python3 -I, stdlib+numpy+scipy+sympy+mpmath+pandas, 15s wall/12s CPU,
    2 GiB RAM, clean env with zero secrets, Jupyter-style auto-print of final expression) automatically enabled
    on short/medium reasoning requests (<40K chars).
  * Long-context prompts (>=40K chars) bypass tool injection so 32K/64K KV prompt caching stays 100% intact.
  * Wave 1 (Universal N=2 Parallel): launches [52K, 62K] simultaneously (~1.05x latency on 8-stream 96GB GPU),
    eliminating single-sample slips while early-stopping clean, confident 2/2 agreements.
  * Wave 2 (+5 Parallel -> N=7, or +3 -> N=5 on longctx): fires on disagreement, cap-hit/panic/turn-cap,
    ultra-long (>=25K), or DeepConf uncertainty (r_mean < -0.92 or r_tail512 < -1.10).
  * Sharpened Relative DeepConf + Python-Verification Weighting:
    clean natural traces weighted by exp(5.0 * (r_conf - max_r_conf)) * (0.85 + 0.15 * p_ans) * (1.35 if py_verified else 1.0),
    while panic bailouts / turn-cap cutoffs get 0.25 and budget cap-hits get 0.15.
  * Wave 3 (+8 Parallel -> N=15 DeepConf Resolution Wave): resolves contested splits without biased MCQ arbiters.
  * Clean-Natural Deep Escape Hatch (2x 112K parallel): fires when zero non-panic natural completions converged.
  * Free-form (key is None, e.g., Python coding): prefers compile-valid, Python-test-verified (`py_verified`)
    clean natural drafts ranked by DeepConf, with conservative self-audit on >=8K drafts.
"""
import ast
import concurrent.futures
import hmac
import http.server
import json
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path

E = os.environ.get
UP = E("UPSTREAM", "http://127.0.0.1:8889").rstrip("/")
BIND = E("BIND", "127.0.0.1")
PORT = int(E("PORT", "8888"))
API_KEY = E("TENSORFOLD_API_KEY", "").strip()
CONSENSUS_SUFFIX = "-consensus"
DIRECT_SUFFIX = "-direct"
DEFAULT_CONSENSUS = E("DEFAULT_CONSENSUS", "1") != "0"

TOOL_CONSENSUS_N = max(2, int(E("TOOL_CONSENSUS_N", "4")))
TOOL_CONSENSUS_RTOK = int(E("TOOL_CONSENSUS_RTOK", "2500"))
TOOL_CONSENSUS_ANSWER_MAX = int(E("TOOL_CONSENSUS_ANSWER_MAX", "8192"))

CONSENSUS_MAX_N = max(3, int(E("CONSENSUS_MAX_N", "7")))
CONSENSUS_WAVE3_EXTRA = max(0, int(E("CONSENSUS_WAVE3_EXTRA", "8")))
CONSENSUS_WAVE3_MAX_TOK = int(E("CONSENSUS_WAVE3_MAX_TOK", "40000"))
CONSENSUS_LONGCTX_PROMPT = int(E("CONSENSUS_LONGCTX_PROMPT", "24000"))
CONSENSUS_LONGCTX_CHARS = int(E("CONSENSUS_LONGCTX_CHARS", "40000"))
CONSENSUS_LONGCTX_TRIGGER = int(E("CONSENSUS_LONGCTX_TRIGGER", "2000"))
CONSENSUS_EARLY2_MAX_TOK = int(E("CONSENSUS_EARLY2_MAX_TOK", "25000"))
CONSENSUS_BUDGET = int(E("CONSENSUS_BUDGET", "62000"))
CONSENSUS_FOCUSED_BUDGET = int(E("CONSENSUS_FOCUSED_BUDGET", "52000"))
CONSENSUS_ESCAPE_BUDGET = int(E("CONSENSUS_ESCAPE_BUDGET", "112000"))
CONSENSUS_ANSWER_MAX = int(E("CONSENSUS_ANSWER_MAX", "4096"))
CONSENSUS_WARN1_CAP = int(E("CONSENSUS_WARN1_CAP", "32768"))
CONSENSUS_LOWCONF_PROB = float(E("CONSENSUS_LOWCONF_PROB", "0.72"))
CONSENSUS_DC_MEAN_THR = float(E("CONSENSUS_DC_MEAN_THR", "-0.92"))
CONSENSUS_DC_TAIL_THR = float(E("CONSENSUS_DC_TAIL_THR", "-1.10"))
CONSENSUS_DC_BETA = float(E("CONSENSUS_DC_BETA", "5.0"))
CONSENSUS_PY_BONUS = float(E("CONSENSUS_PY_BONUS", "1.35"))
CONSENSUS_PY_MAX_TURNS = max(2, int(E("CONSENSUS_PY_MAX_TURNS", "6")))
CONSENSUS_PY_TURN_BUDGET = int(E("CONSENSUS_PY_TURN_BUDGET", "24000"))
CONSENSUS_PY_TIMEOUT_S = int(E("CONSENSUS_PY_TIMEOUT_S", "15"))
CONSENSUS_SELF_AUDIT_RTOK = int(E("CONSENSUS_SELF_AUDIT_RTOK", "8000"))

_FA_RE = re.compile(r"(?im)^\s*FINAL_ANSWER\s*[:：]\s*(.+?)\s*$")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(\{.*?\})\s*```", re.S)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)

_PY_TOOL_ADDENDUM = (
    "\n\n[TOOL AVAILABLE: run_python]\n"
    "You have an isolated `run_python` tool (Python 3 with stdlib, `numpy`, `scipy`, `sympy`, `mpmath`, `pandas`; "
    "15-second timeout). Use `run_python` whenever exact numerical/scientific computation, nonlinear equation solving, "
    "combinatorics, symbolic algebra, logic-grid verification, or testing Python code against docstring examples and "
    "edge cases (empty inputs, negatives, zero, boundaries) helps. Never settle for rough or linearized approximations "
    "when Python can compute the exact numerical answer. If a script raises an error or contradicts a docstring example "
    "or derivation, inspect the output, debug your reasoning/code, and re-verify before answering. "
    "Keep tool usage concise (typically 1-4 scripts). When verified, STOP calling tools and output ONLY your clean "
    "final answer in the exact format requested by the user (for Python coding tasks, output ONLY the complete "
    "self-contained function definition and imports in a single ```python ... ``` block, with NO test harness or prints)."
)

_PY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute a self-contained Python 3 script in an isolated sandbox (stdlib, numpy, scipy, sympy, "
                "mpmath, pandas; 15s timeout, no network) and return stdout/stderr. Use for exact numerical or "
                "symbolic calculations, equation solving, combinatorics, constraint checking, and testing code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Complete Python 3 script to execute."}
                },
                "required": ["code"],
            },
        },
    }
]

_ARBITER_SYS = (
    "You are an impartial, rigorous accuracy arbiter. You are given a user request and independent "
    "candidate solutions (Candidate 1, Candidate 2, ...) from the same model. Carefully audit the "
    "mathematical, logical, code, and edge-case validity of each candidate. Pick the single most accurate "
    "candidate and end your response with a single line: CHOICE: <number>."
)

_SELF_AUDIT_SYS = (
    "You are a strict, conservative code/solution reviewer. Inspect the draft answer against the user's "
    "request for concrete, indisputable bugs (logic error, wrong edge case, syntax error, off-by-one, "
    "missing guard). If the draft is correct or you are not 100% certain of a real bug, reply with ONLY "
    "the single word: VERIFIED_OK\n"
    "ONLY if you found an indisputable concrete bug, output the complete corrected final answer in the "
    "exact format requested by the user (no meta commentary)."
)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def text_of(messages):
    parts = []
    for m in messages or []:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(f"[{m.get('role', 'user')}]\n{c}")
        elif isinstance(c, list):
            txts = [x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text"]
            if txts:
                parts.append(f"[{m.get('role', 'user')}]\n" + "\n".join(txts))
    return "\n\n".join(parts)


def _auto_print_last_expr(code: str) -> str:
    """Jupyter-style convenience: if the last statement is a bare expression, print its repr when stdout is empty."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    last = tree.body[-1]
    if isinstance(last.value, ast.Call) and isinstance(last.value.func, ast.Name) and last.value.func.id == "print":
        return code
    lines = code.splitlines()
    start = last.lineno - 1
    end = getattr(last, "end_lineno", last.lineno)
    expr_src = "\n".join(lines[start:end])
    if expr_src.strip():
        wrapped = f"__ink_res = ({expr_src.strip()})\nif __ink_res is not None:\n    print(repr(__ink_res))"
        return "\n".join(lines[:start] + [wrapped] + lines[end:])
    return code


def exec_python_sandbox(code: str, timeout_s: int = CONSENSUS_PY_TIMEOUT_S):
    """Execute Python 3 in an isolated temp dir with CPU/RAM caps and clean env. Returns (ok: bool, output: str)."""
    def _limits():
        cpu = max(5, timeout_s - 2)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        try:
            resource.setrlimit(resource.RLIMIT_AS, (2048 * 1024 * 1024, 2048 * 1024 * 1024))
        except Exception:
            pass

    wrapped = _auto_print_last_expr(code)
    with tempfile.TemporaryDirectory(prefix="ink_py_") as tmp:
        script = Path(tmp) / "script.py"
        script.write_text(wrapped, encoding="utf-8")
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": tmp,
            "TMPDIR": tmp,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=tmp,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_limits,
            )
            ok = proc.returncode == 0
            out = ""
            if proc.stdout:
                out += proc.stdout
            if proc.stderr:
                out += ("\n[stderr]\n" if out else "[stderr]\n") + proc.stderr
            if not out.strip():
                out = f"(no output, exit_code={proc.returncode})"
            elif proc.returncode != 0:
                out += f"\n(exit_code={proc.returncode})"
        except subprocess.TimeoutExpired as e:
            ok = False
            out = f"TIMEOUT after {timeout_s}s"
            if e.stdout:
                out += "\n" + (e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else e.stdout)
        except Exception as e:
            ok = False
            out = f"SANDBOX_ERROR: {type(e).__name__}: {e}"
    if len(out) > 4000:
        out = out[:3600] + "\n...[truncated]...\n" + out[-350:]
    return ok, out


def _code_compiles(text: str) -> bool:
    blocks = _CODE_FENCE_RE.findall(text or "")
    if not blocks:
        return True
    try:
        compile(blocks[-1], "<candidate>", "exec")
        return True
    except SyntaxError:
        return False


_CTX_MAX_REPLY_RE = re.compile(r"request at most (\d+) reply tokens", re.I)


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


def upstream(path, body, auth, timeout=3600):
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    hdrs = {"Authorization": auth or ""}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(UP + path, data, hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        raw = e.read()
        if e.code == 400 and body is not None:
            clamped = _clamp_reply_tokens_from_400(body, raw.decode(errors="replace"))
            if clamped is not None:
                req2 = urllib.request.Request(UP + path, json.dumps(clamped, ensure_ascii=False).encode(), hdrs)
                try:
                    with urllib.request.urlopen(req2, timeout=timeout) as r2:
                        return r2.status, json.load(r2)
                except urllib.error.HTTPError as e2:
                    raw = e2.read()
                    e = e2
                except Exception as e2:
                    return 502, {"error": {"message": f"consensus proxy: upstream retry failed: {e2}"}}
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": {"message": raw[:500].decode(errors="replace")}}
    except Exception as e:
        return 502, {"error": {"message": f"consensus proxy: upstream failed: {e}"}}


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
    lp_obj = ch.get("logprobs")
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


def _extract_answer_prob(ch, content):
    """Extract mean probability over the final answer span from choices[0].logprobs.content."""
    lp_obj = ch.get("logprobs")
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
        lp_val = float(lp) if (isinstance(lp, (int, float)) and math.isfinite(lp) and lp <= 0.0) else None
        items.append((tok_s, lp_val))
    if not items:
        return None

    joined = "".join(t for t, _ in items)
    if content and len(joined) > len(content):
        idx = joined.rfind(content)
        if idx > 0:
            pos = 0
            trimmed = []
            for tok_s, lp_val in items:
                end = pos + len(tok_s)
                if end > idx:
                    trimmed.append((tok_s, lp_val))
                pos = end
            if trimmed:
                items = trimmed
                joined = "".join(t for t, _ in items)

    span = None
    fa_matches = list(_FA_RE.finditer(joined))
    if fa_matches:
        m = fa_matches[-1]
        s0, e0 = m.start(1), m.end(1)
        g1 = m.group(1)
        bm = _BOXED_RE.search(g1)
        if bm:
            s0, e0 = s0 + bm.start(1), s0 + bm.end(1)
        sub = joined[s0:e0]
        while sub and sub[0] in " \t\r\n$(":
            s0 += 1
            sub = sub[1:]
        while sub and sub[-1] in " \t\r\n$.)":
            e0 -= 1
            sub = sub[:-1]
        if e0 > s0:
            span = (s0, e0)
    else:
        bx_matches = list(_BOXED_RE.finditer(joined))
        if bx_matches:
            m = bx_matches[-1]
            span = (m.start(1), m.end(1))

    if span is not None:
        s0, e0 = span
        pos = 0
        sel = []
        for tok_s, lp_val in items:
            end = pos + len(tok_s)
            if end > s0 and pos < e0 and tok_s.strip():
                if lp_val is not None:
                    sel.append(lp_val)
            pos = end
        if not sel:
            return None
        return round(math.exp(sum(sel) / len(sel)), 4)

    non_ws = [lp for t, lp in items if t.strip() and lp is not None]
    if not non_ws:
        return None
    tail = non_ws[-16:]
    return round(math.exp(sum(tail) / len(tail)), 4)


def _r_conf(c):
    if c.get("r_mean") is not None and c.get("r_tail512") is not None:
        return 0.5 * (c["r_mean"] + c["r_tail512"])
    if c.get("r_mean") is not None:
        return c["r_mean"]
    return None


def _is_clean(c):
    return bool(c["natural"] and (not c["panic"]) and (not c["hit_turn_cap"]))


def _score_candidates_deepconf(cands):
    """Assign Sharpened Relative DeepConf + Python-Verification weights across the candidate pool."""
    clean_confs = [_r_conf(c) for c in cands if _is_clean(c) and _r_conf(c) is not None]
    max_rc = max(clean_confs) if clean_confs else None
    for c in cands:
        py_mult = CONSENSUS_PY_BONUS if c["py_verified"] else 1.0
        if c["escape"]:
            if _is_clean(c):
                c["weight"] = round(1.80 * py_mult, 4)
            elif c["natural"] and (c["panic"] or c["hit_turn_cap"]):
                c["weight"] = 0.25
            elif c["fin"] == "stop" and (c["content"] or "").strip():
                c["weight"] = 0.20
            else:
                c["weight"] = 0.10
        elif _is_clean(c):
            rc = _r_conf(c)
            if rc is not None and max_rc is not None:
                dc_w = max(0.05, math.exp(CONSENSUS_DC_BETA * (rc - max_rc)))
            else:
                dc_w = 1.0
            ans_mod = (0.85 + 0.15 * c["p_ans"]) if c["p_ans"] is not None else 1.0
            c["weight"] = round(dc_w * ans_mod * py_mult, 4)
        elif c["natural"] and (c["panic"] or c["hit_turn_cap"]):
            c["weight"] = 0.25
        elif c["fin"] == "stop" and (c["content"] or "").strip():
            c["weight"] = 0.15
        else:
            c["weight"] = 0.08


def _rank_keyed(cands):
    """Compute DeepConf + Python-verification weighted ranking over keyed candidates."""
    _score_candidates_deepconf(cands)
    keyed = [c for c in cands if c["key"] is not None]
    by_key = defaultdict(list)
    for c in keyed:
        by_key[c["key"]].append(c)
    ranked = []
    for k, grp in by_key.items():
        wsum = round(sum(c["weight"] for c in grp), 4)
        nat_w = round(sum(c["weight"] for c in grp if _is_clean(c)), 4)
        ncnt = sum(1 for c in grp if _is_clean(c))
        best_rmean = max((c["r_mean"] for c in grp if c["r_mean"] is not None), default=-0.5)
        best_c = max(grp, key=lambda c: (1 if _is_clean(c) else 0, 1 if c["py_verified"] else 0, c["weight"], -c["tok"]))
        ranked.append((wsum, nat_w, ncnt, best_rmean, len(grp), -best_c["tok"], k, best_c))
    ranked.sort(reverse=True)
    return keyed, by_key, ranked


def _pick_freeform_arbiter(spec, cands, auth, base_model, usage, note):
    """Numeric-labeled arbiter for unkeyed free-form fallbacks."""
    parts = [f"USER REQUEST\n{spec[:24000]}\n"]
    for i, c in enumerate(cands, 1):
        tag = "py-verified" if c["py_verified"] else ("natural" if _is_clean(c) else "budget-capped")
        dc_str = f", trace_conf={c['r_mean']:.2f}" if c.get("r_mean") is not None else ""
        cont = (c.get("content") or "")[:12000]
        parts.append(f"=== CANDIDATE {i} ({c['tok']} tok, {tag}{dc_str}) ===\n{cont}\n")
    parts.append(f"Audit all candidates and select the single most accurate one. End with: CHOICE: <1..{len(cands)}>")
    req = {
        "model": base_model,
        "messages": [
            {"role": "system", "content": _ARBITER_SYS},
            {"role": "user", "content": "\n".join(parts)},
        ],
        "reasoning_effort": "high",
        "thinking_budget": 10000,
        "answer_max": 2048,
        "max_tokens": 12288,
        "stream": False,
    }
    note(f"running numeric free-form arbiter ({len(cands)} candidates)")
    code, j = upstream("/v1/chat/completions", req, auth)
    if code == 200:
        u = j.get("usage") or {}
        usage["prompt_tokens"] += u.get("prompt_tokens") or 0
        usage["completion_tokens"] += u.get("completion_tokens") or 0
        usage["cached_tokens"] = usage.get("cached_tokens", 0) + int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        txt = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        m = re.findall(r"(?i)CHOICE\s*[:：]\s*\*?\*?(?:CANDIDATE\s*)?(\d+)\b", txt)
        if m:
            num = int(m[-1])
            if 1 <= num <= len(cands):
                return num - 1, f"arbiter:{num}"
    _score_candidates_deepconf(cands)
    best_i = max(range(len(cands)), key=lambda i: (1 if cands[i]["py_verified"] else 0, cands[i]["weight"], -cands[i]["tok"]))
    return best_i, "arbiter_fallback"


def _self_audit_freeform(orig_messages, first, auth, base_model, usage, note):
    orig = first["content"] or ""
    had_fence = bool(_CODE_FENCE_RE.search(orig))
    prefix_msgs = list(first.get("audit_prefix_msgs") or orig_messages or [])
    asst_msg = {"role": "assistant", "content": orig}
    if first.get("reasoning"):
        asst_msg["reasoning_content"] = first["reasoning"]
    audit_msgs = prefix_msgs + [
        asst_msg,
        {
            "role": "user",
            "content": (
                _SELF_AUDIT_SYS
                + "\n\nInspect your draft answer above against the user's request. "
                "Reply ONLY `VERIFIED_OK` unless you found an indisputable concrete bug."
            ),
        },
    ]
    req = {
        "model": base_model,
        "messages": audit_msgs,
        "reasoning_effort": "high",
        "thinking_budget": 4000,
        "answer_max": 2048,
        "max_tokens": 6200,
        "stream": False,
    }
    if first.get("used_py_tools"):
        req["tools"] = _PY_TOOLS
        req["tool_choice"] = "none"
    note("running conservative continuation self-audit")
    code, j = upstream("/v1/chat/completions", req, auth)
    if code != 200:
        return orig, False
    u = j.get("usage") or {}
    usage["prompt_tokens"] += u.get("prompt_tokens") or 0
    usage["completion_tokens"] += u.get("completion_tokens") or 0
    usage["cached_tokens"] = usage.get("cached_tokens", 0) + int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    txt = (((j.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    if not txt:
        return orig, False
    non_empty = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not non_empty:
        return orig, False
    norm_first = re.sub(r"^[`*_#\s]+|[`*_.,!?:;\s]+$", "", non_empty[0]).upper()
    norm_last = re.sub(r"^[`*_#\s]+|[`*_.,!?:;\s]+$", "", non_empty[-1]).upper()
    if norm_first == "VERIFIED_OK" or norm_last == "VERIFIED_OK":
        return orig, False
    if had_fence and not _CODE_FENCE_RE.search(txt):
        return orig, False
    if len(txt) < max(20, len(orig) // 4):
        return orig, False
    return txt, True


def _inject_py_system(messages):
    """Clone messages and append concise run_python guidance to system prompt."""
    out = json.loads(json.dumps(messages or []))
    for m in out:
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            m["content"] = m["content"] + _PY_TOOL_ADDENDUM
            return out
    out.insert(0, {"role": "system", "content": _PY_TOOL_ADDENDUM.strip()})
    return out


def _resolve_model(mname: str):
    """Return (upstream_base_model, use_consensus: bool) for an incoming model id."""
    if mname.endswith(DIRECT_SUFFIX):
        return mname[: -len(DIRECT_SUFFIX)], False
    if mname.endswith(CONSENSUS_SUFFIX):
        return mname[: -len(CONSENSUS_SUFFIX)], True
    return mname, DEFAULT_CONSENSUS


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


def tool_consensus(body, base_model, auth, note):
    """DeepConf-gated Adaptive Consensus for agentic tool-calling requests (caller supplies `tools`)."""
    t0 = time.time()
    caller_want_logprobs = bool(body.get("logprobs"))
    req = dict(body, model=base_model, stream=False)
    req.pop("stream_options", None)

    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    req.pop("max_completion_tokens", None)
    explicit_tb = "thinking_budget" in req
    tool_tb = int(req["thinking_budget"]) if explicit_tb else (
        min(max_tok - TOOL_CONSENSUS_ANSWER_MAX, 24576) if max_tok >= 24576 else 0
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
        code, j = upstream("/v1/chat/completions", r, auth)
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
        note(f"tool turn escalated ({reason}, rtok={c1['rtok']}, dc={c1['r_mean']}) -> +{extra} parallel")
        with concurrent.futures.ThreadPoolExecutor(max_workers=extra) as ex:
            futs = [ex.submit(_one_tool) for _ in range(extra)]
            for f in futs:
                c = f.result()
                if c["code"] == 200:
                    cands.append(c)
        mode = f"tool_deepconf:{reason}"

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
            ch.pop("logprobs", None)
    out["usage"] = {
        "prompt_tokens": sum(c["ptok"] for c in cands),
        "completion_tokens": sum(c["ctok"] for c in cands),
        "total_tokens": sum(c["ptok"] + c["ctok"] for c in cands),
        "prompt_tokens_details": {"cached_tokens": sum(c["cached_tokens"] for c in cands)},
        "completion_tokens_details": {"reasoning_tokens": sum(c["rtok"] for c in cands)},
    }
    out["consensus_meta"] = {
        "version": "v5.4-tool",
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
        f"tool_consensus: mode={mode} agree={win_cnt}/{len(cands)} n={len(cands)} "
        f"ptok={[c['ptok'] for c in cands]} cached={[c['cached_tokens'] for c in cands]} "
        f"rtoks={[c['rtok'] for c in cands]} rm={[c['r_mean'] for c in cands]} "
        f"tc={[int(c['tc_valid']) for c in cands]} {round(time.time() - t0, 1)}s"
    )
    return 200, out


def consensus(body, auth, note):
    """Adaptive Consensus v5.3: Default-On Agentic Tool DeepConf + Python-Verified 3-Wave DeepConf."""
    t0 = time.time()
    base_model, _ = _resolve_model(str(body.get("model", "")))
    caller_want_logprobs = bool(body.get("logprobs"))
    req = dict(body, model=base_model, stream=False)
    req.pop("stream_options", None)
    if req.get("tools"):
        return tool_consensus(body, base_model, auth, note)

    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    req.pop("max_completion_tokens", None)
    if max_tok <= 0:
        max_tok = 72000
        req["max_tokens"] = max_tok

    explicit_tb = "thinking_budget" in req
    deep_budget = int(req["thinking_budget"]) if explicit_tb else (min(CONSENSUS_BUDGET, max_tok - 3500) if max_tok >= 32000 else 0)
    focused_budget = deep_budget if explicit_tb else (min(CONSENSUS_FOCUSED_BUDGET, deep_budget) if deep_budget > 0 else 0)

    # Detect long-context upfront by character length so we NEVER break 32K/64K KV prompt caching with tool turns
    raw_prompt_chars = len(text_of(req.get("messages") or []))
    enable_py = raw_prompt_chars < CONSENSUS_LONGCTX_CHARS

    def _one(sb, max_tokens_override=None, is_escape=False, use_py=False):
        msgs = _inject_py_system(req.get("messages")) if use_py else json.loads(json.dumps(req.get("messages") or []))
        max_turns = CONSENSUS_PY_MAX_TURNS if use_py else 1
        tot_ptok = 0
        tot_ctok = 0
        tot_cached = 0
        tot_rtok = 0
        n_tools = 0
        n_tools_ok = 0
        last_tool_ok = False
        hit_turn_cap = False
        all_lp_vals = []
        last_j = None
        last_code = 502
        last_ch = {}
        last_cont = ""
        last_reas = ""
        last_fin = None
        last_turn_rtok = 0
        last_turn_ctok = 0

        for turn in range(1, max_turns + 1):
            r = dict(req)
            r.pop("seed", None)
            r["messages"] = msgs
            turn_sb = min(sb, CONSENSUS_PY_TURN_BUDGET) if (use_py and turn >= 2 and sb > 0) else sb
            if max_tokens_override is not None:
                r["max_tokens"] = max_tokens_override
            elif use_py and turn >= 2 and turn_sb > 0:
                r["max_tokens"] = max(turn_sb + CONSENSUS_ANSWER_MAX, 20480)
            if turn_sb > 0:
                r["thinking_budget"] = turn_sb
                if "answer_max" not in r:
                    r["answer_max"] = CONSENSUS_ANSWER_MAX
            if use_py:
                r["tools"] = _PY_TOOLS
                if turn == max_turns:
                    r["tool_choice"] = "none"
                    hit_turn_cap = True
                    msgs.append({
                        "role": "user",
                        "content": (
                            "No more tool calls remain. Output ONLY your clean final answer now in the exact "
                            "format originally requested (for Python coding tasks, ONLY the function and imports "
                            "inside a single ```python ... ``` block, no tests)."
                        ),
                    })
                    r["messages"] = msgs
            else:
                r.pop("tools", None)

            r["logprobs"] = True
            code, j = upstream("/v1/chat/completions", r, auth)
            if code in (400, 422) and not caller_want_logprobs:
                r.pop("logprobs", None)
                code, j = upstream("/v1/chat/completions", r, auth)
            last_code, last_j = code, j
            if code != 200:
                return {
                    "ok": False, "code": code, "j": j, "content": "", "reasoning": "",
                    "tok": 999999, "rtok": 0, "atok": 0, "fin": None, "key": None,
                    "ptok": tot_ptok, "ctok": tot_ctok, "cached_tokens": tot_cached, "budget": sb, "natural": False,
                    "panic": False, "hit_turn_cap": hit_turn_cap, "p_ans": None,
                    "r_mean": None, "r_tail512": None, "r_bot10": None, "uncertain": False,
                    "n_tools": n_tools, "n_tools_ok": n_tools_ok, "py_verified": False,
                    "weight": 0.0, "escape": is_escape, "turns": turn,
                    "audit_prefix_msgs": msgs, "used_py_tools": bool(use_py),
                }

            ch = (j.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            u = j.get("usage") or {}
            t_ptok = u.get("prompt_tokens") or 0
            t_ctok = u.get("completion_tokens") or 0
            t_cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            t_rtok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("reasoning_tokens") or 0
            if turn == 1:
                tot_ptok = t_ptok
            else:
                tot_ptok += t_ptok
            tot_ctok += t_ctok
            tot_cached += t_cached
            tot_rtok += t_rtok
            last_turn_ctok = t_ctok
            last_turn_rtok = t_rtok
            all_lp_vals.extend(_extract_deepconf_vals(ch))

            last_ch = ch
            last_cont = msg.get("content") or ""
            last_reas = msg.get("reasoning_content") or msg.get("reasoning") or ""
            last_fin = ch.get("finish_reason")

            tcs = msg.get("tool_calls") or []
            if use_py and tcs and turn < max_turns:
                asst_msg = {"role": "assistant", "tool_calls": tcs}
                if last_cont:
                    asst_msg["content"] = last_cont
                if last_reas:
                    asst_msg["reasoning_content"] = last_reas
                msgs.append(asst_msg)
                for idx, tc in enumerate(tcs):
                    n_tools += 1
                    tc_id = tc.get("id") or f"call_{turn}_{idx}"
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name", "")
                    raw_args = fn.get("arguments", "")
                    if fn_name == "run_python":
                        try:
                            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            py_code = parsed.get("code", "") if isinstance(parsed, dict) else ""
                        except Exception as e:
                            ok_py, tool_out = False, f"JSON_PARSE_ERROR: {e}"
                        else:
                            if py_code.strip():
                                ok_py, tool_out = exec_python_sandbox(py_code)
                            else:
                                ok_py, tool_out = False, "ERROR: empty code"
                    else:
                        ok_py, tool_out = False, f"ERROR: unknown tool {fn_name!r}"
                    if ok_py:
                        n_tools_ok += 1
                    last_tool_ok = ok_py
                    msgs.append({"role": "tool", "tool_call_id": tc_id, "content": tool_out})
                continue
            break

        tok = tot_ctok or 999999
        eff_sb = min(sb, CONSENSUS_PY_TURN_BUDGET) if (use_py and turn >= 2 and sb > 0) else sb
        atok = max(0, last_turn_ctok - last_turn_rtok) if (last_turn_rtok and last_turn_ctok) else last_turn_ctok
        forced_close = bool(eff_sb) and ((last_turn_rtok >= eff_sb - 32) if last_turn_rtok else (last_turn_ctok >= eff_sb - 32))
        natural = (last_fin == "stop") and (not forced_close) and bool(last_cont.strip())
        warn1_at = min(int(eff_sb * 0.60), CONSENSUS_WARN1_CAP) if eff_sb > 0 else 0
        panic = bool(natural and eff_sb > 0 and last_turn_rtok > 0 and (last_turn_rtok >= warn1_at - 100) and (atok <= 20))
        p_ans = _extract_answer_prob(last_ch, last_cont)
        r_mean, r_tail512, r_bot10 = _summarize_deepconf(all_lp_vals)
        uncertain = bool(
            (r_mean is not None and r_mean < CONSENSUS_DC_MEAN_THR)
            or (r_tail512 is not None and r_tail512 < CONSENSUS_DC_TAIL_THR)
        )
        py_verified = bool(use_py and n_tools_ok >= 1 and last_tool_ok and (not hit_turn_cap) and natural)
        return {
            "ok": True, "code": 200, "j": last_j, "content": last_cont, "reasoning": last_reas,
            "tok": tok, "rtok": tot_rtok, "atok": atok, "fin": last_fin,
            "key": _extract_vote_key(last_cont), "ptok": tot_ptok, "ctok": tot_ctok,
            "cached_tokens": tot_cached,
            "budget": sb, "natural": natural, "panic": panic, "hit_turn_cap": hit_turn_cap,
            "p_ans": p_ans, "r_mean": r_mean, "r_tail512": r_tail512, "r_bot10": r_bot10,
            "uncertain": uncertain, "n_tools": n_tools, "n_tools_ok": n_tools_ok,
            "py_verified": py_verified, "weight": 0.0, "escape": is_escape, "turns": turn,
            "audit_prefix_msgs": msgs, "used_py_tools": bool(use_py),
        }

    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    cands = []

    def _fanout(budgets, max_tokens_override=None, is_escape=False, use_py=False):
        if not budgets:
            return []
        out_list = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(budgets)) as ex:
            futs = [ex.submit(_one, sb, max_tokens_override, is_escape, use_py) for sb in budgets]
            for fut in concurrent.futures.as_completed(futs):
                c = fut.result()
                out_list.append(c)
                if c["ok"]:
                    usage["prompt_tokens"] += c["ptok"]
                    usage["completion_tokens"] += c["ctok"]
                    usage["cached_tokens"] += c.get("cached_tokens", 0)
                    cands.append(c)
        return out_list

    # Wave 1: Universal N=2 parallel (Python-verified on short/medium; pure closed-book on longctx)
    note(f"wave 1: 2x parallel ({'py-verified' if enable_py else 'closed-book longctx'})")
    w1 = _fanout([focused_budget, deep_budget], use_py=enable_py)
    if not cands:
        err_c = w1[0]
        return err_c["code"], err_c["j"]

    is_longctx = (not enable_py) or (max(c["ptok"] for c in cands) >= CONSENSUS_LONGCTX_PROMPT)
    early_stopped_w1 = False
    wave3_used = False
    escape_used = False
    self_audit_status = None

    keyed_w1 = [c for c in cands if c["key"] is not None]
    if not keyed_w1:
        # Free-form (e.g., Python coding): require compile-valid + prefer py-verified clean natural drafts
        valid_clean = [c for c in cands if _is_clean(c) and _code_compiles(c["content"])]
        any_extreme = any(c["r_mean"] is not None and c["r_mean"] < -1.05 for c in cands)
        if ((not valid_clean) or any_extreme) and CONSENSUS_MAX_N > len(cands):
            n_extra = min(3, CONSENSUS_MAX_N - len(cands))
            note(f"free-form retry/verify: +{n_extra} parallel")
            _fanout([focused_budget if (i % 2 == 0) else deep_budget for i in range(n_extra)], use_py=enable_py)
        _score_candidates_deepconf(cands)
        best_ff = max(
            cands,
            key=lambda c: (
                1 if _code_compiles(c["content"]) else 0,
                1 if _is_clean(c) else 0,
                _r_conf(c) if _r_conf(c) is not None else -9.0,
                1 if c["py_verified"] else 0,
                -c["tok"],
            ),
        )
        eff_rtok = best_ff["rtok"] if best_ff["rtok"] > 0 else best_ff["tok"]
        if (not best_ff["py_verified"]) and CONSENSUS_SELF_AUDIT_RTOK > 0 and eff_rtok >= CONSENSUS_SELF_AUDIT_RTOK:
            audited_txt, changed = _self_audit_freeform(body.get("messages") or [], best_ff, auth, base_model, usage, note)
            if changed and _code_compiles(audited_txt):
                best_ff = dict(best_ff)
                best_ff["j"] = json.loads(json.dumps(best_ff["j"]))
                best_ff["j"]["choices"][0]["message"]["content"] = audited_txt
                best_ff["j"]["choices"][0].pop("logprobs", None)
                best_ff["content"] = audited_txt
                best_ff["p_ans"] = None
                self_audit_status = "fix"
            else:
                self_audit_status = "ok"
        chosen = best_ff
        mode = f"ff_py_verified" if best_ff["py_verified"] else (f"self_audit_{self_audit_status}" if self_audit_status else "wave1_ff")
        agreement = f"{sum(1 for c in cands if c['py_verified'])}/{len(cands)}py"
    else:
        # Keyed task (math / MCQ / JSON / long-ctx)
        both_clean = (len(cands) >= 2) and all(_is_clean(c) for c in cands)
        both_agree = (len(keyed_w1) == len(cands)) and (len({c["key"] for c in keyed_w1}) == 1)
        any_uncertain = any(c["uncertain"] for c in cands)
        any_low_p = any((c["p_ans"] is not None and c["p_ans"] < CONSENSUS_LOWCONF_PROB) for c in cands)
        max_w1_tok = max(c["tok"] for c in cands)
        longctx_hesitated = is_longctx and (max_w1_tok >= CONSENSUS_LONGCTX_TRIGGER)

        # If BOTH Wave-1 trajectories are clean, Python-verified, confident, and agree, trust them up to 35K tok!
        both_py = all(c["py_verified"] for c in cands)
        early_tok_cap = 35000 if both_py else CONSENSUS_EARLY2_MAX_TOK
        if both_clean and both_agree and (not any_uncertain) and (not any_low_p) and (not longctx_hesitated) and (max_w1_tok < early_tok_cap):
            early_stopped_w1 = True
            note(f"wave 1 clean 2/2 agreement ({keyed_w1[0]['key']}, py={both_py}): early stop")
        elif CONSENSUS_MAX_N > len(cands):
            target_n = min(5, CONSENSUS_MAX_N) if is_longctx else CONSENSUS_MAX_N
            n_extra = max(0, target_n - len(cands))
            if n_extra > 0:
                budgets = [focused_budget if (i % 2 == 0) else deep_budget for i in range(n_extra)]
                reason = "disagree" if not both_agree else ("uncertain" if any_uncertain else ("longctx" if longctx_hesitated else ("ultra-long" if both_clean else "cap-hit")))
                note(f"wave 2 ({reason}): +{n_extra} parallel -> N={len(cands) + n_extra}")
                _fanout(budgets, use_py=enable_py)

        # Clean-Natural Deep Escape Hatch (2x 112K single-turn closed-book parallel whenever zero clean natural samples converged)
        clean_nat_cnt = sum(1 for c in cands if _is_clean(c))
        if (
            len(cands) > 1
            and clean_nat_cnt == 0
            and (not explicit_tb)
            and deep_budget > 0
            and CONSENSUS_ESCAPE_BUDGET > deep_budget
        ):
            note(f"zero clean natural convergence across {len(cands)} samples: firing 2x {CONSENSUS_ESCAPE_BUDGET} escape hatch")
            _fanout(
                [CONSENSUS_ESCAPE_BUDGET, CONSENSUS_ESCAPE_BUDGET],
                max_tokens_override=CONSENSUS_ESCAPE_BUDGET + CONSENSUS_ANSWER_MAX,
                is_escape=True,
                use_py=False,
            )
            escape_used = True

        # Wave 3 (+8 parallel -> N=15 DeepConf Resolution Wave on contested zero-tool splits)
        used_any_py = any(c["n_tools"] > 0 for c in cands)
        if CONSENSUS_WAVE3_EXTRA > 0 and not escape_used and not early_stopped_w1 and not is_longctx and not used_any_py:
            _, _, ranked_w2 = _rank_keyed(cands)
            if len(ranked_w2) >= 2:
                top_w, top_nat_w, _, top_rmean = ranked_w2[0][0], ranked_w2[0][1], ranked_w2[0][2], ranked_w2[0][3]
                second_w, second_ncnt = ranked_w2[1][0], ranked_w2[1][2]
                total_nat_w = sum(r[1] for r in ranked_w2)
                close_top2 = top_w > 0 and ((top_w - second_w) / top_w <= 0.35)
                weak_plurality = total_nat_w > 0 and (top_nat_w < 0.55 * total_nat_w)
                lowconf_contested = (top_rmean < -0.95) and (second_ncnt >= 2)
                avg_tok = sum(c["tok"] for c in cands) / len(cands)
                if (close_top2 or weak_plurality or lowconf_contested) and (avg_tok < CONSENSUS_WAVE3_MAX_TOK):
                    budgets3 = [focused_budget if (i % 2 == 0) else deep_budget for i in range(CONSENSUS_WAVE3_EXTRA)]
                    note(f"wave 3 contested DeepConf split ({ranked_w2[0][6]} vs {ranked_w2[1][6]}): +{len(budgets3)} parallel -> N={len(cands) + len(budgets3)}")
                    _fanout(budgets3, use_py=enable_py)
                    wave3_used = True

        keyed, by_key, ranked = _rank_keyed(cands)
        if len(keyed) >= 2:
            chosen = ranked[0][7]
            top_w = ranked[0][0]
            if early_stopped_w1:
                mode = "w1_2of2_py" if both_py else "w1_2of2"
            elif escape_used:
                mode = "wvote_escape"
            elif wave3_used:
                mode = "w3_deepconf"
            else:
                mode = "w2_deepconf"
            agreement = f"{ranked[0][4]}/{len(cands)}(w={top_w:.2f})"
        else:
            spec = text_of(body.get("messages") or [])
            idx, mode = _pick_freeform_arbiter(spec, cands, auth, base_model, usage, note)
            chosen = cands[idx]
            agreement = f"arbiter/{len(cands)}"

    out = json.loads(json.dumps(chosen["j"]))
    if not caller_want_logprobs:
        for ch in out.get("choices") or []:
            if isinstance(ch, dict):
                ch.pop("logprobs", None)
    out["model"] = body["model"]
    out["usage"] = dict(
        out.get("usage") or {},
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        total_tokens=usage["prompt_tokens"] + usage["completion_tokens"],
        prompt_tokens_details=dict(
            (out.get("usage") or {}).get("prompt_tokens_details") or {},
            cached_tokens=usage["cached_tokens"],
        ),
    )
    out["consensus"] = {
        "version": "5.4",
        "n": len(cands),
        "mode": mode,
        "agreement": agreement,
        "tokens": [c["tok"] for c in cands],
        "py_tools": [c["n_tools"] for c in cands],
        "py_verified": [c["py_verified"] for c in cands],
        "natural": [c["natural"] for c in cands],
        "panic": [c["panic"] for c in cands],
        "turn_cap": [c["hit_turn_cap"] for c in cands],
        "r_mean": [c["r_mean"] for c in cands],
        "weights": [c["weight"] for c in cands],
        "wave3_used": wave3_used,
        "escape_used": escape_used,
        "keys": [c["key"] for c in cands],
        "seconds": round(time.time() - t0, 2),
    }
    log(
        f"consensus_v5: mode={mode} agree={agreement} n={len(cands)} "
        f"py={[c['n_tools_ok'] for c in cands]} toks={[c['tok'] for c in cands]} "
        f"nat={[int(_is_clean(c)) for c in cands]} rm={[c['r_mean'] for c in cands]} "
        f"keys={[c['key'] for c in cands]} {round(time.time() - t0, 1)}s"
    )
    return 200, out


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        pass

    def send_json(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def passthrough(self, data, parsed_body=None):
        hdrs = {}
        for k in ("Authorization", "Content-Type", "Accept"):
            if self.headers.get(k):
                hdrs[k] = self.headers.get(k)
        req = urllib.request.Request(UP + self.path, data, hdrs, method=self.command)
        err_raw = None
        try:
            r = urllib.request.urlopen(req, timeout=3600)
        except urllib.error.HTTPError as e:
            r = e
            err_raw = e.read()
            if e.code == 400 and parsed_body is not None:
                clamped = _clamp_reply_tokens_from_400(parsed_body, err_raw.decode(errors="replace"))
                if clamped is not None:
                    err_raw = None
                    req2 = urllib.request.Request(
                        UP + self.path,
                        json.dumps(clamped, ensure_ascii=False).encode(),
                        hdrs,
                        method=self.command,
                    )
                    try:
                        r = urllib.request.urlopen(req2, timeout=3600)
                    except urllib.error.HTTPError as e2:
                        r = e2
                        err_raw = e2.read()
                    except Exception as e2:
                        return self.send_json(502, {"error": {"message": f"consensus proxy: upstream retry failed: {e2}"}})
        except Exception as e:
            return self.send_json(502, {"error": {"message": f"consensus proxy: {e}"}})
        status_code = r.status if hasattr(r, "status") else r.code
        self.send_response(status_code)
        if err_raw is not None:
            self.send_header("Content-Type", r.headers.get("Content-Type") or "application/json")
            self.send_header("Content-Length", str(len(err_raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(err_raw)
            self.wfile.flush()
            self.close_connection = True
            return
        for k, v in r.headers.items():
            if k.lower() not in ("transfer-encoding", "connection"):
                self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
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
                seen = {m["id"] for m in base_list}
                for m in base_list:
                    for suf in (CONSENSUS_SUFFIX, DIRECT_SUFFIX):
                        alias = m["id"] + suf
                        if alias not in seen:
                            j["data"].append(dict(m, id=alias))
                            seen.add(alias)
            return self.send_json(code, j)
        self.passthrough(None)

    def do_POST(self):
        if not self._check_auth():
            return
        data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            body = json.loads(data) if self.path.rstrip("/") == "/v1/chat/completions" else None
        except Exception:
            body = None
        if not body:
            return self.passthrough(data)
        body, canon_changed = _canonicalize_request(body)
        mname = str(body.get("model", ""))
        base_model, use_cons = _resolve_model(mname)
        if not use_cons:
            fwd = dict(body, model=base_model) if (base_model and base_model != mname) else body
            fwd_bytes = json.dumps(fwd, ensure_ascii=False).encode() if (canon_changed or fwd is not body) else data
            return self.passthrough(fwd_bytes, parsed_body=fwd)
        auth = self.headers.get("Authorization")
        if not body.get("stream"):
            code, j = consensus(body, auth, lambda s: None)
            return self.send_json(code, j)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        lock = threading.Lock()
        alive = [True]
        cid = "chatcmpl-" + uuid.uuid4().hex

        def emit(delta=None, finish=None, raw=None, extra=None):
            with lock:
                try:
                    if raw is not None:
                        self.wfile.write(raw)
                    else:
                        o = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": body["model"],
                            "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
                        }
                        if extra:
                            o.update(extra)
                        self.wfile.write(b"data: " + json.dumps(o, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                except Exception:
                    alive[0] = False

        def tick():
            while alive[0]:
                time.sleep(15)
                if alive[0]:
                    emit(raw=b": consensus_v5\n\n")

        threading.Thread(target=tick, daemon=True).start()
        emit({"role": "assistant"})
        try:
            code, j = consensus(body, auth, lambda s: emit(raw=f": [consensus-v5] {s}\n\n".encode("utf-8")))
        except Exception as e:
            code, j = 500, {"error": {"message": f"consensus proxy: {e}"}}
        if code != 200:
            emit(raw=b"data: " + json.dumps(j, ensure_ascii=False).encode() + b"\n\n")
        else:
            m = j["choices"][0]["message"]
            r_txt = m.get("reasoning_content") or m.get("reasoning") or ""
            for i in range(0, len(r_txt), 400):
                emit({"reasoning_content": r_txt[i : i + 400]})
            c = m.get("content") or ""
            for i in range(0, len(c), 400):
                emit({"content": c[i : i + 400]})
            tcs = m.get("tool_calls") or []
            if tcs:
                deltas = []
                for idx, tc in enumerate(tcs):
                    fn = tc.get("function") or {}
                    deltas.append(
                        {
                            "index": idx,
                            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                            "type": tc.get("type") or "function",
                            "function": {
                                "name": fn.get("name") or "",
                                "arguments": fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {}, ensure_ascii=False),
                            },
                        }
                    )
                emit({"tool_calls": deltas})
            emit({}, j["choices"][0].get("finish_reason") or ("tool_calls" if tcs else "stop"))
            if (body.get("stream_options") or {}).get("include_usage"):
                extra_u = {"choices": [], "usage": j.get("usage")}
                if j.get("consensus_meta") is not None:
                    extra_u["consensus_meta"] = j.get("consensus_meta")
                emit(extra=extra_u)
        alive[0] = False
        emit(raw=b"data: [DONE]\n\n")
        self.close_connection = True


if __name__ == "__main__":
    log(
        f"consensus_v5_proxy (v5.4) on {BIND}:{PORT} -> {UP} "
        f"(DEFAULT_CONSENSUS={int(DEFAULT_CONSENSUS)}, TOOL_N={TOOL_CONSENSUS_N}, TOOL_RTOK={TOOL_CONSENSUS_RTOK}, "
        f"MAX_N={CONSENSUS_MAX_N}, W3=+{CONSENSUS_WAVE3_EXTRA}, PY_TURNS={CONSENSUS_PY_MAX_TURNS}, PY_BONUS={CONSENSUS_PY_BONUS}, BETA={CONSENSUS_DC_BETA})"
    )
    http.server.ThreadingHTTPServer((BIND, PORT), H).serve_forever()
