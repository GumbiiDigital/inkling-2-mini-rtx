#!/usr/bin/env python3
"""Unified Proxy v6.2 (unified_proxy_v6.py) — General-Purpose Adaptive Effort & Consensus Proxy.

Unifies the battle-tested transport, resilience, adaptive reasoning effort, and consensus layers
across 1x RTX 5090 (32 GB, single backend) and 1x RTX PRO 6000 (96 GB, single or optional
dual-checkpoint backend) with ZERO external dependencies (100% Python 3 standard library) and ZERO
benchmark/repo/task-specific heuristics.

Key Capabilities (v6.2):
  1. CLI & Profile Support (`--profile 5090|6000`, `--backend`, `--secondary-backend`, `--engine-has-0079`,
     plus environment variable overrides for every tunable knob).
  2. KV-Prefix-Safe 4-Tier Turn Router (Agent/Tool Mode):
     - CRITICAL KV INVARIANT: Never flips rendered chat-template `reasoning_effort` mid-conversation.
       * When `engine_has_0079=1`: sends `reasoning_effort="auto"` on ALL agent turns (locked to "max"
         template in v6p) and varies `adaptive_min_budget` (Tier 0: 1024, Tier 1: 4096, Tier 2-3: 8192).
       * When `engine_has_0079=0` (v6o fallback): sends constant `reasoning_effort="max"` on ALL agent
         turns and varies `thinking_budget` (Tier 0: 1024, Tier 1: 4096, Tier 2-3: TOOL_THINK_BUDGET).
     - Tier 0 (Routine / Clean Inspection): N=1 fast-path, low floor (1024), suppresses DeepConf fanouts
       (1x clean retry only on hollow/malformed/invalid output).
     - Tier 1 (Standard Investigation / Normal Edit): N=1 elastic medium floor (4096), escalates post-hoc
       ONLY on severe low-confidence / empty / invalid tool-call / capped-panic / extreme-rtok output.
     - Tier 2 (Critical / High-Uncertainty): Proactive consensus on post-edit failures, stuck/repeated
       commands or errors, consecutive/interleaved sleep/polling loops (>=2 in last 8 turns), or
       late-trajectory wrap-up (>=92 turns).
       * Semantic bash action normalization increases Quorum-2 early-cancel hit rate.
       * Action Arbiter disabled by default (`ALLOW_ARBITER=0`); 3-way splits resolve in 0.00s via
         deterministic composite scoring (valid action > non-poll > non-repeat > confidence > concise).
       * Active Poll-Loop Breaker: heavily penalizes (`0.01x`) poll candidates when >=2 polls occurred
         in last 8 turns, and runs max 1x fast low-latency constrained non-poll retry if all agreed on poll.
     - Tier 3 (Diff-Aware Pre-Submit Adversarial Audit Gate):
       * Intercepts final submission proposals (hard safety cap: max 2 intercepts per conversation).
       * Extracts actual code diffs/edit commands + recent test outputs + expanded dirty-shim flags
         (`/tmp/` shims, unrequested `third_party/` stubs, `go.work` overrides, unverified edits).
       * Explicit `VERDICT: APPROVE` / `VERDICT: INTERCEPT` parsing; format-safe output matching.
  3. Non-Tool / General Chat & Reasoning Mode:
     - Native `0079` `reasoning_effort="auto"` (or `low -> max` fallback on `v6o`) + isolated `run_python`.
  4. Battle-Tested Resilience (v6.2):
     - Deterministic `tools` & historical `tool_calls` canonicalization + light JSON repair.
     - Real-time SSE `LOOP_GUARD=1` rumination abort + retry.
     - Watermark-quantized KV-preserving `CONTEXT_COMPACT=1` at >92% of context window (single pass per
       request, monotonic multiples of 8 messages) and clamp-first HTTP 400 recovery.
     - Hollow-stream 1x retry, backend failover, and single-stream direct fallback on proxy exceptions.
"""

from __future__ import annotations

import argparse
import ast
from collections import OrderedDict, defaultdict
import concurrent.futures
import dataclasses
import hashlib
import hmac
import http.client
import http.server
import json
import math
import os
from pathlib import Path
import queue
import re
import resource
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# General-Purpose Patterns (100% Repo/Benchmark/Language-Agnostic)
# ---------------------------------------------------------------------------

EXPLICIT_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
AUTO_EFFORTS = frozenset({"auto", "default"})

_DIRECT_SUFFIX = "-direct"
_AUTO_SUFFIX = "-auto"
_CONSENSUS_SUFFIX = "-consensus"

_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.S)
_BASH_FENCE_RE = re.compile(r"```(?:bash|sh|shell|zsh)?[ \t]*\r?\n(.*?)```", re.S | re.I)
_PY_LANG_TAGS = frozenset({"python", "py", "python3"})
_PY_START_RE = re.compile(
    r"^\s*(?:(?:async\s+)?def\s+\w+\s*\(|class\s+\w+|import\s+\w+|from\s+[\w.]+\s+import\s+)",
    re.M,
)

_FA_RE = re.compile(r"(?im)^\s*FINAL_ANSWER\s*[:：]\s*(.+?)\s*$")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(\{.*?\})\s*```", re.S)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")

_HEDGING_RE = re.compile(
    r"(?i)\b(?:"
    r"i(?:'m| am)\s+(?:not\s+(?:entirely\s+|completely\s+|fully\s+|100%\s+)?(?:sure|certain|confident)|unsure|uncertain)"
    r"|i\s+(?:cannot|can't)\s+(?:be\s+(?:sure|certain)|determine|confirm|verify)"
    r"|(?:hard|difficult)\s+to\s+(?:say|tell)\s+(?:for\s+sure|with\s+certainty)"
    r"|my\s+best\s+guess"
    r"|(?:this|that|it)\s+(?:might|may|could)\s+be\s+(?:wrong|incorrect)"
    r"|probably\s+(?:wrong|incorrect)"
    r"|unable\s+to\s+(?:verify|confirm|determine)"
    r")\b"
)

_NONZERO_EXIT_RE = re.compile(
    r"(?i)(?:"
    r"(?:return[_\s]?code|exit[_\s]?(?:code|status))\s*[:=]\s*(?:-?[1-9]\d*)"
    r"|\"(?:returncode|exit_code|exitCode)\"\s*:\s*(?:-?[1-9]\d*)"
    r"|exited\s+with\s+(?:code|status)\s+(?:-?[1-9]\d*)"
    r")"
)
_ZERO_EXIT_RE = re.compile(
    r"(?i)(?:"
    r"(?:return[_\s]?code|exit[_\s]?(?:code|status))\s*[:=]\s*0\b"
    r"|\"(?:returncode|exit_code|exitCode)\"\s*:\s*0\b"
    r"|exited\s+with\s+(?:code|status)\s+0\b"
    r")"
)
_HARD_FAILURE_RE = re.compile(
    r"(?:"
    r"\bFAILED\b"
    r"|\bFAIL:"
    r"|\bAssertionError\b"
    r"|Traceback \(most recent call last\):"
    r"|\b[1-9]\d*\s+failed\b"
    r"|\b(?:TypeError|ValueError|KeyError|AttributeError|ImportError|ModuleNotFoundError|"
    r"SyntaxError|NameError|RuntimeError|IndexError|ZeroDivisionError|RecursionError|"
    r"FileNotFoundError|PermissionError|OSError|CalledProcessError|TimeoutError)\s*:"
    r"|\bSegmentation fault\b"
    r"|\bpanic:\s"
    r"|\bfatal error:"
    r"|\bcompilation failed\b"
    r"|\bbuild failed\b"
    r"|\bERROR:\s"
    r"|\bERR!\s"
    r")"
)
_SOFT_ERROR_RE = re.compile(
    r"(?i)(?:"
    r"\berror\s*:"
    r"|\bno such file or directory\b"
    r"|\bcommand not found\b"
    r"|\bpermission denied\b"
    r"|\binvalid (?:argument|syntax|json|parameter|option)\b"
    r"|\bexception\b"
    r")"
)

_SUBMIT_MARKER_RE = re.compile(
    r"(?:COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT|SUBMIT_FINAL_OUTPUT)",
    re.I,
)
_SUBMIT_TOOL_RE = re.compile(r"(?i)^(?:submit|complete_task|finish|final_answer)$")

_POLL_CMD_RE = re.compile(
    r"(?is)^\s*(?:"
    r"sleep\s+\d+(?:\.\d+)?(?:\s*(?:&&|;|\|\|)\s*.*)?"
    r"|(?:while\s+.*sleep\s+\d+.*)"
    r"|(?:(?:ps|jobs|pgrep|kill\s+-0)\b.*&&\s*sleep\s+\d+)"
    r")$"
)
_SLEEP_ANY_RE = re.compile(r"(?i)(?:^|[;&|]\s*)sleep\s+\d+")

_EDIT_TOOL_NAME_RE = re.compile(
    r"(?i)(?:edit|write|patch|replace|modify|update|create|delete|remove|apply|insert|rename|move|save|commit)"
)
_READ_TOOL_NAME_RE = re.compile(
    r"(?i)(?:read|view|get|list|ls|find|search|grep|glob|cat|head|tail|inspect|stat|show|open|outline|status|diff|log)"
)
_EDIT_CMD_RE = re.compile(
    r"(?i)(?:"
    r"\bsed\s+-i\b"
    r"|\bperl\s+-[a-z]*i"
    r"|\btee\s+(?:-a\s+)?[^\s|&;]+"
    r"|\bcat\s*<<['\"]?[A-Za-z_][A-Za-z0-9_]*['\"]?\s*>>?"
    r"|\bpatch\s+-"
    r"|\bapply_patch\b"
    r"|\bgit\s+(?:apply|commit|checkout|reset|revert|am|cherry-pick|mv|rm)\b"
    r"|\b(?:mv|cp|rm|mkdir|touch|chmod|ln)\s+"
    r"|\bgo\s+mod\s+(?:edit|tidy)\b"
    r"|open\s*\([^)]*['\"][wax+]"
    r"|\.write_text\s*\(|\.write_bytes\s*\(|\.writelines\s*\("
    r"|(?:^|[^0-9>&])>>?\s*(?!/dev/null\b)[A-Za-z0-9_./~$-]"
    r")"
)
_TEST_CMD_RE = re.compile(
    r"(?i)(?:^|[;&|]\s*|&&\s*|\|\|\s*)(?:(?:[A-Z_][A-Z0-9_]*=[^\s]+\s+)*)(?:timeout\s+\S+\s+)?(?:"
    r"(?:python3?|uv\s+run|poetry\s+run|pipenv\s+run)\s+(?:-m\s+)?(?:pytest|unittest|nose|doctest)"
    r"|pytest\b|py\.test\b|tox\b|nox\b|rspec\b|bundle\s+exec\s+rspec\b|ctest\b|jest\b|vitest\b|mocha\b|ginkgo\b|phpunit\b"
    r"|go\s+(?:test|build|vet)\b"
    r"|cargo\s+(?:test|check|build)\b"
    r"|dotnet\s+(?:test|build)\b"
    r"|(?:npm|yarn|pnpm|bun)\s+(?:(?:--cwd\s+\S+|workspace\s+\S+)\s+)*(?:run\s+)?(?:test[^\s]*|jest|vitest|mocha|build|check|typecheck|tsc|lint)\b"
    r"|npx\s+(?:jest|vitest|tsc|mocha|eslint)\b"
    r"|node\s+(?:--test\b|test\b)"
    r"|make\s+(?:test|check|build)\b"
    r"|(?:mvn|gradle|\./gradlew)\s+(?:test|check|build)\b"
    r"|(?:python3?|node|sh|bash)\s+[^\s]*(?:test|verify|check|repro)[^\s]*"
    r")"
)
_READ_CMD_RE = re.compile(
    r"(?i)^\s*(?:(?:[A-Z_][A-Z0-9_]*=[^\s]+\s+)*)(?:"
    r"ls|ll|cat|head|tail|nl|sed\s+-n|grep|egrep|fgrep|rg|ag|ack|find|fd|wc|pwd|which|whereis|"
    r"file|stat|tree|awk|cut|sort|uniq|tr|env|printenv|id|uname|df|du|ps|jobs|echo|"
    r"git\s+(?:status|log|diff|show|branch|rev-parse|ls-files|grep|blame)"
    r")\b"
)

_DIRTY_SHIM_RE = re.compile(
    r"(?i)(?:"
    r"replace\s+[^\s]+=['\"]?/tmp/"
    r"|-replace\s+[^\s]+=['\"]?/tmp/"
    r"|ln\s+-s[f]?\s+/tmp/"
    r"|/tmp/(?:shim|stub|fake)"
    r"|\bgo\s+work\s+(?:init|use|edit)\b"
    r"|(?:>>?|tee\s+(?:-a\s+)?|touch\s+|open\s*\([^)]*['\"])[^\n]*\bgo\.work\b"
    r"|\bGOWORK\s*="
    r"|third_party/[^\s]*(?:shim|stub|fake)"
    r"|(?:mkdir\s+-p|>>?|tee\s+(?:-a\s+)?|cp\s+[^\n]+|mv\s+[^\n]+|open\s*\([^)]*['\"])[^\n]*\bthird_party/"
    r")"
)

_TRANSIENT_ERR_RE = re.compile(
    r"(?:GraphNotPermitted|round failed|streams?\s+fail|hollow stream|without choices|"
    r"empty upstream stream|upstream stream failed|upstream failed|connection reset|"
    r"broken pipe|remote end closed|bad gateway|service unavailable|internal server error)",
    re.I,
)
_UNSUPPORTED_0079_RE = re.compile(
    r"(?:reasoning_effort|adaptive_min_budget|unknown.*effort|invalid.*effort|\"auto\"|'auto')",
    re.I,
)

_CTX_MAX_REPLY_RE = re.compile(r"request at most (\d+) reply tokens", re.I)
_CTX_OVERFLOW_RE = re.compile(
    r"(?:leaves no room for a reply|exceeds the context window|context_length_exceeded)",
    re.I,
)
_CTX_MAX_LEN_RE = re.compile(r"maximum context length is (\d+) tokens", re.I)
_CTX_PROMPT_TOK_RE = re.compile(r"(?:rendered prompt|prompt) has (\d+) tokens", re.I)

_PY_TOOL_ADDENDUM = (
    "\n\n[TOOL AVAILABLE: run_python]\n"
    "You have an isolated `run_python` tool (Python 3 stdlib; 15-second timeout). "
    "Use `run_python` whenever exact numerical computation, combinatorics, logic verification, "
    "or testing code against edge cases helps. Keep tool usage concise (1-4 scripts). "
    "When verified, STOP calling tools and output ONLY your clean final answer in the exact "
    "format requested by the user."
)
_PY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute a self-contained Python 3 script in an isolated sandbox (15s timeout, no network) "
                "and return stdout/stderr."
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

_ACTION_ARBITER_SYS = (
    "You are an impartial software-engineering action arbiter. You receive the user's task, "
    "recent execution context, and numbered candidate next actions (Candidate 1, Candidate 2, ...) "
    "that disagreed. Pick the single safest, most effective, non-repeating next action that makes "
    "real progress toward a clean, verified solution. End your response with a single line: CHOICE: <number>."
)

_PRESUBMIT_AUDIT_SYS = (
    "You are an independent, conservative pre-submission code & verification auditor. "
    "You receive the original user request, automated verification signals, actual code diffs/edit commands, "
    "and recent test/verification outputs right before the agent submits its final solution.\n"
    "Audit ONLY three strictly general criteria:\n"
    "  (a) Does the actual code diff/edits cover every explicit requirement and edge case in the user's request?\n"
    "  (b) Were relevant tests/builds (e.g., pytest, go test, yarn jest, npm test, cargo test, unittest, node test, make test) "
    "actually executed and passing AFTER the final file edit?\n"
    "  (c) Is the workspace/diff clean with zero leftover temporary/shim artifacts (`/tmp/` shims, unrequested `third_party/` stubs, `go.work` overrides, debug test files)?\n"
    "Do NOT invent speculative nitpicks or style preferences. You MUST output an explicit verdict on the first line:\n"
    "  - If everything is reasonably satisfied and verified, or you cannot point to a concrete actionable gap, output ONLY:\n"
    "VERDICT: APPROVE\n"
    "  - ONLY if you identify a concrete, indisputable unverified edit, dirty/shim artifact, or missing requirement/edge case, output:\n"
    "VERDICT: INTERCEPT: <one-line concrete reason>\n"
    "followed by ONE safe, concrete bash command inside a ```bash ... ``` block to verify or fix it."
)

_POLL_BREAKER_MSG = (
    "The previous turns already polled a background process; do not run another sleep/poll command — "
    "either wait synchronously in one command, inspect concrete error output, or take the next productive step."
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _parse_float_list(raw: str, default: Tuple[float, ...]) -> Tuple[float, ...]:
    vals: List[float] = []
    for tok in (raw or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            pass
    return tuple(vals) if vals else default


# ---------------------------------------------------------------------------
# Configuration & Thread-Safe Metrics
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class UnifiedProxyConfig:
    bind: str = "127.0.0.1"
    port: int = 8897
    profile: str = "5090"  # "5090" or "6000"
    backend: str = "http://127.0.0.1:8899"
    backend_name: str = ""
    backend_model: str = ""
    secondary_backend: str = ""
    secondary_backend_name: str = ""
    secondary_backend_model: str = ""
    engine_has_0079: str = "auto"  # "0", "1", or "auto"
    api_key: str = ""
    upstream_api_key: str = ""
    default_auto_effort: bool = True

    # 4-Tier Agentic Turn Router knobs
    tier0_budget: int = 1024
    tier1_budget: int = 4096
    tier2_min_budget: int = 8192
    tool_think_budget: int = 20480
    tool_answer_max: int = 8192
    tier0_suppress_deepconf: bool = True
    tier1_escalate_rtok: int = 16000
    late_turn_threshold: int = 92

    # Consensus & Scoring knobs
    consensus_n_5090: int = 3
    consensus_temps: Tuple[float, ...] = (0.6, 0.7, 0.8)
    quorum_cancel: bool = True
    allow_arbiter: bool = False
    dc_mean_thr: float = -1.05
    dc_tail_thr: float = -1.20
    dc_beta: float = 5.0
    primary_tie_margin: float = 0.05
    anti_repeat_penalty: float = 0.05
    anti_poll_penalty: float = 0.05
    active_poll_penalty: float = 0.01
    poll_loop_breaker: bool = True
    poll_breaker_budget: int = 1024
    arbiter_budget: int = 3072
    arbiter_max_tokens: int = 4096

    # Tier 3 Pre-Submit Adversarial Audit Gate
    presubmit_audit_enable: bool = True
    presubmit_max_intercepts: int = 2
    presubmit_audit_budget: int = 4096
    presubmit_audit_max_tokens: int = 6144
    presubmit_cache_max: int = 2048

    # Non-Tool / General Chat & Reasoning knobs
    nontool_dual_gated: bool = True
    nontool_py_tool: bool = True
    nontool_py_max_turns: int = 6
    nontool_py_timeout_s: int = 15
    nontool_longctx_chars: int = 40000
    nontool_fast_rtok_5090: int = 4096
    nontool_fast_rtok_6000: int = 9216
    nontool_low_conf_thr: float = -0.55
    nontool_consensus_n: int = 3
    nontool_parallel_escalate: bool = True

    # Resilience & Transport knobs
    loop_guard: bool = True
    context_compact: bool = True
    context_compact_ratio: float = 0.92
    context_compact_step: int = 8
    context_window: int = 262144
    upstream_retry_once: bool = True
    sse_early_headers_sec: float = 15.0
    upstream_timeout_s: float = 600.0
    verbose: bool = True

    def __post_init__(self) -> None:
        self.profile = str(self.profile or "5090").strip().lower()
        if self.profile not in ("5090", "6000"):
            self.profile = "5090"
        self.backend = (self.backend or "http://127.0.0.1:8899").rstrip("/")
        self.secondary_backend = (self.secondary_backend or "").strip().rstrip("/")
        if not self.backend_name:
            self.backend_name = "Zero-Cool-Mini" if (self.profile == "6000" and self.secondary_backend) else "Inkling-2-Mini-Derisked"
        if not self.secondary_backend_name:
            self.secondary_backend_name = "Inkling-2-Mini-Derisked"
        self.engine_has_0079 = str(self.engine_has_0079 if self.engine_has_0079 is not None else "auto").strip().lower()
        if self.engine_has_0079 not in ("0", "1", "auto"):
            self.engine_has_0079 = "auto"

    @property
    def has_dual_checkpoint(self) -> bool:
        return bool(self.profile == "6000" and self.secondary_backend)

    @property
    def context_compact_char_limit(self) -> int:
        return int(self.context_window * self.context_compact_ratio * 3.2)

    @property
    def nontool_fast_rtok(self) -> int:
        return self.nontool_fast_rtok_6000 if self.profile == "6000" else self.nontool_fast_rtok_5090

    @classmethod
    def from_env(cls, overrides: Optional[Dict[str, Any]] = None) -> "UnifiedProxyConfig":
        e = os.environ.get
        profile = (overrides or {}).get("profile") or e("PROXY_PROFILE", "5090")
        default_port = "8888" if str(profile).strip().lower() == "6000" else "8897"
        default_backend = "http://127.0.0.1:8889" if str(profile).strip().lower() == "6000" else "http://127.0.0.1:8899"
        raw_backend = e("BACKEND") or e("UPSTREAM") or e("UPSTREAM_A") or default_backend
        raw_secondary = e("SECONDARY_BACKEND") or e("UPSTREAM_B") or ""

        kwargs: Dict[str, Any] = dict(
            bind=e("BIND", "127.0.0.1"),
            port=int(e("PORT", default_port)),
            profile=str(profile),
            backend=raw_backend,
            backend_name=(e("BACKEND_NAME") or e("UPSTREAM_A_NAME") or "").strip(),
            backend_model=(e("BACKEND_MODEL") or e("UPSTREAM_A_MODEL") or "").strip(),
            secondary_backend=raw_secondary,
            secondary_backend_name=(e("SECONDARY_BACKEND_NAME") or e("UPSTREAM_B_NAME") or "").strip(),
            secondary_backend_model=(e("SECONDARY_BACKEND_MODEL") or e("UPSTREAM_B_MODEL") or "").strip(),
            engine_has_0079=e("ENGINE_HAS_0079", "auto"),
            api_key=(e("TENSORFOLD_API_KEY") or e("UNIFIED_PROXY_API_KEY") or "").strip(),
            upstream_api_key=(e("UPSTREAM_API_KEY") or "").strip(),
            default_auto_effort=_env_bool("DEFAULT_AUTO_EFFORT", True),
            tier0_budget=int(e("TIER0_BUDGET", "1024")),
            tier1_budget=int(e("TIER1_BUDGET", "4096")),
            tier2_min_budget=int(e("TIER2_MIN_BUDGET", "8192")),
            tool_think_budget=int(e("TOOL_THINK_BUDGET", "20480")),
            tool_answer_max=int(e("TOOL_ANSWER_MAX", "8192")),
            tier0_suppress_deepconf=_env_bool("TIER0_SUPPRESS_DEEPCONF", True),
            tier1_escalate_rtok=int(e("TIER1_ESCALATE_RTOK", "16000")),
            late_turn_threshold=int(e("LATE_TURN_THRESHOLD", "92")),
            consensus_n_5090=max(2, int(e("CONSENSUS_N_5090", "3"))),
            consensus_temps=_parse_float_list(e("CONSENSUS_TEMPS", "0.6,0.7,0.8"), (0.6, 0.7, 0.8)),
            quorum_cancel=_env_bool("QUORUM_CANCEL", True),
            allow_arbiter=_env_bool("ALLOW_ARBITER", False),
            dc_mean_thr=float(e("DC_MEAN_THR", "-1.05")),
            dc_tail_thr=float(e("DC_TAIL_THR", "-1.20")),
            dc_beta=float(e("DC_BETA", "5.0")),
            primary_tie_margin=float(e("PRIMARY_TIE_MARGIN", "0.05")),
            anti_repeat_penalty=float(e("ANTI_REPEAT_PENALTY", "0.05")),
            anti_poll_penalty=float(e("ANTI_POLL_PENALTY", "0.05")),
            active_poll_penalty=float(e("ACTIVE_POLL_PENALTY", "0.01")),
            poll_loop_breaker=_env_bool("POLL_LOOP_BREAKER", True),
            poll_breaker_budget=max(256, int(e("POLL_BREAKER_BUDGET", "1024"))),
            arbiter_budget=int(e("ARBITER_BUDGET", "3072")),
            arbiter_max_tokens=int(e("ARBITER_MAX_TOKENS", "4096")),
            presubmit_audit_enable=_env_bool("PRESUBMIT_AUDIT_ENABLE", True),
            presubmit_max_intercepts=max(0, int(e("PRESUBMIT_MAX_INTERCEPTS", "2"))),
            presubmit_audit_budget=int(e("PRESUBMIT_AUDIT_BUDGET", "4096")),
            presubmit_audit_max_tokens=int(e("PRESUBMIT_AUDIT_MAX_TOKENS", "6144")),
            presubmit_cache_max=max(64, int(e("PRESUBMIT_CACHE_MAX", "2048"))),
            nontool_dual_gated=_env_bool("NONTOOL_DUAL_GATED", True),
            nontool_py_tool=_env_bool("NONTOOL_PY_TOOL", True),
            nontool_py_max_turns=max(2, int(e("NONTOOL_PY_MAX_TURNS", "6"))),
            nontool_py_timeout_s=max(2, int(e("NONTOOL_PY_TIMEOUT_S", "15"))),
            nontool_longctx_chars=int(e("NONTOOL_LONGCTX_CHARS", "40000")),
            nontool_fast_rtok_5090=int(e("NONTOOL_FAST_RTOK_5090", "4096")),
            nontool_fast_rtok_6000=int(e("NONTOOL_FAST_RTOK_6000", "9216")),
            nontool_low_conf_thr=float(e("NONTOOL_LOW_CONF_THR", "-0.55")),
            nontool_consensus_n=max(2, int(e("NONTOOL_CONSENSUS_N", "3"))),
            nontool_parallel_escalate=_env_bool("NONTOOL_PARALLEL_ESCALATE", True),
            loop_guard=_env_bool("LOOP_GUARD", True),
            context_compact=_env_bool("CONTEXT_COMPACT", True),
            context_compact_ratio=float(e("CONTEXT_COMPACT_RATIO", "0.92")),
            context_compact_step=max(2, int(e("CONTEXT_COMPACT_STEP", "8"))),
            context_window=int(e("CONTEXT_WINDOW", "262144")),
            upstream_retry_once=_env_bool("UPSTREAM_RETRY_ONCE", True),
            sse_early_headers_sec=float(e("SSE_EARLY_HEADERS_SEC", "15.0")),
            upstream_timeout_s=float(e("UPSTREAM_TIMEOUT_S", "600.0")),
            verbose=_env_bool("UNIFIED_PROXY_VERBOSE", True),
        )
        if overrides:
            for k, v in overrides.items():
                if v is not None and k in kwargs:
                    kwargs[k] = v
        return cls(**kwargs)


class UnifiedMetrics:
    """Thread-safe JSON metrics exposed on GET /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self.total_requests = 0
        self.agent_requests = 0
        self.nontool_requests = 0
        self.passthrough_requests = 0
        self.tier_counts: Dict[str, int] = {"tier0": 0, "tier1": 0, "tier2": 0, "tier3": 0}
        self.tier0_deepconf_suppressed = 0
        self.tier0_hollow_retries = 0
        self.escalations_by_reason: Dict[str, int] = defaultdict(int)
        self.quorum2_early_cancels = 0
        self.dual_fast_agreements = 0
        self.dual_escalations = 0
        self.arbiter_calls = 0
        self.presubmit_audits = 0
        self.presubmit_approvals = 0
        self.presubmit_intercepts = 0
        self.presubmit_cap_bypasses = 0
        self.anti_repeat_penalties = 0
        self.anti_poll_penalties = 0
        self.poll_loop_breaks = 0
        self.loop_guard_aborts = 0
        self.context_compactions = 0
        self.context_compaction_reuses = 0
        self.hollow_retries = 0
        self.direct_fallbacks = 0
        self.backend_failovers = 0
        self.py_escape_hatches = 0
        self.nontool_fast_hits = 0
        self.nontool_escalations = 0
        self.upstream_calls_primary = 0
        self.upstream_calls_secondary = 0
        self.prompt_tokens_total = 0
        self.cached_tokens_total = 0
        self.completion_tokens_total = 0
        self.reasoning_tokens_total = 0
        self.winner_sources: Dict[str, int] = defaultdict(int)

    def inc(self, field: str, delta: int = 1) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + delta)

    def inc_map(self, map_name: str, key: str, delta: int = 1) -> None:
        with self._lock:
            d = getattr(self, map_name)
            d[key] = d.get(key, 0) + delta

    def add_usage(self, ptok: int, cached: int, ctok: int, rtok: int) -> None:
        with self._lock:
            self.prompt_tokens_total += max(0, int(ptok))
            self.cached_tokens_total += max(0, int(cached))
            self.completion_tokens_total += max(0, int(ctok))
            self.reasoning_tokens_total += max(0, int(rtok))

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            total_calls = self.upstream_calls_primary + self.upstream_calls_secondary
            avg_calls = round(total_calls / self.total_requests, 4) if self.total_requests else 0.0
            cache_ratio = (
                round(self.cached_tokens_total / self.prompt_tokens_total, 4)
                if self.prompt_tokens_total > 0
                else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "agent_requests": self.agent_requests,
                "nontool_requests": self.nontool_requests,
                "passthrough_requests": self.passthrough_requests,
                "tier_counts": dict(self.tier_counts),
                "tier0_deepconf_suppressed": self.tier0_deepconf_suppressed,
                "tier0_hollow_retries": self.tier0_hollow_retries,
                "escalations_by_reason": dict(sorted(self.escalations_by_reason.items())),
                "quorum2_early_cancels": self.quorum2_early_cancels,
                "dual_fast_agreements": self.dual_fast_agreements,
                "dual_escalations": self.dual_escalations,
                "arbiter_calls": self.arbiter_calls,
                "presubmit_audits": self.presubmit_audits,
                "presubmit_approvals": self.presubmit_approvals,
                "presubmit_intercepts": self.presubmit_intercepts,
                "presubmit_cap_bypasses": self.presubmit_cap_bypasses,
                "anti_repeat_penalties": self.anti_repeat_penalties,
                "anti_poll_penalties": self.anti_poll_penalties,
                "poll_loop_breaks": self.poll_loop_breaks,
                "loop_guard_aborts": self.loop_guard_aborts,
                "context_compactions": self.context_compactions,
                "context_compaction_reuses": self.context_compaction_reuses,
                "hollow_retries": self.hollow_retries,
                "direct_fallbacks": self.direct_fallbacks,
                "backend_failovers": self.backend_failovers,
                "py_escape_hatches": self.py_escape_hatches,
                "nontool_fast_hits": self.nontool_fast_hits,
                "nontool_escalations": self.nontool_escalations,
                "upstream_calls_primary": self.upstream_calls_primary,
                "upstream_calls_secondary": self.upstream_calls_secondary,
                "upstream_calls_total": total_calls,
                "avg_calls_per_req": avg_calls,
                "prompt_tokens_total": self.prompt_tokens_total,
                "cached_tokens_total": self.cached_tokens_total,
                "cache_hit_ratio": cache_ratio,
                "completion_tokens_total": self.completion_tokens_total,
                "reasoning_tokens_total": self.reasoning_tokens_total,
                "winner_sources": dict(sorted(self.winner_sources.items())),
                "uptime_s": round(time.time() - self._started_at, 2),
            }


class BoundedInterceptTracker:
    """Thread-safe LRU-bounded per-conversation Tier-3 intercept counter (hard cap prevents traps)."""

    def __init__(self, maxsize: int = 2048) -> None:
        self._lock = threading.Lock()
        self._maxsize = max(32, int(maxsize))
        self._counts: "OrderedDict[str, int]" = OrderedDict()

    def get(self, key: str) -> int:
        with self._lock:
            val = self._counts.get(key, 0)
            if key in self._counts:
                self._counts.move_to_end(key)
            return val

    def increment(self, key: str) -> int:
        with self._lock:
            val = self._counts.get(key, 0) + 1
            self._counts[key] = val
            self._counts.move_to_end(key)
            while len(self._counts) > self._maxsize:
                self._counts.popitem(last=False)
            return val


class BoundedWatermarkTracker:
    """Thread-safe LRU-bounded per-conversation monotonic compaction watermark tracker.

    Pins compaction boundaries to quantized multiples (e.g. 8 messages) so consecutive turns
    send the bit-exact same compacted prefix until another full block accrues.
    """

    def __init__(self, maxsize: int = 2048) -> None:
        self._lock = threading.Lock()
        self._maxsize = max(32, int(maxsize))
        self._state: "OrderedDict[str, Tuple[int, int]]" = OrderedDict()

    def get(self, key: str) -> Tuple[int, int]:
        with self._lock:
            val = self._state.get(key, (0, 0))
            if key in self._state:
                self._state.move_to_end(key)
            return val

    def update(self, key: str, watermark: int, pass_level: int) -> Tuple[int, int]:
        with self._lock:
            old_wm, old_pl = self._state.get(key, (0, 0))
            new_val = (max(old_wm, int(watermark)), max(old_pl, int(pass_level)))
            self._state[key] = new_val
            self._state.move_to_end(key)
            while len(self._state) > self._maxsize:
                self._state.popitem(last=False)
            return new_val


class RuntimeState:
    """Holds config, metrics, intercept tracker, compaction watermarks, and cached 0079 capability."""

    def __init__(self, cfg: UnifiedProxyConfig) -> None:
        self.cfg = cfg
        self.metrics = UnifiedMetrics()
        self.intercepts = BoundedInterceptTracker(maxsize=cfg.presubmit_cache_max)
        self.compaction_watermarks = BoundedWatermarkTracker(maxsize=cfg.presubmit_cache_max)
        self._cap_lock = threading.Lock()
        self._has_0079: Optional[bool] = (
            True if cfg.engine_has_0079 == "1" else (False if cfg.engine_has_0079 == "0" else None)
        )
        self._probed_0079 = self._has_0079 is not None

    def log(self, *args: Any) -> None:
        if self.cfg.verbose:
            print(time.strftime("%H:%M:%S"), f"[unified-v6.2:{self.cfg.profile}]", *args, flush=True)

    def engine_has_0079(self) -> bool:
        with self._cap_lock:
            if self._has_0079 is not None:
                return self._has_0079
        detected = self._probe_0079_capability()
        with self._cap_lock:
            if self._has_0079 is None:
                self._has_0079 = detected
                self._probed_0079 = True
            return self._has_0079

    def mark_0079_unsupported(self) -> None:
        with self._cap_lock:
            if self._has_0079 is not False:
                self._has_0079 = False
                self._probed_0079 = True
                self.log("0079 auto-detect: upstream rejected 'auto' effort -> falling back to v6o KV-safe 'max' + thinking_budget")

    def _probe_0079_capability(self) -> bool:
        try:
            req = urllib.request.Request(self.cfg.backend + "/health", method="GET")
            if self.cfg.upstream_api_key:
                req.add_header("Authorization", f"Bearer {self.cfg.upstream_api_key}")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                raw = resp.read()
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    for k in ("has_0079", "adaptive_effort", "v6p_adaptive_effort"):
                        if k in obj:
                            return bool(obj[k])
        except Exception:
            pass
        # Optimistic default: runtime 400 fallback automatically flips to False if backend lacks 0079
        return True


# ---------------------------------------------------------------------------
# Generic Helpers: Canonicalization, Compaction, Error / Hollow Classification
# ---------------------------------------------------------------------------

def _err_summary(obj: Any, max_len: int = 240) -> str:
    if isinstance(obj, dict):
        err = obj.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("type") or err.get("code") or json.dumps(err, ensure_ascii=False)
            return re.sub(r"\s+", " ", str(msg)).strip()[:max_len]
        if err is not None:
            return re.sub(r"\s+", " ", str(err)).strip()[:max_len]
    try:
        return re.sub(r"\s+", " ", json.dumps(obj, ensure_ascii=False)).strip()[:max_len]
    except Exception:
        return re.sub(r"\s+", " ", str(obj)).strip()[:max_len]


def _base_model_name(mname: str) -> Tuple[str, Optional[str]]:
    """Strip known proxy suffixes. Returns (base_model, suffix_or_none)."""
    s = str(mname or "")
    for suf in (_DIRECT_SUFFIX, _AUTO_SUFFIX, _CONSENSUS_SUFFIX):
        if s.endswith(suf):
            return s[: -len(suf)], suf
    return s, None


def _msg_text(msg: Dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def text_of(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        txt = _msg_text(m)
        if txt:
            parts.append(f"[{m.get('role', 'user')}]\n{txt}")
    return "\n\n".join(parts)


def conversation_fingerprint(messages: List[Dict[str, Any]]) -> str:
    """Stable fingerprint of a conversation based solely on first system + first user message."""
    sys_txt = ""
    user_txt = ""
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "system" and not sys_txt:
            sys_txt = _msg_text(m)[:8000]
        elif role == "user" and not user_txt:
            user_txt = _msg_text(m)[:8000]
        if sys_txt and user_txt:
            break
    blob = f"SYS:{sys_txt}\n---\nUSR:{user_txt}".encode("utf-8", "replace")
    return hashlib.sha256(blob).hexdigest()[:24]


def _is_hollow_completion(obj: Any) -> Tuple[bool, str]:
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
        ctok = (obj.get("usage") or {}).get("completion_tokens") or 0
        return True, f"hollow 0-token completion (ctok={ctok}, finish_reason={fin})"
    return False, ""


def _is_transient_failure(code: int, j: Any) -> bool:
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


def _canon_obj(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _canon_obj(x[k]) for k in sorted(x.keys())}
    if isinstance(x, list):
        return [_canon_obj(v) for v in x]
    return x


def repair_tool_call_json(raw_args: Any) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Parse tool-call JSON arguments with light repair for benign trailing commas / code fences.

    Returns (parsed_dict_or_none, was_repaired).
    """
    if isinstance(raw_args, dict):
        return raw_args, False
    if not isinstance(raw_args, str):
        return None, False
    s = raw_args.strip()
    if not s:
        return {}, False
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, False
        return None, False
    except Exception:
        pass
    # Light safe repair: strip surrounding markdown fence and trailing commas before } or ]
    cand = s
    if cand.startswith("```"):
        cand = re.sub(r"^```(?:json)?\s*\n?", "", cand)
        cand = re.sub(r"\n?```\s*$", "", cand).strip()
    cand_no_trailing = re.sub(r",\s*([}\]])", r"\1", cand)
    try:
        obj = json.loads(cand_no_trailing)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    return None, False


def canonicalize_request(body: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Deterministically stabilize KV-prefix-sensitive fields (tools schema + historical tool_call args)."""
    if not isinstance(body, dict):
        return body, False
    changed = False
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        canon_tools = [_canon_obj(t) for t in tools]
        canon_tools.sort(
            key=lambda t: str((t.get("function") or {}).get("name") if isinstance(t, dict) else "")
        )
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
                    parsed, _ = repair_tool_call_json(args)
                    if isinstance(parsed, dict):
                        canon_args = json.dumps(
                            parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                        )
                        if canon_args != args:
                            if new_tcs is None:
                                new_tcs = list(tcs)
                            ntc = dict(tc)
                            nfn = dict(fn)
                            nfn["arguments"] = canon_args
                            ntc["function"] = nfn
                            new_tcs[j] = ntc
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


def _msg_content_len(m: Dict[str, Any]) -> int:
    total = 0
    c = m.get("content")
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


def estimate_prompt_chars(body: Dict[str, Any]) -> int:
    if not isinstance(body, dict):
        return 0
    total = sum(_msg_content_len(m) for m in (body.get("messages") or []) if isinstance(m, dict))
    if body.get("tools"):
        try:
            total += len(json.dumps(body["tools"], ensure_ascii=False))
        except Exception:
            pass
    return total


def _compact_str(s: str, min_len: int = 3000, head: int = 1000, tail: int = 800) -> Tuple[str, int]:
    if len(s) <= min_len:
        return s, 0
    removed = len(s) - (head + tail)
    if removed <= 100:
        return s, 0
    marker = f"\n...[compacted {removed} chars to stay within context window]...\n"
    new_s = s[:head] + marker + s[-tail:]
    return new_s, max(0, len(s) - len(new_s))


def _apply_compaction_range(
    msgs: List[Dict[str, Any]],
    watermark: int,
    pass_level: int = 1,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Deterministically compact ALL bulky tool/user messages in msgs[1:watermark].

    Because every message in [1, watermark) is processed with fixed thresholds independent of
    len(msgs) or target_free, msgs[:watermark] stays 100% bit-exact across consecutive turns
    until the quantized watermark advances.
    """
    end_idx = min(max(1, int(watermark)), max(1, len(msgs) - 8))
    cur_msgs = list(msgs)
    freed_total = 0
    compacted_indices: Set[int] = set()
    passes = [(3000, 1000, 800)]
    if pass_level >= 2:
        passes.append((1200, 400, 300))

    for min_len, head, tail in passes:
        for i in range(1, end_idx):
            m = cur_msgs[i]
            if not isinstance(m, dict) or m.get("role") not in ("tool", "user"):
                continue
            c = m.get("content")
            if isinstance(c, str) and len(c) > min_len:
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
    return cur_msgs, freed_total, len(compacted_indices)


def _quantized_watermarks(min_wm: int, max_eligible: int, step: int = 8) -> List[int]:
    """Return sorted candidate compaction watermarks snapped to multiples of `step` up to max_eligible."""
    if max_eligible <= 1:
        return []
    step = max(2, int(step))
    cands: List[int] = []
    first = max(step, ((max(0, min_wm) + step - 1) // step) * step)
    w = first
    while w <= max_eligible:
        cands.append(w)
        w += step
    if not cands or cands[-1] < max_eligible:
        cands.append(max_eligible)
    return cands


def compact_context(
    body: Dict[str, Any],
    state: RuntimeState,
    target_free: int = 48000,
    allow_second_pass: bool = False,
) -> Tuple[Dict[str, Any], int, int]:
    """Watermark-quantized, KV-prefix-preserving compaction of old bulky tool/user messages.

    Preserves messages[0], tools schema, and the most recent 8 messages 100% verbatim.
    Pins the compaction cutpoint per conversation fingerprint to monotonic multiples of
    `context_compact_step` (default 8) so subsequent turns reuse the bit-exact compacted prefix.
    """
    if not state.cfg.context_compact or not isinstance(body, dict):
        return body, 0, 0
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) <= 9:
        return body, 0, 0

    max_eligible = len(msgs) - 8
    step = max(2, int(state.cfg.context_compact_step))
    fp = conversation_fingerprint(msgs)
    prev_wm, prev_pl = state.compaction_watermarks.get(fp)
    base_pl = max(1, prev_pl)

    chosen_msgs: Optional[List[Dict[str, Any]]] = None
    chosen_freed = 0
    chosen_count = 0
    chosen_wm = prev_wm
    chosen_pl = base_pl

    # Advance monotonically across quantized watermarks (multiples of `step`)
    start_min = (prev_wm + 1) if prev_wm > 0 else 0
    wm_cands = _quantized_watermarks(start_min, max_eligible, step=step)
    if not wm_cands and prev_wm > 0:
        wm_cands = [min(prev_wm, max_eligible)]

    pass_levels = [base_pl]
    if allow_second_pass and base_pl < 2:
        pass_levels.append(2)

    for pl in pass_levels:
        cand_list = wm_cands if pl == base_pl else _quantized_watermarks(max(0, prev_wm), max_eligible, step=step)
        for wm in cand_list:
            c_msgs, freed, cnt = _apply_compaction_range(msgs, wm, pass_level=pl)
            if freed > chosen_freed or (chosen_msgs is None and freed > 0):
                chosen_msgs, chosen_freed, chosen_count, chosen_wm, chosen_pl = c_msgs, freed, cnt, wm, pl
            if freed >= target_free:
                break
        if chosen_freed >= target_free:
            break

    if chosen_msgs is None or chosen_freed <= 0:
        return body, 0, 0

    state.compaction_watermarks.update(fp, chosen_wm, chosen_pl)
    out = dict(body)
    out["messages"] = chosen_msgs
    state.metrics.inc("context_compactions", 1)
    state.log(
        f"context-compact: freed {chosen_freed} chars across {chosen_count} old messages "
        f"(watermark={chosen_wm}, pass={chosen_pl})"
    )
    return out, chosen_freed, chosen_count


def maybe_compact_proactive(body: Dict[str, Any], state: RuntimeState) -> Tuple[Dict[str, Any], bool]:
    """Proactively compact at >92% of context_window while pinning a monotonic KV-preserving watermark."""
    if not state.cfg.context_compact or not isinstance(body, dict):
        return body, False
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) <= 9:
        return body, False

    char_limit = state.cfg.context_compact_char_limit
    est = estimate_prompt_chars(body)
    fp = conversation_fingerprint(msgs)
    prev_wm, prev_pl = state.compaction_watermarks.get(fp)

    # Fast path: never compacted and still below 92% threshold
    if prev_wm == 0 and est <= char_limit:
        return body, False

    # If a watermark is already pinned for this conversation, re-apply it deterministically first
    # so turns t+1, t+2, ... send the BIT-EXACT SAME compacted prefix until another block accrues!
    if prev_wm > 0:
        eff_wm = min(prev_wm, len(msgs) - 8)
        eff_pl = max(1, prev_pl)
        reused_msgs, freed, _ = _apply_compaction_range(msgs, eff_wm, pass_level=eff_pl)
        est_after = est - freed
        if est_after <= char_limit:
            if freed > 0:
                out = dict(body)
                out["messages"] = reused_msgs
                state.metrics.inc("context_compaction_reuses", 1)
                return out, True
            return body, False
        # Still above 92% even with pinned watermark -> advance monotonically to next quantized block
        target = max(48000, est - char_limit + 48000)
        compacted, adv_freed, _ = compact_context(body, state, target_free=target)
        if adv_freed > 0:
            return compacted, True
        if freed > 0:
            out = dict(body)
            out["messages"] = reused_msgs
            state.metrics.inc("context_compaction_reuses", 1)
            return out, True
        return body, False

    # First time crossing 92% threshold
    target = max(48000, est - char_limit + 48000)
    compacted, freed, _ = compact_context(body, state, target_free=target)
    return compacted, freed > 0


def clamp_reply_tokens_from_400(body: Dict[str, Any], raw_text: str, state: RuntimeState) -> Optional[Dict[str, Any]]:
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
    state.log(f"context-clamp: clamped max_tokens {cur_mt or 'default'} -> {avail}")
    return clamped


def recover_from_400(
    body: Dict[str, Any],
    raw_text: str,
    state: RuntimeState,
    allow_compact: bool = True,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Recover from HTTP 400 context-window errors: ALWAYS try reply-token clamp FIRST before compaction."""
    if not isinstance(body, dict):
        return None, False
    txt = raw_text or ""
    m = _CTX_MAX_REPLY_RE.search(txt)
    is_overflow = bool(_CTX_OVERFLOW_RE.search(txt))
    if not m and not is_overflow:
        return None, False
    avail = int(m.group(1)) if m else None
    # Step 1 (KV-preserving): ALWAYS attempt reply-token clamping first!
    if m:
        clamped = clamp_reply_tokens_from_400(body, txt, state)
        if clamped is not None:
            return clamped, False
    # Step 2 (fallback only if clamping wasn't applicable/sufficient): watermark-quantized compaction
    if allow_compact and state.cfg.context_compact and (is_overflow or (avail is not None and avail < 4096)):
        m_max = _CTX_MAX_LEN_RE.search(txt)
        m_ptok = _CTX_PROMPT_TOK_RE.search(txt)
        ctx_win = int(m_max.group(1)) if m_max else state.cfg.context_window
        ptok = int(m_ptok.group(1)) if m_ptok else ((ctx_win - avail) if avail is not None else 0)
        target_free = max(64000, max(16384, ptok - (ctx_win - 16384)) * 4) if ptok > 0 else 64000
        compacted, freed, _ = compact_context(body, state, target_free=target_free, allow_second_pass=True)
        if freed > 0:
            return compacted, True
    return None, False


def _detect_reasoning_loop(reas_tail: str) -> bool:
    """Detect pathological repetition loops in sliding window of reasoning_content."""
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


def _tail_from_parts(parts: List[str], max_chars: int = 3000) -> str:
    buf: List[str] = []
    n = 0
    for p in reversed(parts):
        buf.append(p)
        n += len(p)
        if n >= max_chars:
            break
    s = "".join(reversed(buf))
    return s[-max_chars:] if len(s) > max_chars else s


# ---------------------------------------------------------------------------
# Upstream SSE Collection, Real-Time LOOP_GUARD & Instant CancelGroup
# ---------------------------------------------------------------------------

class CancelGroup:
    """Coordinates instant TCP socket teardown of straggler parallel upstream lanes."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._conns: Set[Any] = set()

    def is_set(self) -> bool:
        return self.event.is_set()

    def register(self, conn: Any) -> bool:
        with self._lock:
            if self.event.is_set():
                self._close_conn(conn)
                return False
            self._conns.add(conn)
            return True

    def unregister(self, conn: Any) -> None:
        with self._lock:
            self._conns.discard(conn)

    @staticmethod
    def _close_conn(conn: Any) -> None:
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

    def cancel(self) -> None:
        with self._lock:
            self.event.set()
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            self._close_conn(conn)


def _open_conn(base_url: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    if parsed.scheme == "https":
        port = parsed.port or 443
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        port = parsed.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    base_path = parsed.path.rstrip("/")
    return conn, base_path


def upstream_stream_collect(
    base_url: str,
    path: str,
    body: Dict[str, Any],
    auth: str,
    state: RuntimeState,
    *,
    is_secondary: bool = False,
    cancel_group: Optional[CancelGroup] = None,
    _loop_retry: bool = False,
    _compact_retries: int = 0,
    _0079_retried: bool = False,
) -> Tuple[int, Dict[str, Any]]:
    """Call an upstream `/v1/chat/completions` via SSE (or JSON fallback) with:
    - Instant socket cancellation (`CancelGroup`),
    - Real-time `LOOP_GUARD` rumination abort + 1x retry at <= 12288 budget,
    - Automatic 0079 fallback if upstream rejects `reasoning_effort="auto"` / `adaptive_min_budget`,
    - Prefix-preserving Context Compaction & 400 reply-token clamp,
    - Hollow-stream rejection (returns 502 hollow_stream instead of silent 0-token 200).
    """
    if cancel_group is not None and cancel_group.is_set():
        return 499, {"cancelled": True}

    req_body = dict(body)
    req_body["stream"] = True
    req_body["stream_options"] = {"include_usage": True}

    state.metrics.inc("upstream_calls_secondary" if is_secondary else "upstream_calls_primary", 1)

    data = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
    hdrs = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
        "Connection": "close",
    }
    eff_auth = (f"Bearer {state.cfg.upstream_api_key}" if state.cfg.upstream_api_key else auth) or ""
    if eff_auth:
        hdrs["Authorization"] = eff_auth

    conn, base_path = _open_conn(base_url, state.cfg.upstream_timeout_s)
    loop_aborted = False
    loop_chars = 0
    sse_error: Optional[Dict[str, Any]] = None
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
            raw_txt = raw.decode("utf-8", "replace")
            # Runtime auto-fallback if upstream lacks 0079 adaptive effort support
            if (
                status in (400, 422)
                and not _0079_retried
                and (req_body.get("reasoning_effort") == "auto" or "adaptive_min_budget" in req_body)
                and _UNSUPPORTED_0079_RE.search(raw_txt)
            ):
                state.mark_0079_unsupported()
                fb = dict(body)
                min_b = fb.pop("adaptive_min_budget", None)
                fb["reasoning_effort"] = "max"
                if min_b is not None and "thinking_budget" not in fb:
                    fb["thinking_budget"] = int(min_b)
                return upstream_stream_collect(
                    base_url,
                    path,
                    fb,
                    auth,
                    state,
                    is_secondary=is_secondary,
                    cancel_group=cancel_group,
                    _loop_retry=_loop_retry,
                    _compact_retries=_compact_retries,
                    _0079_retried=True,
                )
            if status == 400 and _compact_retries < 3:
                recovered, _ = recover_from_400(req_body, raw_txt, state, allow_compact=(_compact_retries < 2))
                if recovered is not None:
                    return upstream_stream_collect(
                        base_url,
                        path,
                        recovered,
                        auth,
                        state,
                        is_secondary=is_secondary,
                        cancel_group=cancel_group,
                        _loop_retry=_loop_retry,
                        _compact_retries=_compact_retries + 1,
                        _0079_retried=_0079_retried,
                    )
            try:
                err_obj = json.loads(raw)
            except Exception:
                err_obj = {"error": {"message": raw_txt[:500]}}
            return status, err_obj

        if "text/event-stream" not in ctype:
            raw = resp.read()
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and (
                isinstance(parsed.get("error"), dict) or parsed.get("object") == "error"
            ):
                sse_error = parsed
            else:
                hollow, hreason = _is_hollow_completion(parsed)
                if hollow:
                    return 502, {"error": {"message": f"unified proxy: {hreason}", "type": "hollow_stream"}}
                return 200, parsed

        cid = None
        created = int(time.time())
        model = str(req_body.get("model") or "")
        role = "assistant"
        content_parts: List[str] = []
        reas_parts: List[str] = []
        reas_len = 0
        last_loop_check = 0
        finish_reason = None
        usage_obj = None
        lp_content: List[Any] = []
        lp_reasoning: List[Any] = []
        tc_map: Dict[int, Dict[str, Any]] = {}

        while sse_error is None:
            if cancel_group is not None and cancel_group.is_set():
                return 499, {"cancelled": True}
            raw_line = resp.readline()
            if not raw_line:
                break
            if cancel_group is not None and cancel_group.is_set():
                return 499, {"cancelled": True}
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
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
                cid = str(ev["id"])
            if ev.get("created"):
                created = int(ev["created"])
            if ev.get("model"):
                model = str(ev["model"])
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
                r_lp = (
                    lp.get("reasoning_content")
                    if isinstance(lp.get("reasoning_content"), list)
                    else lp.get("reasoning")
                )
                if isinstance(r_lp, list):
                    lp_reasoning.extend(r_lp)

            delta = ch0.get("delta") or {}
            if delta.get("role"):
                role = str(delta["role"])
            r_delta = delta.get("reasoning_content")
            if r_delta is None:
                r_delta = delta.get("reasoning")
            if isinstance(r_delta, str) and r_delta:
                reas_parts.append(r_delta)
                reas_len += len(r_delta)
                if (
                    state.cfg.loop_guard
                    and (not _loop_retry)
                    and reas_len >= 1500
                    and (reas_len - last_loop_check >= 256)
                ):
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
                    idx = int(tcd.get("index", pos))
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
            if not has_payload:
                return 502, {
                    "error": {
                        "message": f"unified proxy: upstream SSE closed with 0 tokens (hollow stream, finish_reason={finish_reason})",
                        "type": "hollow_stream",
                    }
                }
            msg: Dict[str, Any] = {"role": role, "content": "".join(content_parts)}
            if reas_parts:
                msg["reasoning_content"] = "".join(reas_parts)
            if tc_map:
                msg["tool_calls"] = [tc_map[k] for k in sorted(tc_map.keys())]
            choice_out: Dict[str, Any] = {
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason or ("tool_calls" if tc_map else "stop"),
            }
            if lp_content or lp_reasoning:
                lp_out: Dict[str, Any] = {}
                if lp_content:
                    lp_out["content"] = lp_content
                if lp_reasoning:
                    lp_out["reasoning_content"] = lp_reasoning
                choice_out["logprobs"] = lp_out
            out: Dict[str, Any] = {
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
        return 502, {"error": {"message": f"unified proxy: upstream {base_url} failed: {e}", "type": "upstream_exception"}}
    finally:
        if cancel_group is not None:
            cancel_group.unregister(conn)
        try:
            conn.close()
        except Exception:
            pass

    if sse_error is not None:
        if _compact_retries < 3:
            recovered, _ = recover_from_400(
                req_body, json.dumps(sse_error, ensure_ascii=False), state, allow_compact=(_compact_retries < 2)
            )
            if recovered is not None:
                return upstream_stream_collect(
                    base_url,
                    path,
                    recovered,
                    auth,
                    state,
                    is_secondary=is_secondary,
                    cancel_group=cancel_group,
                    _loop_retry=_loop_retry,
                    _compact_retries=_compact_retries + 1,
                    _0079_retried=_0079_retried,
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
        return err_status, sse_error

    if loop_aborted:
        state.metrics.inc("loop_guard_aborts", 1)
        state.log(f"loop-guard: aborted runaway reasoning loop at {loop_chars} chars -> retrying at <=12288")
        if cancel_group is not None and cancel_group.is_set():
            return 499, {"cancelled": True}
        retry_body = dict(body)
        cur_tb = int(retry_body.get("thinking_budget") or 0)
        new_tb = min(cur_tb if cur_tb > 0 else 16384, 12288)
        mt = int(retry_body.get("max_tokens") or retry_body.get("max_completion_tokens") or 0)
        if mt > 0 and new_tb >= mt:
            new_tb = max(1024, mt - 1024)
        retry_body["thinking_budget"] = new_tb
        retry_body["answer_max"] = min(state.cfg.tool_answer_max, max(1024, mt - new_tb) if mt > 0 else 8192)
        return upstream_stream_collect(
            base_url,
            path,
            retry_body,
            auth,
            state,
            is_secondary=is_secondary,
            cancel_group=cancel_group,
            _loop_retry=True,
            _compact_retries=_compact_retries,
            _0079_retried=_0079_retried,
        )

    return 502, {"error": {"message": "unified proxy: empty upstream stream", "type": "hollow_stream"}}


def upstream_simple_get(base_url: str, path: str, auth: str, state: RuntimeState, timeout: float = 30.0) -> Tuple[int, Any]:
    hdrs: Dict[str, str] = {}
    eff_auth = (f"Bearer {state.cfg.upstream_api_key}" if state.cfg.upstream_api_key else auth) or ""
    if eff_auth:
        hdrs["Authorization"] = eff_auth
    req = urllib.request.Request(base_url + path, headers=hdrs, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": {"message": raw[:500].decode("utf-8", "replace")}}
    except Exception as e:
        return 502, {"error": {"message": f"unified proxy: upstream GET failed: {e}"}}


# ---------------------------------------------------------------------------
# DeepConf, AST Syntax & Action Canonicalization
# ---------------------------------------------------------------------------

def _extract_lp_values(items: Any) -> List[float]:
    if not isinstance(items, list):
        return []
    vals: List[float] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        lp = it.get("logprob")
        if isinstance(lp, (int, float)) and math.isfinite(lp) and lp <= 0.0:
            vals.append(float(lp))
    return vals


def extract_deepconf_stats(ch: Dict[str, Any]) -> Dict[str, Optional[float]]:
    lp_obj = (ch or {}).get("logprobs")
    if not isinstance(lp_obj, dict):
        return {"r_mean": None, "r_tail512": None, "tail20": None, "p_ans": None}
    r_items = lp_obj.get("reasoning_content")
    if not isinstance(r_items, list):
        r_items = lp_obj.get("reasoning")
    r_vals = _extract_lp_values(r_items)
    c_vals = _extract_lp_values(lp_obj.get("content"))

    r_mean: Optional[float] = None
    r_tail512: Optional[float] = None
    tail20: Optional[float] = None
    if r_vals:
        r_mean = round(sum(r_vals) / len(r_vals), 4)
        t512 = r_vals[-512:]
        r_tail512 = round(sum(t512) / len(t512), 4)
        k = max(1, math.ceil(len(r_vals) * 0.20))
        tail20 = round(sum(r_vals[-k:]) / k, 4)
    elif c_vals:
        r_mean = round(sum(c_vals) / len(c_vals), 4)
        r_tail512 = r_mean
        k = max(1, math.ceil(len(c_vals) * 0.20))
        tail20 = round(sum(c_vals[-k:]) / k, 4)

    p_ans: Optional[float] = None
    if c_vals:
        tail_c = c_vals[-16:]
        p_ans = round(math.exp(sum(tail_c) / len(tail_c)), 4)

    return {"r_mean": r_mean, "r_tail512": r_tail512, "tail20": tail20, "p_ans": p_ans}


def _r_conf(c: Dict[str, Any]) -> Optional[float]:
    if c.get("r_mean") is not None and c.get("r_tail512") is not None:
        return 0.5 * (c["r_mean"] + c["r_tail512"])
    if c.get("r_mean") is not None:
        return c["r_mean"]
    return None


def check_python_code_syntax(content: str) -> Tuple[bool, Optional[str]]:
    if not content:
        return True, None
    if content.count("```") % 2 == 1:
        return False, "unclosed_code_fence"
    for lang, code in _CODE_FENCE_RE.findall(content):
        tag = (lang or "").strip().lower()
        is_py = tag in _PY_LANG_TAGS or (tag == "" and bool(_PY_START_RE.search(code)))
        if not is_py:
            continue
        stripped = code.strip()
        if not stripped:
            continue
        try:
            ast.parse(stripped)
        except SyntaxError as e:
            return False, f"SyntaxError: {e.msg}"
    return True, None


def _normalize_scalar(val: str) -> str:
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


def extract_vote_key(text: str) -> Optional[str]:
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


_SIMPLE_BASH_ARG_RE = re.compile(r"^[A-Za-z0-9_./:@%+,-]+$")
_LEADING_CD_AND_RE = re.compile(r"""^cd\s+(?:"[^"]+"|'[^']+'|[^\s;&|]+)\s*&&\s*(.+)$""")


def _normalize_bash_line(line: str) -> str:
    """Semantically normalize a single non-heredoc bash command line:
    - Strip trailing inline `# ...` comments outside quotes,
    - Collapse whitespace outside quotes,
    - Normalize single/double quotes on simple/literal arguments (preserving `$`/escapes),
    - Strip leading `cd <dir> && ` prefixes.
    """
    s = line.strip()
    if not s or s.startswith("#"):
        return ""

    # 1. Strip trailing bash `# comment` outside quotes
    in_s = False
    in_d = False
    esc = False
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\" and not in_s:
            esc = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            continue
        if ch == "#" and not in_s and not in_d and (i == 0 or s[i - 1].isspace()):
            s = s[:i].rstrip()
            break
    if not s:
        return ""

    # 2. Collapse whitespace outside quotes & normalize quotes on simple/literal args
    out: List[str] = []
    i = 0
    n = len(s)
    prev_space = False
    while i < n:
        ch = s[i]
        if ch in ("'", '"'):
            q = ch
            j = i + 1
            closed = False
            while j < n:
                if q == '"' and s[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if s[j] == q:
                    closed = True
                    break
                j += 1
            if closed:
                inner = s[i + 1 : j]
                prev_space = False
                if _SIMPLE_BASH_ARG_RE.match(inner):
                    out.append(inner)
                elif not any(c in inner for c in ("$", "`", "\\", '"', "'", "!")):
                    out.append(f'"{inner}"')
                else:
                    out.append(s[i : j + 1])
                i = j + 1
                continue
            out.append(ch)
            prev_space = False
            i += 1
        elif ch.isspace():
            if out and not prev_space:
                out.append(" ")
                prev_space = True
            i += 1
        else:
            out.append(ch)
            prev_space = False
            i += 1

    norm = "".join(out).strip()
    # 3. Strip leading `cd <dir> && ` prefixes (keep bare `cd <dir>` intact)
    while True:
        m = _LEADING_CD_AND_RE.match(norm)
        if not m:
            break
        rest = m.group(1).strip()
        if not rest:
            break
        norm = rest
    return norm


def normalize_bash_command(cmd: str) -> str:
    """Semantically canonicalize bash commands so functionally equivalent commands form Quorum-2,
    while preserving edit/heredoc payloads distinctly."""
    if not isinstance(cmd, str):
        return ""
    stripped = cmd.strip()
    if not stripped:
        return ""
    if _SUBMIT_MARKER_RE.search(stripped):
        return "SUBMIT"
    if "<<" in stripped:
        # Preserve heredoc content intact (hash payload to keep key bounded & exact)
        lines = [ln.rstrip() for ln in stripped.splitlines()]
        body = "\n".join(lines).strip()
        return "EDIT_HEREDOC:" + hashlib.sha256(body.encode("utf-8", "replace")).hexdigest()[:24]
    kept: List[str] = []
    for ln in stripped.splitlines():
        norm_ln = _normalize_bash_line(ln)
        if norm_ln:
            kept.append(norm_ln)
    joined = " ; ".join(kept)
    if len(joined) > 600:
        return joined[:200] + "#" + hashlib.sha256(joined.encode("utf-8", "replace")).hexdigest()[:20]
    return joined


def classify_bash_command(cmd: str, tool_name: str = "") -> str:
    """Classify a general agent action into: submit | poll | edit | test | read | other."""
    tname = (tool_name or "").strip().lower()
    if tname and _SUBMIT_TOOL_RE.match(tname):
        return "submit"
    s = (cmd or "").strip()
    if s and _SUBMIT_MARKER_RE.search(s):
        return "submit"
    if tname and _EDIT_TOOL_NAME_RE.search(tname) and tname not in ("bash", "shell", "sh", "run_command", "exec"):
        return "edit"
    if not s:
        if tname and _READ_TOOL_NAME_RE.search(tname):
            return "read"
        return "other"
    if _POLL_CMD_RE.match(s) or (_SLEEP_ANY_RE.search(s) and not _EDIT_CMD_RE.search(s) and not _TEST_CMD_RE.search(s)):
        return "poll"
    if _EDIT_CMD_RE.search(s):
        return "edit"
    if _TEST_CMD_RE.search(s):
        return "test"
    if _READ_CMD_RE.match(s):
        return "read"
    if tname and _READ_TOOL_NAME_RE.search(tname):
        return "read"
    return "other"


def extract_bash_from_message(msg: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], str]:
    """Extract (tool_name, command_str, kind) from an assistant message (tool_calls or text_bash)."""
    if not isinstance(msg, dict):
        return None, None, "other"
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        kinds: List[str] = []
        cmds: List[str] = []
        first_name: Optional[str] = None
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if not first_name and name:
                first_name = name
            parsed, _ = repair_tool_call_json(fn.get("arguments"))
            cmd = ""
            if isinstance(parsed, dict):
                for key in ("command", "cmd", "script", "bash", "input"):
                    if isinstance(parsed.get(key), str) and parsed[key].strip():
                        cmd = parsed[key].strip()
                        break
            cmds.append(cmd)
            kinds.append(classify_bash_command(cmd, name))
        # Priority: submit > edit > test > poll > read > other
        for prio in ("submit", "edit", "test", "poll", "read"):
            if prio in kinds:
                idx = kinds.index(prio)
                return first_name, cmds[idx], prio
        return first_name, (cmds[0] if cmds else ""), "other"

    content = _msg_text(msg)
    if content:
        if _SUBMIT_MARKER_RE.search(content):
            return "text_bash", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "submit"
        blocks = _BASH_FENCE_RE.findall(content)
        if blocks:
            cmd = blocks[-1].strip()
            return "text_bash", cmd, classify_bash_command(cmd)
    return None, None, "other"


def canonicalize_tool_calls(tool_calls: Any) -> Tuple[bool, Optional[str], Optional[List[Dict[str, Any]]]]:
    """Validate, lightly repair JSON args if benign, and canonicalize OpenAI tool_calls.

    Returns (all_valid, action_key, repaired_tool_calls_or_none).
    """
    if not isinstance(tool_calls, list) or not tool_calls:
        return False, None, None
    norm: List[Tuple[str, Any]] = []
    repaired_list: Optional[List[Dict[str, Any]]] = None
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            return False, None, None
        fn = tc.get("function")
        if not isinstance(fn, dict):
            return False, None, None
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return False, None, None
        parsed, was_repaired = repair_tool_call_json(fn.get("arguments"))
        if parsed is None:
            return False, None, None
        if was_repaired:
            if repaired_list is None:
                repaired_list = [dict(x) for x in tool_calls]
            ntc = dict(tc)
            nfn = dict(fn)
            nfn["arguments"] = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            ntc["function"] = nfn
            repaired_list[idx] = ntc

        # Normalize bash-like commands cleanly so whitespace/comment diffs merge
        norm_args: Any = parsed
        if name.strip().lower() in ("bash", "shell", "sh", "run_command", "exec"):
            cmd = None
            cmd_key = None
            for k in ("command", "cmd", "script"):
                if isinstance(parsed.get(k), str):
                    cmd = parsed[k]
                    cmd_key = k
                    break
            if cmd is not None and cmd_key is not None:
                if not cmd.strip():
                    return False, None, None
                ncmd = normalize_bash_command(cmd)
                if ncmd == "SUBMIT":
                    return True, "SUBMIT", repaired_list
                norm_args = dict(parsed)
                norm_args[cmd_key] = ncmd
        elif _SUBMIT_TOOL_RE.match(name.strip()):
            return True, "SUBMIT", repaired_list
        norm.append((name.strip(), norm_args))
    try:
        return True, "TC:" + json.dumps(norm, sort_keys=True, separators=(",", ":")), repaired_list
    except Exception:
        return False, None, None


# ---------------------------------------------------------------------------
# Agent Mode Detection & 4-Tier Turn Router (Purely General Signals)
# ---------------------------------------------------------------------------

def is_agent_mode(body: Dict[str, Any]) -> Tuple[bool, str]:
    """Detect whether request is an agentic coding/tool loop vs non-tool chat.

    Returns (is_agent, output_format) where output_format in {'tool_calls', 'text_bash', 'chat'}.
    """
    tools = body.get("tools")
    if isinstance(tools, list) and len(tools) > 0 and body.get("tool_choice") != "none":
        return True, "tool_calls"

    msgs = body.get("messages") or []
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False, "chat"

    # Check if system/user prompt explicitly uses text-bash agent protocol (e.g. mini-swe-agent text mode)
    first_texts = " ".join(_msg_text(m) for m in msgs[:2] if isinstance(m, dict))
    if _SUBMIT_MARKER_RE.search(first_texts):
        return True, "text_bash"

    # Multi-turn fenced-bash assistant + returncode observation loop
    has_asst_bash = False
    has_rc_obs = False
    for m in msgs[1:]:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        txt = _msg_text(m)
        if role == "assistant" and _BASH_FENCE_RE.search(txt):
            has_asst_bash = True
        elif role in ("user", "tool") and (_ZERO_EXIT_RE.search(txt) or _NONZERO_EXIT_RE.search(txt)):
            has_rc_obs = True
    if has_asst_bash and has_rc_obs:
        return True, "text_bash"

    return False, "chat"


def _parse_returncode(text: str) -> Optional[int]:
    if not text:
        return None
    # Try JSON first (mini-swe-agent v2.4.6 sends {"returncode": 0, "output": "..."})
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                for k in ("returncode", "exit_code", "exitCode"):
                    if isinstance(obj.get(k), int):
                        return int(obj[k])
        except Exception:
            pass
    m_nz = _NONZERO_EXIT_RE.search(text)
    if m_nz:
        nums = re.findall(r"-?\d+", m_nz.group(0))
        if nums:
            return int(nums[-1])
        return 1
    if _ZERO_EXIT_RE.search(text):
        return 0
    return None


def _is_hard_failure_obs(text: str) -> bool:
    if not text:
        return False
    rc = _parse_returncode(text)
    if rc is not None and rc != 0:
        return True
    return bool(_HARD_FAILURE_RE.search(text))


def _is_soft_error_obs(text: str) -> bool:
    if not text or _is_hard_failure_obs(text):
        return False
    return bool(_SOFT_ERROR_RE.search(text))


def _error_signature(text: str) -> Optional[str]:
    if not _is_hard_failure_obs(text) and not _is_soft_error_obs(text):
        return None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if _HARD_FAILURE_RE.search(ln) or _SOFT_ERROR_RE.search(ln):
            return re.sub(r"\s+", " ", ln)[:160]
    return re.sub(r"\s+", " ", text.strip()[-160:])


@dataclasses.dataclass
class TurnSignals:
    tier: int  # 0, 1, or 2 (3 is triggered post-gen on submit candidate)
    tier_name: str  # "tier0", "tier1", "tier2"
    reason: str
    assistant_turns: int
    last_rc: Optional[int]
    has_hard_fail: bool
    has_soft_error: bool
    has_clean_exit: bool
    has_edit_in_history: bool
    verified_since_last_edit: bool
    dirty_shim_flag: bool
    last_cmd_kind: str
    consecutive_poll_turns: int
    recent_poll_turns: int
    recent_fail_streak: int
    repeated_cmd_or_error: bool
    last_failed_cmds: Set[str]


def classify_agent_turn(messages: List[Dict[str, Any]], cfg: UnifiedProxyConfig) -> TurnSignals:
    """Classify an agentic conversation turn into Tier 0, Tier 1, or Tier 2 using 100% general signals."""
    assistant_turns = 0
    has_edit_in_history = False
    verified_since_last_edit = False
    dirty_shim_flag = False
    last_cmd_kind = "none"
    cmd_history: List[Tuple[str, str]] = []  # (norm_cmd, kind)
    last_failed_cmds: Set[str] = set()
    obs_texts: List[str] = []
    err_sigs: List[Optional[str]] = []

    msgs = messages or []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if not isinstance(m, dict):
            i += 1
            continue
        role = m.get("role")
        if role == "assistant":
            assistant_turns += 1
            _, cmd, kind = extract_bash_from_message(m)
            last_cmd_kind = kind
            norm_cmd = normalize_bash_command(cmd or "")
            cmd_history.append((norm_cmd, kind))
            if cmd and _DIRTY_SHIM_RE.search(cmd):
                dirty_shim_flag = True
            if kind == "edit":
                has_edit_in_history = True
                verified_since_last_edit = False

            # Gather immediately following observation(s)
            j = i + 1
            obs_chunk: List[str] = []
            while j < len(msgs):
                nm = msgs[j]
                if not isinstance(nm, dict):
                    j += 1
                    continue
                nrole = nm.get("role")
                if nrole == "tool" or (nrole == "user" and assistant_turns >= 1 and j == i + 1):
                    obs_chunk.append(_msg_text(nm))
                    j += 1
                    if nrole == "user":
                        break
                else:
                    break
            if obs_chunk:
                combined = "\n".join(obs_chunk)
                obs_texts.append(combined)
                fail = _is_hard_failure_obs(combined)
                err_sigs.append(_error_signature(combined))
                if fail and norm_cmd and norm_cmd != "SUBMIT":
                    last_failed_cmds.add(norm_cmd)
                if kind == "test" and not fail and not _is_soft_error_obs(combined):
                    rc_v = _parse_returncode(combined)
                    if rc_v is None or rc_v == 0:
                        if has_edit_in_history:
                            verified_since_last_edit = True
                        if dirty_shim_flag and rc_v == 0:
                            # Clean build/test alone doesn't erase /tmp shim red flag!
                            pass
            i = j if j > i + 1 else i + 1
        else:
            i += 1

    last_obs = obs_texts[-1] if obs_texts else ""
    last_rc = _parse_returncode(last_obs) if last_obs else None
    has_hard_fail = _is_hard_failure_obs(last_obs)
    has_soft_error = _is_soft_error_obs(last_obs)
    has_clean_exit = bool(
        last_obs
        and not has_hard_fail
        and not has_soft_error
        and (last_rc == 0 or _ZERO_EXIT_RE.search(last_obs) or bool(last_obs.strip()))
    )

    # Consecutive trailing poll/sleep turns & total polls in last 8 assistant turns (catches interleaved loops!)
    consecutive_poll_turns = 0
    for _, kind in reversed(cmd_history):
        if kind == "poll":
            consecutive_poll_turns += 1
        else:
            break
    recent_poll_turns = sum(1 for _, kind in cmd_history[-8:] if kind == "poll")

    # Consecutive trailing failure observations
    recent_fail_streak = 0
    for txt in reversed(obs_texts):
        if _is_hard_failure_obs(txt):
            recent_fail_streak += 1
        else:
            break

    # Repeated command or repeated error across last 2-3 turns
    recent_cmds = [c for c, _ in cmd_history[-3:] if c]
    repeated_cmd = len(recent_cmds) >= 2 and (len(recent_cmds) != len(set(recent_cmds)))
    recent_errs = [e for e in err_sigs[-3:] if e]
    repeated_err = len(recent_errs) >= 2 and (len(recent_errs) != len(set(recent_errs)))
    repeated_cmd_or_error = repeated_cmd or repeated_err

    # --- Tier 2 (Critical / High-Uncertainty -> Proactive Consensus) ---
    if has_hard_fail and has_edit_in_history:
        tier, tname, reason = 2, "tier2", "post_edit_failure"
    elif consecutive_poll_turns >= 2:
        tier, tname, reason = 2, "tier2", "consecutive_poll_loop"
    elif recent_poll_turns >= 2:
        tier, tname, reason = 2, "tier2", "interleaved_poll_loop"
    elif repeated_cmd_or_error:
        tier, tname, reason = 2, "tier2", "stuck_repeated_cmd_or_error"
    elif assistant_turns >= cfg.late_turn_threshold and has_edit_in_history:
        tier, tname, reason = 2, "tier2", "late_trajectory_wrapup"
    elif recent_fail_streak >= 2:
        tier, tname, reason = 2, "tier2", "consecutive_failures"
    # --- Tier 0 (Routine / Clean Inspection -> N=1 low floor, DeepConf suppressed) ---
    elif (
        assistant_turns >= 1
        and has_clean_exit
        and last_cmd_kind in ("read", "poll")
        and assistant_turns < cfg.late_turn_threshold
    ):
        tier, tname, reason = 0, "tier0", "clean_routine_inspection"
    # --- Tier 1 (Standard Investigation / Normal Edit / Turn 0) ---
    else:
        if assistant_turns == 0:
            reason = "initial_turn"
        elif last_cmd_kind == "edit":
            reason = "post_edit_clean"
        elif last_cmd_kind == "test":
            reason = "post_test_clean"
        elif has_hard_fail:
            reason = "pre_edit_failure"
        elif has_soft_error:
            reason = "soft_error"
        else:
            reason = "standard_turn"
        tier, tname = 1, "tier1"

    return TurnSignals(
        tier=tier,
        tier_name=tname,
        reason=reason,
        assistant_turns=assistant_turns,
        last_rc=last_rc,
        has_hard_fail=has_hard_fail,
        has_soft_error=has_soft_error,
        has_clean_exit=has_clean_exit,
        has_edit_in_history=has_edit_in_history,
        verified_since_last_edit=verified_since_last_edit,
        dirty_shim_flag=dirty_shim_flag,
        last_cmd_kind=last_cmd_kind,
        consecutive_poll_turns=consecutive_poll_turns,
        recent_poll_turns=recent_poll_turns,
        recent_fail_streak=recent_fail_streak,
        repeated_cmd_or_error=repeated_cmd_or_error,
        last_failed_cmds=last_failed_cmds,
    )


def apply_kv_safe_effort(
    req: Dict[str, Any],
    tier: int,
    state: RuntimeState,
) -> Dict[str, Any]:
    """Apply KV-prefix-invariant reasoning effort & budget controls for an agent turn.

    CRITICAL KV INVARIANT:
    - With 0079 enabled: ALWAYS sends `reasoning_effort="auto"` across all tiers, varying only
      `adaptive_min_budget` (`1024` / `4096` / `8192`).
    - With 0079 disabled (v6o fallback): ALWAYS sends `reasoning_effort="max"` across all tiers,
      varying only `thinking_budget` (`1024` / `4096` / `TOOL_THINK_BUDGET`).
    """
    out = dict(req)
    cfg = state.cfg
    max_tok = int(out.get("max_tokens") or out.get("max_completion_tokens") or 0)
    out.pop("max_completion_tokens", None)
    if max_tok > 0:
        out["max_tokens"] = max_tok

    if state.engine_has_0079():
        out["reasoning_effort"] = "auto"
        out.pop("thinking_budget", None)
        if tier == 0:
            out["adaptive_min_budget"] = cfg.tier0_budget
        elif tier == 1:
            out["adaptive_min_budget"] = cfg.tier1_budget
        else:
            out["adaptive_min_budget"] = cfg.tier2_min_budget
    else:
        out["reasoning_effort"] = "max"
        out.pop("adaptive_min_budget", None)
        if tier == 0:
            tb = cfg.tier0_budget
        elif tier == 1:
            tb = cfg.tier1_budget
        else:
            tb = (
                min(max_tok - cfg.tool_answer_max, cfg.tool_think_budget)
                if max_tok >= 24576
                else cfg.tool_think_budget
            )
        if max_tok > 0 and tb >= max_tok:
            tb = max(256, max_tok - 1024)
        out["thinking_budget"] = tb
        if "answer_max" not in out:
            out["answer_max"] = min(cfg.tool_answer_max, max(512, max_tok - tb)) if max_tok > 0 else cfg.tool_answer_max
    return out


# ---------------------------------------------------------------------------
# Candidate Evaluation, Scoring, Quorum-2 & Action Arbiter
# ---------------------------------------------------------------------------

def _query_agent_candidate(
    *,
    source_name: str,
    base_url: str,
    model_override: str,
    is_secondary: bool,
    req_template: Dict[str, Any],
    auth: str,
    state: RuntimeState,
    output_format: str,
    tools_required: bool,
    caller_want_logprobs: bool,
    cancel_group: Optional[CancelGroup] = None,
    temperature: Optional[float] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    r = dict(req_template)
    if model_override:
        r["model"] = model_override
    if temperature is not None:
        r["temperature"] = temperature
    if seed is not None:
        r["seed"] = int(seed)
    else:
        r.pop("seed", None)
    r["logprobs"] = True

    code, j = upstream_stream_collect(
        base_url,
        "/v1/chat/completions",
        r,
        auth,
        state,
        is_secondary=is_secondary,
        cancel_group=cancel_group,
    )
    if code in (400, 422) and "logprob" in str(j).lower() and not caller_want_logprobs:
        r.pop("logprobs", None)
        code, j = upstream_stream_collect(
            base_url,
            "/v1/chat/completions",
            r,
            auth,
            state,
            is_secondary=is_secondary,
            cancel_group=cancel_group,
        )
    if code != 200:
        return {"code": code, "j": j, "source": source_name, "is_secondary": is_secondary}

    ch = (j.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    cont = msg.get("content") or ""
    reas = msg.get("reasoning_content") or msg.get("reasoning") or ""
    tcs = msg.get("tool_calls") or []
    fin = ch.get("finish_reason")
    u = j.get("usage") or {}
    ptok = int(u.get("prompt_tokens") or 0)
    ctok = int(u.get("completion_tokens") or 0)
    cached_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    rtok = int(
        (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        or u.get("reasoning_tokens")
        or ctok
    )

    dc = extract_deepconf_stats(ch)
    tc_valid, tc_key, repaired_tcs = canonicalize_tool_calls(tcs)
    if repaired_tcs is not None:
        j = json.loads(json.dumps(j))
        j["choices"][0]["message"]["tool_calls"] = repaired_tcs
        msg = j["choices"][0]["message"]
        tcs = repaired_tcs

    _, cmd_str, action_kind = extract_bash_from_message(msg)
    norm_cmd = normalize_bash_command(cmd_str or "")
    is_submit = action_kind == "submit" or tc_key == "SUBMIT"

    if output_format == "tool_calls":
        if tc_valid:
            key = tc_key
            valid_action = True
        elif (not tcs) and cont.strip() and (not tools_required):
            key = "SUBMIT" if is_submit else ("TXT:" + re.sub(r"\s+", " ", cont.strip())[:400])
            valid_action = True
        else:
            key = None
            valid_action = False
    else:
        # text_bash agent format
        if is_submit:
            key = "SUBMIT"
            valid_action = True
        elif cmd_str and cmd_str.strip():
            key = "BASH:" + norm_cmd
            valid_action = True
        elif cont.strip():
            key = "TXT:" + re.sub(r"\s+", " ", cont.strip())[:400]
            valid_action = True
        else:
            key = None
            valid_action = False

    # Check inline python syntax if candidate has fenced python code
    syntax_ok, _ = check_python_code_syntax(cont) if cont else (True, None)
    capped = fin == "length"
    panic = "Budget reached" in reas
    natural = (fin in ("tool_calls", "stop")) and (not capped)
    uncertain = bool(
        (dc["r_mean"] is not None and dc["r_mean"] < state.cfg.dc_mean_thr)
        or (dc["r_tail512"] is not None and dc["r_tail512"] < state.cfg.dc_tail_thr)
    )

    return {
        "code": 200,
        "source": source_name,
        "is_secondary": is_secondary,
        "j": j,
        "ptok": ptok,
        "ctok": ctok,
        "cached_tokens": cached_tok,
        "rtok": rtok,
        "fin": fin,
        "content": cont,
        "reasoning": reas,
        "has_tcs": bool(tcs),
        "tc_valid": tc_valid,
        "valid_action": valid_action,
        "syntax_error": not syntax_ok,
        "key": key,
        "cmd": cmd_str or "",
        "norm_cmd": norm_cmd,
        "action_kind": action_kind,
        "is_submit": is_submit,
        "natural": natural,
        "panic": panic,
        "capped": capped,
        "uncertain": uncertain,
        "r_mean": dc["r_mean"],
        "r_tail512": dc["r_tail512"],
        "tail20": dc["tail20"],
        "p_ans": dc["p_ans"],
        "weight": 0.0,
        "penalized": False,
        "penalty_reason": "",
    }


def _apply_agent_penalties_and_weights(
    cands: List[Dict[str, Any]],
    signals: TurnSignals,
    state: RuntimeState,
    output_format: str,
) -> None:
    """Compute DeepConf weights with Anti-Repeat and Anti-Poll penalties."""
    cfg = state.cfg
    clean_confs = [
        _r_conf(c)
        for c in cands
        if c.get("valid_action") and c.get("natural") and (not c.get("panic")) and _r_conf(c) is not None
    ]
    max_rc = max(clean_confs) if clean_confs else None

    for c in cands:
        if not c.get("valid_action") or c.get("syntax_error"):
            c["weight"] = 0.001
            continue
        tc_mult = 1.0 if (output_format != "tool_calls" or c.get("tc_valid")) else 0.60
        if c.get("natural") and (not c.get("panic")):
            rc = _r_conf(c)
            dc_w = max(0.05, math.exp(cfg.dc_beta * (rc - max_rc))) if (rc is not None and max_rc is not None) else 1.0
            ans_mod = (0.85 + 0.15 * c["p_ans"]) if c.get("p_ans") is not None else 1.0
            base_w = dc_w * ans_mod * tc_mult
        elif c.get("natural") and c.get("panic"):
            base_w = 0.25 * tc_mult
        else:
            base_w = 0.10 * tc_mult

        # Anti-repeat penalty: penalize repeating an already-failed exact command
        norm_cmd = c.get("norm_cmd") or ""
        if norm_cmd and norm_cmd != "SUBMIT" and norm_cmd in signals.last_failed_cmds:
            base_w *= cfg.anti_repeat_penalty
            if not c.get("penalized"):
                state.metrics.inc("anti_repeat_penalties", 1)
            c["penalized"] = True
            c["penalty_reason"] = (c.get("penalty_reason") + "+anti_repeat").lstrip("+")

        # Anti-poll penalty: strongly penalize (0.01x) when >=2 polls occurred in last 8 turns,
        # or 0.05x when immediately following a poll turn
        if c.get("action_kind") == "poll" and (signals.recent_poll_turns >= 2 or signals.consecutive_poll_turns >= 1):
            mult = cfg.active_poll_penalty if signals.recent_poll_turns >= 2 else cfg.anti_poll_penalty
            base_w *= mult
            if not c.get("penalized"):
                state.metrics.inc("anti_poll_penalties", 1)
            c["penalized"] = True
            c["penalty_reason"] = (c.get("penalty_reason") + "+anti_poll").lstrip("+")

        c["weight"] = round(base_w, 6)


def _is_quorum_eligible(c: Dict[str, Any], signals: TurnSignals) -> bool:
    if not (c.get("valid_action") and c.get("natural") and (not c.get("panic")) and c.get("key") is not None):
        return False
    if c.get("syntax_error"):
        return False
    # Never let a penalized repeat/poll candidate trigger early Quorum-2 commit!
    norm_cmd = c.get("norm_cmd") or ""
    if norm_cmd and norm_cmd != "SUBMIT" and norm_cmd in signals.last_failed_cmds:
        return False
    if (signals.consecutive_poll_turns >= 1 or signals.recent_poll_turns >= 2) and c.get("action_kind") == "poll":
        return False
    return True


def _run_action_arbiter(
    messages: List[Dict[str, Any]],
    cands: List[Dict[str, Any]],
    auth: str,
    base_model: str,
    state: RuntimeState,
) -> Optional[int]:
    """Isolated lightweight tie-breaker when consensus candidates split cleanly without Quorum-2."""
    valid_idxs = [i for i, c in enumerate(cands) if c.get("valid_action") and c.get("natural")]
    if len(valid_idxs) < 2:
        return None

    # Build bounded context (<10K chars)
    orig_task = ""
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "user":
            orig_task = _msg_text(m)[:3500]
            break
    tail_ctx_parts: List[str] = []
    for m in (messages or [])[-4:]:
        if isinstance(m, dict):
            role = m.get("role", "")
            txt = _msg_text(m)[:1200]
            if txt:
                tail_ctx_parts.append(f"[{role}] {txt}")

    parts = [f"USER TASK:\n{orig_task}\n\nRECENT CONTEXT:\n" + "\n".join(tail_ctx_parts) + "\n"]
    for pos, idx in enumerate(valid_idxs, 1):
        c = cands[idx]
        cmd_desc = c.get("cmd") or (c.get("content") or "")[:600]
        pen = f" [PENALIZED:{c['penalty_reason']}]" if c.get("penalized") else ""
        parts.append(f"=== CANDIDATE {pos} (source={c.get('source')}{pen}) ===\n{cmd_desc[:1500]}\n")
    parts.append(f"Select the single best next action. End with: CHOICE: <1..{len(valid_idxs)}>")

    arb_url = state.cfg.secondary_backend if state.cfg.has_dual_checkpoint else state.cfg.backend
    arb_is_sec = state.cfg.has_dual_checkpoint
    arb_model = (
        state.cfg.secondary_backend_model if (arb_is_sec and state.cfg.secondary_backend_model)
        else (state.cfg.backend_model or base_model)
    )
    req: Dict[str, Any] = {
        "model": arb_model,
        "messages": [
            {"role": "system", "content": _ACTION_ARBITER_SYS},
            {"role": "user", "content": "\n".join(parts)},
        ],
        "reasoning_effort": "max",
        "thinking_budget": state.cfg.arbiter_budget,
        "max_tokens": state.cfg.arbiter_max_tokens,
        "temperature": 0.0,
    }
    state.metrics.inc("arbiter_calls", 1)
    code, j = upstream_stream_collect(arb_url, "/v1/chat/completions", req, auth, state, is_secondary=arb_is_sec)
    if code != 200 and arb_is_sec:
        # Failover to primary
        req["model"] = state.cfg.backend_model or base_model
        code, j = upstream_stream_collect(state.cfg.backend, "/v1/chat/completions", req, auth, state, is_secondary=False)
    if code != 200:
        return None
    txt = (((j.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    m = re.findall(r"(?i)CHOICE\s*[:：]\s*\*?\*?(?:CANDIDATE\s*)?(\d+)\b", txt)
    if m:
        num = int(m[-1])
        if 1 <= num <= len(valid_idxs):
            return valid_idxs[num - 1]
    return None


def _select_agent_winner(
    cands: List[Dict[str, Any]],
    signals: TurnSignals,
    messages: List[Dict[str, Any]],
    auth: str,
    base_model: str,
    state: RuntimeState,
    output_format: str,
    allow_arbiter: Optional[bool] = None,
) -> Tuple[Dict[str, Any], str]:
    """Select best agent candidate using penalized DeepConf weights, Quorum-2, and optional Arbiter.

    In v6.2, `allow_arbiter` defaults to `state.cfg.allow_arbiter` (`False` by default) so 3-way
    splits resolve in 0.00s via deterministic composite scoring without an extra LLM call.
    """
    _apply_agent_penalties_and_weights(cands, signals, state, output_format)
    eff_allow_arbiter = state.cfg.allow_arbiter if allow_arbiter is None else bool(allow_arbiter)

    by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, c in enumerate(cands):
        k = c["key"] if c.get("key") is not None else f"INVALID:{idx}"
        by_key[k].append(c)

    # Check if there is a non-penalized quorum (>=2)
    valid_quorums = [
        (k, grp)
        for k, grp in by_key.items()
        if not k.startswith("INVALID:") and len(grp) >= 2 and any(not c.get("penalized") for c in grp)
    ]
    if valid_quorums:
        valid_quorums.sort(
            key=lambda kv: (
                sum(1 for c in kv[1] if not c.get("penalized")),
                round(sum(c["weight"] for c in kv[1]), 6),
                len(kv[1]),
                max((_r_conf(c) for c in kv[1] if _r_conf(c) is not None), default=-9.9),
            ),
            reverse=True,
        )
        win_grp = valid_quorums[0][1]
        winner = max(
            win_grp,
            key=lambda c: (
                0 if c.get("penalized") else 1,
                1 if (c.get("valid_action") and c.get("natural")) else 0,
                c["weight"],
                _r_conf(c) if _r_conf(c) is not None else -9.9,
                -c["rtok"],
            ),
        )
        return winner, f"quorum:{len(win_grp)}/{len(cands)}"

    # No quorum: only invoke Action Arbiter if explicitly enabled (`ALLOW_ARBITER=1`)
    distinct_valid = [
        grp[0]
        for k, grp in by_key.items()
        if not k.startswith("INVALID:") and any(c.get("valid_action") and c.get("natural") and not c.get("penalized") for c in grp)
    ]
    if eff_allow_arbiter and len(distinct_valid) >= 3:
        arb_idx = _run_action_arbiter(messages, cands, auth, base_model, state)
        if arb_idx is not None:
            return cands[arb_idx], f"arbiter:{arb_idx + 1}/{len(cands)}"

    # 0.00s deterministic composite scoring (ZERO extra LLM call):
    # valid non-empty tool/bash action > non-poll > non-repeat > clean finish > higher logprob/weight > shorter reasoning
    def _det_score(c: Dict[str, Any]):
        valid = 1 if (c.get("valid_action") and not c.get("syntax_error")) else 0
        has_action = 1 if (c.get("has_tcs") or bool((c.get("cmd") or "").strip())) else 0
        non_poll = 0 if c.get("action_kind") == "poll" else 1
        non_repeat = 0 if ("anti_repeat" in (c.get("penalty_reason") or "")) else 1
        non_penalized = 0 if c.get("penalized") else 1
        clean_finish = 1 if (c.get("natural") and not c.get("panic")) else 0
        conf = _r_conf(c) if _r_conf(c) is not None else -9.9
        stop_ok = 1 if c.get("fin") in ("tool_calls", "stop") else 0
        return (
            valid,
            has_action,
            non_poll,
            non_repeat,
            non_penalized,
            clean_finish,
            c.get("weight", 0.0),
            conf,
            stop_ok,
            -c.get("rtok", 0),
        )

    winner = max(cands, key=_det_score)
    return winner, f"weighted:1/{len(cands)}"


# ---------------------------------------------------------------------------
# Tier 3 — General Pre-Submit Adversarial Audit & Verification Gate
# ---------------------------------------------------------------------------

def _detect_bash_tool_schema(tools: Any) -> Tuple[str, str]:
    """Inspect caller's `tools` list to find the exact bash/shell tool name and command parameter key."""
    if isinstance(tools, list):
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") or {}
            name = str(fn.get("name") or "").strip()
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            if name.lower() in ("bash", "shell", "sh", "run_command", "exec", "terminal"):
                for k in ("command", "cmd", "script", "bash", "input"):
                    if k in props:
                        return name, k
                if props:
                    return name, next(iter(props.keys()))
                return name, "command"
        # Fallback to first tool if it has a command-like property
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") or {}
            name = str(fn.get("name") or "").strip()
            props = (fn.get("parameters") or {}).get("properties") or {}
            for k in ("command", "cmd", "script"):
                if k in props:
                    return name, k
    return "bash", "command"


_GIT_DIFF_CMD_RE = re.compile(r"(?i)\bgit\s+(?:diff|show|status)\b")


def _extract_turn_pairs(messages: List[Dict[str, Any]]) -> List[Tuple[int, str, str, str]]:
    """Extract ordered (turn_idx, cmd_or_text, kind, observation_text) pairs from agent conversation."""
    pairs: List[Tuple[int, str, str, str]] = []
    msgs = messages or []
    i = 0
    turn_idx = 0
    while i < len(msgs):
        m = msgs[i]
        if not isinstance(m, dict):
            i += 1
            continue
        if m.get("role") == "assistant":
            turn_idx += 1
            _, cmd, kind = extract_bash_from_message(m)
            action_txt = (cmd or _msg_text(m) or "").strip()
            j = i + 1
            obs_parts: List[str] = []
            while j < len(msgs):
                nm = msgs[j]
                if not isinstance(nm, dict):
                    j += 1
                    continue
                nrole = nm.get("role")
                if nrole == "tool" or (nrole == "user" and turn_idx >= 1 and j == i + 1):
                    obs_parts.append(_msg_text(nm))
                    j += 1
                    if nrole == "user":
                        break
                else:
                    break
            pairs.append((turn_idx, action_txt, kind, "\n".join(obs_parts).strip()))
            i = j if j > i + 1 else i + 1
        else:
            i += 1
    return pairs


def _build_presubmit_audit_prompt(
    messages: List[Dict[str, Any]],
    signals: TurnSignals,
    submit_cand: Dict[str, Any],
) -> str:
    """Build a diff-aware, strictly bounded (~14K chars) general pre-submission audit prompt.

    Preserves the full original user task prompt intact and extracts actual code diffs/edit commands,
    recent test/verification outputs, and dirty-workspace/shim flags.
    """
    orig_req = ""
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "user":
            orig_req = _msg_text(m)[:6000]
            break

    pairs = _extract_turn_pairs(messages or [])
    edit_turns = [p for p in pairs if p[2] == "edit"]
    last_edit_turn = edit_turns[-1][0] if edit_turns else 0
    test_turns = [p for p in pairs if p[2] == "test"]
    tests_after_edit = [p for p in test_turns if p[0] > last_edit_turn]
    diff_turns = [p for p in pairs if _GIT_DIFF_CMD_RE.search(p[1]) and p[3]]
    dirty_cmds = [f"T{t}: {cmd[:240]}" for (t, cmd, _, _) in pairs if cmd and _DIRTY_SHIM_RE.search(cmd)]

    flags = [
        f"assistant_turns={signals.assistant_turns}",
        f"has_edit_in_history={signals.has_edit_in_history}",
        f"edit_count={len(edit_turns)}",
        f"verified_since_last_edit={signals.verified_since_last_edit}",
        f"unverified_edit={bool(signals.has_edit_in_history and not signals.verified_since_last_edit)}",
        f"tests_after_last_edit={len(tests_after_edit)}",
        f"has_git_diff_in_history={bool(diff_turns)}",
        f"dirty_shim_red_flag={signals.dirty_shim_flag}",
        f"last_returncode={signals.last_rc}",
    ]

    # 1. Actual code diffs & edit commands (budget ~5,000 chars)
    diff_sections: List[str] = []
    diff_budget = 5000
    diff_used = 0
    # Prefer the most recent substantial `git diff` output first
    full_diffs = [p for p in diff_turns if ("diff --git" in p[3] or "@@" in p[3] or "+++" in p[3])]
    last_diff_turn = 0
    if full_diffs:
        dt, dcmd, _, dobs = full_diffs[-1]
        last_diff_turn = dt
        snip = f"[T{dt} {dcmd[:120]}]\n{dobs[:3500]}"
        diff_sections.append(snip)
        diff_used += len(snip)
    elif diff_turns:
        dt, dcmd, _, dobs = diff_turns[-1]
        last_diff_turn = dt
        snip = f"[T{dt} {dcmd[:120]}]\n{dobs[:1500]}"
        diff_sections.append(snip)
        diff_used += len(snip)

    # Add edit commands (prioritize edits after last git diff, or most recent edits if no git diff)
    edits_to_show = [p for p in edit_turns if p[0] > last_diff_turn] if last_diff_turn else edit_turns[-6:]
    if not edits_to_show and edit_turns:
        edits_to_show = edit_turns[-3:]
    for et, ecmd, _, eobs in reversed(edits_to_show):
        e_rc = _parse_returncode(eobs)
        rc_tag = f" rc={e_rc}" if e_rc is not None else ""
        snip = f"[T{et} EDIT{rc_tag}]\n{ecmd[:1200]}"
        if diff_used + len(snip) > diff_budget:
            rem = diff_budget - diff_used
            if rem >= 250:
                diff_sections.append(snip[:rem])
                diff_used += rem
            break
        diff_sections.append(snip)
        diff_used += len(snip)

    if not diff_sections:
        diff_sections.append("(No git diff or edit commands recorded in conversation.)")

    # 2. Recent test & verification outputs (budget ~3,200 chars)
    test_sections: List[str] = []
    test_budget = 3200
    test_used = 0
    for tt, tcmd, _, tobs in reversed(test_turns[-4:]):
        rel = "AFTER_LAST_EDIT" if tt > last_edit_turn else "BEFORE_LAST_EDIT"
        t_rc = _parse_returncode(tobs)
        obs_body = tobs if len(tobs) <= 900 else (tobs[:350] + "\n...[trimmed]...\n" + tobs[-500:])
        snip = f"[T{tt} TEST ({rel}, rc={t_rc})] {tcmd[:260]}\n{obs_body}"
        if test_used + len(snip) > test_budget:
            rem = test_budget - test_used
            if rem >= 200:
                test_sections.append(snip[:rem])
                test_used += rem
            break
        test_sections.append(snip)
        test_used += len(snip)
    test_sections.reverse()
    if not test_sections:
        test_sections.append("(No test/build command detected in conversation.)")

    # 3. Immediate recent turns tail (budget ~1,400 chars)
    recent_lines: List[str] = []
    tail_budget = 1400
    tail_used = 0
    for t_idx, cmd, kind, obs in pairs[-3:]:
        snip = f"[T{t_idx}:{kind}] {cmd[:240]}\n  obs: {obs[:240]}"
        if tail_used + len(snip) > tail_budget:
            break
        recent_lines.append(snip)
        tail_used += len(snip)

    dirty_block = ""
    if dirty_cmds:
        dirty_block = "\nDIRTY/SHIM RED-FLAG COMMANDS:\n" + "\n".join(dirty_cmds[-3:]) + "\n"

    sub_preview = (submit_cand.get("cmd") or submit_cand.get("content") or "")[:400]
    return (
        f"ORIGINAL USER REQUEST:\n{orig_req}\n\n"
        f"AUTOMATED VERIFICATION SIGNALS:\n" + ", ".join(flags) + "\n"
        f"{dirty_block}\n"
        f"CODE DIFFS & EDIT COMMANDS:\n" + "\n\n".join(diff_sections) + "\n\n"
        f"RECENT TEST & VERIFICATION OUTPUTS:\n" + "\n\n".join(test_sections) + "\n\n"
        f"IMMEDIATE RECENT TURNS:\n" + "\n".join(recent_lines) + "\n\n"
        f"PROPOSED SUBMISSION ACTION:\n{sub_preview}\n\n"
        "Respond with `VERDICT: APPROVE` if ready to submit, or `VERDICT: INTERCEPT: <reason>` with ONE ```bash ... ``` verification/fix command."
    )


def _parse_audit_decision(text: str) -> Tuple[bool, str, Optional[str]]:
    """Parse auditor text into (should_intercept, reason, bash_cmd_or_none)."""
    if not text or not text.strip():
        return False, "empty_audit", None
    stripped = text.strip()

    # Check explicit VERDICT: APPROVE / VERDICT: INTERCEPT lines first
    m_verdict = re.search(r"(?im)^\s*(?:[`*_#\s]*)(?:VERDICT\s*[:：]\s*)?(APPROVE|VERIFIED_OK|INTERCEPT)\b(.*)$", stripped)
    if m_verdict:
        vword = m_verdict.group(1).upper()
        if vword in ("APPROVE", "VERIFIED_OK"):
            return False, "approved", None
    else:
        first_line = stripped.splitlines()[0].strip()
        norm_first = re.sub(r"^[`*_#\s]+|[`*_.,!?:;\s]+$", "", first_line).upper()
        if norm_first.startswith("APPROVE") or norm_first == "VERIFIED_OK":
            return False, "approved", None

    if "INTERCEPT" not in stripped.upper():
        return False, "no_intercept_signal", None

    # Extract concrete bash command
    bash_blocks = _BASH_FENCE_RE.findall(stripped)
    cmd = bash_blocks[-1].strip() if bash_blocks else ""
    if not cmd:
        return False, "intercept_missing_cmd", None
    if _SUBMIT_MARKER_RE.search(cmd):
        return False, "intercept_cmd_was_submit", None
    reason_m = re.search(r"(?i)(?:VERDICT\s*[:：]\s*)?INTERCEPT\s*[:：\-]\s*(.+)", stripped)
    reason = reason_m.group(1).strip()[:200] if reason_m else "pre-submit verification gap"
    return True, reason, cmd


def _build_intercept_completion(
    *,
    orig_submit_j: Dict[str, Any],
    req_model: str,
    tools: Any,
    output_format: str,
    audit_reason: str,
    audit_cmd: str,
) -> Dict[str, Any]:
    """Construct a format-safe OpenAI completion for an intercepted submit turn."""
    out = json.loads(json.dumps(orig_submit_j))
    out["model"] = req_model
    ch0 = (out.get("choices") or [{}])[0]

    if output_format == "tool_calls":
        tool_name, arg_key = _detect_bash_tool_schema(tools)
        args_json = json.dumps({arg_key: audit_cmd}, ensure_ascii=False, separators=(",", ":"))
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": args_json},
                }
            ],
        }
        ch0["message"] = msg
        ch0["finish_reason"] = "tool_calls"
    else:
        msg = {
            "role": "assistant",
            "content": f"Before submitting, let me verify: {audit_reason}\n\n```bash\n{audit_cmd}\n```",
        }
        ch0["message"] = msg
        ch0["finish_reason"] = "stop"

    out["choices"] = [ch0]
    return out


def run_presubmit_audit_gate(
    *,
    winner: Dict[str, Any],
    body: Dict[str, Any],
    signals: TurnSignals,
    output_format: str,
    auth: str,
    base_model: str,
    state: RuntimeState,
) -> Tuple[Dict[str, Any], str]:
    """Tier 3 Pre-Submit Adversarial Audit Gate. Returns (final_completion_dict, audit_status)."""
    cfg = state.cfg
    if not cfg.presubmit_audit_enable:
        return winner["j"], "disabled"

    state.metrics.inc_map("tier_counts", "tier3", 1)
    fp = conversation_fingerprint(body.get("messages") or [])
    prior_intercepts = state.intercepts.get(fp)
    if prior_intercepts >= cfg.presubmit_max_intercepts:
        state.metrics.inc("presubmit_cap_bypasses", 1)
        state.log(f"tier3 presubmit: cap reached ({prior_intercepts}/{cfg.presubmit_max_intercepts}) -> allowing submit")
        return winner["j"], f"cap_bypass:{prior_intercepts}"

    state.metrics.inc("presubmit_audits", 1)
    audit_prompt = _build_presubmit_audit_prompt(body.get("messages") or [], signals, winner)

    # On 6000 dual-checkpoint, prefer Secondary for true cross-model review!
    prefer_sec = cfg.has_dual_checkpoint
    audit_url = cfg.secondary_backend if prefer_sec else cfg.backend
    audit_model = (
        cfg.secondary_backend_model if (prefer_sec and cfg.secondary_backend_model)
        else (cfg.backend_model or base_model)
    )
    audit_req: Dict[str, Any] = {
        "model": audit_model,
        "messages": [
            {"role": "system", "content": _PRESUBMIT_AUDIT_SYS},
            {"role": "user", "content": audit_prompt},
        ],
        "reasoning_effort": "max",
        "thinking_budget": cfg.presubmit_audit_budget,
        "max_tokens": cfg.presubmit_audit_max_tokens,
        "temperature": 0.0,
    }
    code, j = upstream_stream_collect(audit_url, "/v1/chat/completions", audit_req, auth, state, is_secondary=prefer_sec)
    if code != 200 and prefer_sec:
        state.metrics.inc("backend_failovers", 1)
        audit_req["model"] = cfg.backend_model or base_model
        code, j = upstream_stream_collect(cfg.backend, "/v1/chat/completions", audit_req, auth, state, is_secondary=False)

    if code != 200:
        state.metrics.inc("presubmit_approvals", 1)
        return winner["j"], "audit_error_passthrough"

    txt = (((j.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    should_intercept, reason, cmd = _parse_audit_decision(txt)
    if not should_intercept or not cmd:
        state.metrics.inc("presubmit_approvals", 1)
        return winner["j"], f"approved:{reason}"

    new_count = state.intercepts.increment(fp)
    state.metrics.inc("presubmit_intercepts", 1)
    state.log(f"tier3 presubmit: INTERCEPT #{new_count}/{cfg.presubmit_max_intercepts} ({reason}) -> {cmd[:120]}")
    intercepted_j = _build_intercept_completion(
        orig_submit_j=winner["j"],
        req_model=str(body.get("model") or base_model),
        tools=body.get("tools"),
        output_format=output_format,
        audit_reason=reason,
        audit_cmd=cmd,
    )
    return intercepted_j, f"intercepted#{new_count}:{reason}"


# ---------------------------------------------------------------------------
# Agentic 4-Tier Orchestrator
# ---------------------------------------------------------------------------

def _run_tier2_consensus_5090(
    *,
    req_template: Dict[str, Any],
    existing_c1: Optional[Dict[str, Any]],
    signals: TurnSignals,
    output_format: str,
    tools_required: bool,
    caller_want_logprobs: bool,
    auth: str,
    state: RuntimeState,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Shared-KV N=3 parallel consensus with Quorum-2 Early Cancel (5090 & single-backend 6000)."""
    cfg = state.cfg
    cands: List[Dict[str, Any]] = []
    clean_by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    if existing_c1 is not None and existing_c1.get("code") == 200:
        cands.append(existing_c1)
        if _is_quorum_eligible(existing_c1, signals):
            clean_by_key[existing_c1["key"]].append(existing_c1)

    target_n = max(2, cfg.consensus_n_5090)
    needed = max(1, target_n - len(cands))
    temps = cfg.consensus_temps or (0.6, 0.7, 0.8)

    q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    cg = CancelGroup() if cfg.quorum_cancel else None
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=needed)

    def _worker(lane_idx: int) -> None:
        try:
            temp = temps[(len(cands) + lane_idx) % len(temps)]
            seed = (uuid.uuid4().int & 0x7FFFFFFF) or (lane_idx + 1)
            res = _query_agent_candidate(
                source_name=cfg.backend_name,
                base_url=cfg.backend,
                model_override=cfg.backend_model,
                is_secondary=False,
                req_template=req_template,
                auth=auth,
                state=state,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                cancel_group=cg,
                temperature=temp,
                seed=seed,
            )
        except Exception as e:
            res = {"code": 502, "source": cfg.backend_name, "j": {"error": {"message": f"worker error: {e}"}}}
        q.put(res)

    for idx in range(needed):
        ex.submit(_worker, idx)

    quorum_cancelled = False
    remaining = needed
    try:
        while remaining > 0:
            c = q.get()
            remaining -= 1
            if c.get("code") == 200:
                cands.append(c)
                if cfg.quorum_cancel and _is_quorum_eligible(c, signals):
                    clean_by_key[c["key"]].append(c)
                    if len(clean_by_key[c["key"]]) >= 2:
                        if remaining > 0:
                            quorum_cancelled = True
                            state.metrics.inc("quorum2_early_cancels", 1)
                            if cg is not None:
                                cg.cancel()
                        break
    finally:
        if cg is not None and quorum_cancelled:
            cg.cancel()
        ex.shutdown(wait=not quorum_cancelled, cancel_futures=True)

    return cands, quorum_cancelled


def _run_tier2_consensus_6000_dual(
    *,
    req_template: Dict[str, Any],
    existing_c1: Optional[Dict[str, Any]],
    signals: TurnSignals,
    output_format: str,
    tools_required: bool,
    caller_want_logprobs: bool,
    auth: str,
    state: RuntimeState,
) -> Tuple[List[Dict[str, Any]], str]:
    """Heterogeneous Dual-Checkpoint A+B -> fast-commit on agreement (N=2) -> A2 (N=3 Q2) -> +B2 (N=4)."""
    cfg = state.cfg
    cands: List[Dict[str, Any]] = []
    temps = cfg.consensus_temps or (0.6, 0.7, 0.8)

    # Wave 1: Primary (A) + Secondary (B) in parallel (or just B if A=existing_c1 already ran)
    if existing_c1 is not None and existing_c1.get("code") == 200:
        cands.append(existing_c1)
        c_b = _query_agent_candidate(
            source_name=cfg.secondary_backend_name,
            base_url=cfg.secondary_backend,
            model_override=cfg.secondary_backend_model,
            is_secondary=True,
            req_template=req_template,
            auth=auth,
            state=state,
            output_format=output_format,
            tools_required=tools_required,
            caller_want_logprobs=caller_want_logprobs,
            temperature=temps[0],
            seed=(uuid.uuid4().int & 0x7FFFFFFF) or 2,
        )
        if c_b.get("code") == 200:
            cands.append(c_b)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(
                _query_agent_candidate,
                source_name=cfg.backend_name,
                base_url=cfg.backend,
                model_override=cfg.backend_model,
                is_secondary=False,
                req_template=req_template,
                auth=auth,
                state=state,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                temperature=temps[0],
                seed=(uuid.uuid4().int & 0x7FFFFFFF) or 1,
            )
            fb = ex.submit(
                _query_agent_candidate,
                source_name=cfg.secondary_backend_name,
                base_url=cfg.secondary_backend,
                model_override=cfg.secondary_backend_model,
                is_secondary=True,
                req_template=req_template,
                auth=auth,
                state=state,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                temperature=temps[0],
                seed=(uuid.uuid4().int & 0x7FFFFFFF) or 2,
            )
            ca, cb = fa.result(), fb.result()
            if ca.get("code") == 200:
                cands.append(ca)
            if cb.get("code") == 200:
                cands.append(cb)

    if len(cands) == 0:
        return cands, "dual_failed"

    # Check instant N=2 heterogeneous agreement (50% cheaper than N=4!)
    if (
        len(cands) == 2
        and _is_quorum_eligible(cands[0], signals)
        and _is_quorum_eligible(cands[1], signals)
        and cands[0]["key"] == cands[1]["key"]
    ):
        state.metrics.inc("dual_fast_agreements", 1)
        return cands, "dual_fast_agree_n2"

    # Disagreement (or one failed/penalized) -> Wave 2: A2 first (Quorum-2 early stop at N=3)
    state.metrics.inc("dual_escalations", 1)
    c_a2 = _query_agent_candidate(
        source_name=cfg.backend_name,
        base_url=cfg.backend,
        model_override=cfg.backend_model,
        is_secondary=False,
        req_template=req_template,
        auth=auth,
        state=state,
        output_format=output_format,
        tools_required=tools_required,
        caller_want_logprobs=caller_want_logprobs,
        temperature=temps[1 % len(temps)],
        seed=(uuid.uuid4().int & 0x7FFFFFFF) or 3,
    )
    if c_a2.get("code") == 200:
        cands.append(c_a2)

    # Check Quorum-2 after A2 (early stop -> skips B2!)
    elig_counts: Dict[str, int] = defaultdict(int)
    for c in cands:
        if _is_quorum_eligible(c, signals):
            elig_counts[c["key"]] += 1
    if any(v >= 2 for v in elig_counts.values()):
        state.metrics.inc("quorum2_early_cancels", 1)
        return cands, "dual_quorum2_n3"

    # Still split -> spawn B2 (N=4)
    c_b2 = _query_agent_candidate(
        source_name=cfg.secondary_backend_name,
        base_url=cfg.secondary_backend,
        model_override=cfg.secondary_backend_model,
        is_secondary=True,
        req_template=req_template,
        auth=auth,
        state=state,
        output_format=output_format,
        tools_required=tools_required,
        caller_want_logprobs=caller_want_logprobs,
        temperature=temps[2 % len(temps)],
        seed=(uuid.uuid4().int & 0x7FFFFFFF) or 4,
    )
    if c_b2.get("code") == 200:
        cands.append(c_b2)
    return cands, "dual_wave2_n4"


def handle_agent_request(
    body: Dict[str, Any],
    base_model: str,
    output_format: str,
    auth: str,
    state: RuntimeState,
) -> Tuple[int, Dict[str, Any]]:
    """Unified 4-Tier Agentic Turn Router & Consensus Orchestrator."""
    t0 = time.time()
    cfg = state.cfg
    state.metrics.inc("agent_requests", 1)
    caller_want_logprobs = bool(body.get("logprobs"))
    messages = body.get("messages") or []
    tool_choice = body.get("tool_choice")
    tools_required = bool(body.get("tools")) and (tool_choice == "required" or isinstance(tool_choice, dict))

    signals = classify_agent_turn(messages, cfg)
    state.metrics.inc_map("tier_counts", signals.tier_name, 1)

    req_base = dict(body, model=base_model, stream=False)
    req_base.pop("stream_options", None)
    req_base, _ = maybe_compact_proactive(req_base, state)
    req_eff = apply_kv_safe_effort(req_base, signals.tier, state)

    cands: List[Dict[str, Any]] = []
    route_tag = f"{signals.tier_name}:{signals.reason}"

    if signals.tier in (0, 1):
        # N=1 Fast/Standard Path
        c1 = _query_agent_candidate(
            source_name=cfg.backend_name,
            base_url=cfg.backend,
            model_override=cfg.backend_model,
            is_secondary=False,
            req_template=req_eff,
            auth=auth,
            state=state,
            output_format=output_format,
            tools_required=tools_required,
            caller_want_logprobs=caller_want_logprobs,
        )
        # Failover to secondary if primary returned 5xx/connection error in dual mode
        if c1["code"] != 200 and cfg.has_dual_checkpoint and _is_transient_failure(c1["code"], c1["j"]):
            state.metrics.inc("backend_failovers", 1)
            c1 = _query_agent_candidate(
                source_name=cfg.secondary_backend_name,
                base_url=cfg.secondary_backend,
                model_override=cfg.secondary_backend_model,
                is_secondary=True,
                req_template=req_eff,
                auth=auth,
                state=state,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
            )
        if c1["code"] != 200:
            return c1["code"], c1["j"]
        cands.append(c1)

        if signals.tier == 0:
            # Tier 0: Suppress DeepConf/Consensus fanouts!
            bad_output = (not c1["valid_action"]) or (c1["capped"] and not c1["content"].strip() and not c1["has_tcs"])
            if bad_output:
                # 1x clean retry with Tier-1 budget (still KV-safe!)
                state.metrics.inc("tier0_hollow_retries", 1)
                retry_req = apply_kv_safe_effort(req_base, 1, state)
                c_retry = _query_agent_candidate(
                    source_name=cfg.backend_name,
                    base_url=cfg.backend,
                    model_override=cfg.backend_model,
                    is_secondary=False,
                    req_template=retry_req,
                    auth=auth,
                    state=state,
                    output_format=output_format,
                    tools_required=tools_required,
                    caller_want_logprobs=caller_want_logprobs,
                    seed=(uuid.uuid4().int & 0x7FFFFFFF) or 9,
                )
                if c_retry["code"] == 200:
                    cands.append(c_retry)
                route_tag = "tier0_clean_retry"
            else:
                if cfg.tier0_suppress_deepconf and (c1["uncertain"] or c1["rtok"] >= cfg.tier1_escalate_rtok):
                    state.metrics.inc("tier0_deepconf_suppressed", 1)
                    route_tag = "tier0_deepconf_suppressed"
                else:
                    route_tag = "tier0_fast_path"
        else:
            # Tier 1: Post-hoc escalation ONLY on severe low-confidence / empty / invalid / deep-think
            esc_reason = None
            if not c1["valid_action"]:
                esc_reason = "tier1_invalid_action"
            elif c1["capped"] or c1["panic"]:
                esc_reason = "tier1_capped_or_panic"
            elif c1["uncertain"]:
                esc_reason = "tier1_low_confidence"
            elif c1["rtok"] >= cfg.tier1_escalate_rtok:
                esc_reason = "tier1_deep_think"

            if esc_reason is not None:
                state.metrics.inc_map("escalations_by_reason", esc_reason, 1)
                crit_req = apply_kv_safe_effort(req_base, 2, state)
                if cfg.has_dual_checkpoint:
                    cands, dtag = _run_tier2_consensus_6000_dual(
                        req_template=crit_req,
                        existing_c1=c1,
                        signals=signals,
                        output_format=output_format,
                        tools_required=tools_required,
                        caller_want_logprobs=caller_want_logprobs,
                        auth=auth,
                        state=state,
                    )
                    route_tag = f"tier1_escalated:{esc_reason}:{dtag}"
                else:
                    cands, qcancel = _run_tier2_consensus_5090(
                        req_template=crit_req,
                        existing_c1=c1,
                        signals=signals,
                        output_format=output_format,
                        tools_required=tools_required,
                        caller_want_logprobs=caller_want_logprobs,
                        auth=auth,
                        state=state,
                    )
                    route_tag = f"tier1_escalated:{esc_reason}:{'q2' if qcancel else 'n3'}"
            else:
                route_tag = "tier1_fast_path"
    else:
        # Tier 2: Proactive Consensus!
        state.metrics.inc_map("escalations_by_reason", f"tier2_{signals.reason}", 1)
        if cfg.has_dual_checkpoint:
            cands, dtag = _run_tier2_consensus_6000_dual(
                req_template=req_eff,
                existing_c1=None,
                signals=signals,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                auth=auth,
                state=state,
            )
            route_tag = f"tier2:{signals.reason}:{dtag}"
        else:
            cands, qcancel = _run_tier2_consensus_5090(
                req_template=req_eff,
                existing_c1=None,
                signals=signals,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                auth=auth,
                state=state,
            )
            route_tag = f"tier2:{signals.reason}:{'q2' if qcancel else 'n3'}"

    if not cands:
        return 502, {"error": {"message": "unified proxy: all agent consensus candidates failed"}}

    if len(cands) == 1:
        _apply_agent_penalties_and_weights(cands, signals, state, output_format)
        winner = cands[0]
        vote_tag = "single"
    else:
        winner, vote_tag = _select_agent_winner(
            cands,
            signals,
            messages,
            auth,
            base_model,
            state,
            output_format,
            allow_arbiter=(cfg.allow_arbiter and signals.tier >= 1),
        )

    # Active Poll-Loop Breaker (Anti-sleep starvation):
    # If >=2 sleep/poll turns occurred in the last 8 assistant turns AND the winning candidate is STILL
    # a pure sleep/poll command, run max 1x fast low-latency constrained non-poll retry (100% model-authored).
    if (
        cfg.poll_loop_breaker
        and signals.recent_poll_turns >= 2
        and winner.get("action_kind") == "poll"
    ):
        pb_req = apply_kv_safe_effort(req_base, 0, state)
        pb_mt = int(pb_req.get("max_tokens") or 0)
        pb_tb = cfg.poll_breaker_budget
        if pb_mt > 0 and pb_tb >= pb_mt:
            pb_tb = max(256, pb_mt - 512)
        pb_req["thinking_budget"] = pb_tb
        pb_msgs = list(pb_req.get("messages") or [])
        pb_msgs.append({"role": "user", "content": _POLL_BREAKER_MSG})
        pb_req["messages"] = pb_msgs
        state.log(
            f"poll-loop-breaker: recent_poll_turns={signals.recent_poll_turns} -> "
            f"running 1x constrained non-poll retry (thinking_budget={pb_tb})"
        )
        c_pb = _query_agent_candidate(
            source_name=cfg.backend_name,
            base_url=cfg.backend,
            model_override=cfg.backend_model,
            is_secondary=False,
            req_template=pb_req,
            auth=auth,
            state=state,
            output_format=output_format,
            tools_required=tools_required,
            caller_want_logprobs=caller_want_logprobs,
            seed=(uuid.uuid4().int & 0x7FFFFFFF) or 77,
        )
        if c_pb.get("code") == 200:
            cands.append(c_pb)
            if c_pb.get("valid_action") and c_pb.get("action_kind") != "poll":
                winner = c_pb
                vote_tag = f"{vote_tag}+poll_breaker"
                state.metrics.inc("poll_loop_breaks", 1)

    state.metrics.inc_map("winner_sources", str(winner.get("source") or cfg.backend_name), 1)

    # Tier 3: Pre-Submit Adversarial Audit Gate (runs whenever selected candidate proposes submission!)
    audit_status = "none"
    final_j = winner["j"]
    if winner.get("is_submit"):
        final_j, audit_status = run_presubmit_audit_gate(
            winner=winner,
            body=body,
            signals=signals,
            output_format=output_format,
            auth=auth,
            base_model=base_model,
            state=state,
        )

    out = json.loads(json.dumps(final_j))
    out["model"] = body.get("model", base_model)
    if not caller_want_logprobs:
        for ch in out.get("choices") or []:
            if isinstance(ch, dict):
                ch.pop("logprobs", None)

    sum_ptok = sum(c.get("ptok", 0) for c in cands)
    sum_ctok = sum(c.get("ctok", 0) for c in cands)
    sum_cached = sum(c.get("cached_tokens", 0) for c in cands)
    sum_rtok = sum(c.get("rtok", 0) for c in cands)
    state.metrics.add_usage(sum_ptok, sum_cached, sum_ctok, sum_rtok)

    out["usage"] = {
        "prompt_tokens": sum_ptok,
        "completion_tokens": sum_ctok,
        "total_tokens": sum_ptok + sum_ctok,
        "prompt_tokens_details": {"cached_tokens": sum_cached},
        "completion_tokens_details": {"reasoning_tokens": sum_rtok},
    }
    out["unified_meta"] = {
        "version": "v6.2",
        "profile": cfg.profile,
        "engine_has_0079": state.engine_has_0079(),
        "tier": signals.tier,
        "route": route_tag,
        "vote": vote_tag,
        "audit": audit_status,
        "n_samples": len(cands),
        "winner_source": winner.get("source"),
        "wall_s": round(time.time() - t0, 3),
    }
    return 200, out


# ---------------------------------------------------------------------------
# Non-Tool / General Chat & Reasoning Mode (Dual-Gated v2 + Auto + run_python)
# ---------------------------------------------------------------------------

def _auto_print_last_expr(code: str) -> str:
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


def exec_python_sandbox(code: str, timeout_s: int = 15) -> Tuple[bool, str]:
    """Isolated Python 3 execution for non-tool run_python verification."""
    def _limits() -> None:
        cpu = max(3, timeout_s - 1)
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        except Exception:
            pass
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
            out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
            if not out.strip():
                out = f"(no output, exit_code={proc.returncode})"
            elif proc.returncode != 0:
                out += f"\n(exit_code={proc.returncode})"
        except subprocess.TimeoutExpired:
            ok, out = False, f"TIMEOUT after {timeout_s}s"
        except Exception as e:
            ok, out = False, f"SANDBOX_ERROR: {type(e).__name__}: {e}"
    if len(out) > 4000:
        out = out[:3600] + "\n...[truncated]...\n" + out[-350:]
    return ok, out


def _inject_py_system(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = json.loads(json.dumps(messages or []))
    for m in out:
        if isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), str):
            m["content"] = m["content"] + _PY_TOOL_ADDENDUM
            return out
    out.insert(0, {"role": "system", "content": _PY_TOOL_ADDENDUM.strip()})
    return out


def _query_nontool_candidate(
    *,
    source_name: str,
    base_url: str,
    model_override: str,
    is_secondary: bool,
    req_template: Dict[str, Any],
    auth: str,
    state: RuntimeState,
    caller_want_logprobs: bool,
    use_py: bool = False,
    cancel_group: Optional[CancelGroup] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    msgs = _inject_py_system(req_template.get("messages") or []) if use_py else json.loads(json.dumps(req_template.get("messages") or []))
    max_turns = state.cfg.nontool_py_max_turns if use_py else 1
    tot_ptok = 0
    tot_ctok = 0
    tot_cached = 0
    tot_rtok = 0
    n_tools = 0
    n_tools_ok = 0
    last_j: Dict[str, Any] = {}
    last_ch: Dict[str, Any] = {}
    last_cont = ""
    last_reas = ""
    last_fin = None

    for turn in range(1, max_turns + 1):
        r = dict(req_template)
        if model_override:
            r["model"] = model_override
        r["messages"] = msgs
        if seed is not None:
            r["seed"] = int(seed) + turn - 1
        else:
            r.pop("seed", None)
        if use_py:
            r["tools"] = _PY_TOOLS
            if turn == max_turns:
                r["tool_choice"] = "none"
                msgs.append({
                    "role": "user",
                    "content": "No more tool calls remain. Output ONLY your clean final answer now.",
                })
                r["messages"] = msgs
        else:
            r.pop("tools", None)
        r["logprobs"] = True

        code, j = upstream_stream_collect(
            base_url, "/v1/chat/completions", r, auth, state, is_secondary=is_secondary, cancel_group=cancel_group
        )
        if code in (400, 422) and "logprob" in str(j).lower() and not caller_want_logprobs:
            r.pop("logprobs", None)
            code, j = upstream_stream_collect(
                base_url, "/v1/chat/completions", r, auth, state, is_secondary=is_secondary, cancel_group=cancel_group
            )
        if code != 200:
            return {"code": code, "j": j, "source": source_name, "is_secondary": is_secondary}

        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        u = j.get("usage") or {}
        tot_ptok += int(u.get("prompt_tokens") or 0)
        tot_ctok += int(u.get("completion_tokens") or 0)
        tot_cached += int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        tot_rtok += int(
            (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
            or u.get("reasoning_tokens")
            or int(u.get("completion_tokens") or 0)
        )
        last_j = j
        last_ch = ch
        last_cont = msg.get("content") or ""
        last_reas = msg.get("reasoning_content") or msg.get("reasoning") or ""
        last_fin = ch.get("finish_reason")
        tcs = msg.get("tool_calls") or []

        if use_py and tcs and turn < max_turns:
            asst_msg: Dict[str, Any] = {"role": "assistant", "tool_calls": tcs}
            if last_cont:
                asst_msg["content"] = last_cont
            if last_reas:
                asst_msg["reasoning_content"] = last_reas
            msgs.append(asst_msg)
            for idx, tc in enumerate(tcs):
                n_tools += 1
                tc_id = tc.get("id") or f"call_{turn}_{idx}"
                fn = tc.get("function") or {}
                if fn.get("name") == "run_python":
                    parsed, _ = repair_tool_call_json(fn.get("arguments"))
                    py_code = parsed.get("code", "") if isinstance(parsed, dict) else ""
                    if isinstance(py_code, str) and py_code.strip():
                        ok_py, tool_out = exec_python_sandbox(py_code, timeout_s=state.cfg.nontool_py_timeout_s)
                    else:
                        ok_py, tool_out = False, "ERROR: empty code"
                else:
                    ok_py, tool_out = False, f"ERROR: unknown tool {fn.get('name')!r}"
                if ok_py:
                    n_tools_ok += 1
                msgs.append({"role": "tool", "tool_call_id": tc_id, "content": tool_out})
            continue
        break

    dc = extract_deepconf_stats(last_ch)
    syntax_ok, syntax_err = check_python_code_syntax(last_cont) if last_cont else (True, None)
    has_content = bool(last_cont.strip())
    natural = (last_fin == "stop") and has_content
    finished_valid = has_content and (last_fin != "length") and syntax_ok
    hedging = bool(has_content and _HEDGING_RE.search(last_cont))
    return {
        "code": 200,
        "source": source_name,
        "is_secondary": is_secondary,
        "j": last_j,
        "content": last_cont,
        "reasoning": last_reas,
        "fin": last_fin,
        "ptok": tot_ptok,
        "ctok": tot_ctok,
        "cached_tokens": tot_cached,
        "rtok": tot_rtok,
        "key": extract_vote_key(last_cont),
        "r_mean": dc["r_mean"],
        "r_tail512": dc["r_tail512"],
        "tail20": dc["tail20"],
        "p_ans": dc["p_ans"],
        "syntax_error": not syntax_ok,
        "syntax_err": syntax_err,
        "hedging": hedging,
        "natural": natural,
        "finished_valid": finished_valid,
        "py_verified": bool(use_py and n_tools_ok >= 1 and natural),
        "n_tools": n_tools,
        "weight": 0.0,
    }


def _nontool_needs_escalation(c: Dict[str, Any], state: RuntimeState, is_low_probe: bool = False) -> List[str]:
    cfg = state.cfg
    reasons: List[str] = []
    if c.get("fin") == "length":
        reasons.append("truncated_length")
    if not (c.get("content") or "").strip():
        reasons.append("empty_content")
    if c.get("syntax_error"):
        reasons.append("python_syntax_error")
    if c.get("hedging"):
        reasons.append("hedging")
    conf_thr = cfg.nontool_low_conf_thr if is_low_probe else cfg.dc_mean_thr
    if c.get("r_mean") is not None and c["r_mean"] < conf_thr:
        reasons.append("low_confidence")
    elif c.get("r_tail512") is not None and c["r_tail512"] < cfg.dc_tail_thr:
        reasons.append("low_tail_confidence")
    if c.get("rtok", 0) >= cfg.nontool_fast_rtok:
        reasons.append("high_reasoning_tokens")
    return reasons


def _select_nontool_winner(cands: List[Dict[str, Any]], state: RuntimeState) -> Tuple[Dict[str, Any], str]:
    cfg = state.cfg
    valid_pool = [c for c in cands if c.get("finished_valid")]
    pool = valid_pool if valid_pool else [c for c in cands if (c.get("content") or "").strip()]
    if not pool:
        pool = cands

    clean_confs = [_r_conf(c) for c in pool if _r_conf(c) is not None]
    max_rc = max(clean_confs) if clean_confs else None
    for c in cands:
        if not c.get("finished_valid"):
            c["weight"] = 0.001
            continue
        rc = _r_conf(c)
        dc_w = max(0.05, math.exp(cfg.dc_beta * (rc - max_rc))) if (rc is not None and max_rc is not None) else 1.0
        py_mult = 1.35 if c.get("py_verified") else 1.0
        c["weight"] = round(dc_w * py_mult, 4)

    by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in pool:
        if c.get("key") is not None:
            by_key[c["key"]].append(c)

    quorums = [grp for grp in by_key.values() if len(grp) >= 2]
    if quorums:
        quorums.sort(
            key=lambda g: (len(g), sum(c["weight"] for c in g), max((_r_conf(c) for c in g if _r_conf(c) is not None), default=-9.9)),
            reverse=True,
        )
        grp = quorums[0]
        best = max(grp, key=lambda c: (1 if c.get("py_verified") else 0, c["weight"], _r_conf(c) if _r_conf(c) is not None else -9.9))
        return best, f"quorum:{len(grp)}/{len(cands)}"

    def _rk(c: Dict[str, Any]):
        rc = _r_conf(c)
        return (
            1 if c.get("finished_valid") else 0,
            1 if c.get("py_verified") else 0,
            c["weight"],
            rc if rc is not None else -9.9,
            -c.get("ctok", 0),
        )

    best = max(pool, key=_rk)
    # Primary stability tie-break within PRIMARY_TIE_MARGIN
    if cfg.primary_tie_margin > 0 and best.get("is_secondary"):
        prim_pool = [c for c in pool if not c.get("is_secondary") and c.get("finished_valid")]
        if prim_pool:
            best_p = max(prim_pool, key=_rk)
            b_rc, p_rc = _r_conf(best), _r_conf(best_p)
            if b_rc is not None and p_rc is not None and (b_rc - p_rc) <= cfg.primary_tie_margin:
                return best_p, "primary_tiebreak"
    return best, "deepconf_best"


def handle_nontool_request(
    body: Dict[str, Any],
    base_model: str,
    auth: str,
    state: RuntimeState,
) -> Tuple[int, Dict[str, Any]]:
    """Non-Tool / General Chat & Reasoning Handler (auto effort + Dual-Gated v2 + run_python escape hatch)."""
    t0 = time.time()
    cfg = state.cfg
    state.metrics.inc("nontool_requests", 1)
    caller_want_logprobs = bool(body.get("logprobs"))

    req_base = dict(body, model=base_model, stream=False)
    req_base.pop("stream_options", None)
    req_base, _ = maybe_compact_proactive(req_base, state)

    raw_chars = len(text_of(req_base.get("messages") or []))
    use_py = cfg.nontool_py_tool and (raw_chars < cfg.nontool_longctx_chars)

    # Set initial effort: native 0079 "auto" when available, else Mode-A "low" probe
    req_fast = dict(req_base)
    caller_eff = str(req_base.get("reasoning_effort") or "").strip().lower()
    is_auto_mode = (caller_eff in AUTO_EFFORTS) or (not caller_eff and cfg.default_auto_effort) or str(body.get("model") or "").endswith(_AUTO_SUFFIX)
    is_low_probe = False
    if is_auto_mode:
        if state.engine_has_0079():
            req_fast["reasoning_effort"] = "auto"
        else:
            req_fast["reasoning_effort"] = "low"
            is_low_probe = True

    c1 = _query_nontool_candidate(
        source_name=cfg.backend_name,
        base_url=cfg.backend,
        model_override=cfg.backend_model,
        is_secondary=False,
        req_template=req_fast,
        auth=auth,
        state=state,
        caller_want_logprobs=caller_want_logprobs,
        use_py=use_py,
    )
    if c1["code"] != 200 and cfg.has_dual_checkpoint and _is_transient_failure(c1["code"], c1["j"]):
        state.metrics.inc("backend_failovers", 1)
        c1 = _query_nontool_candidate(
            source_name=cfg.secondary_backend_name,
            base_url=cfg.secondary_backend,
            model_override=cfg.secondary_backend_model,
            is_secondary=True,
            req_template=req_fast,
            auth=auth,
            state=state,
            caller_want_logprobs=caller_want_logprobs,
            use_py=use_py,
        )
    if c1["code"] != 200:
        return c1["code"], c1["j"]

    cands: List[Dict[str, Any]] = [c1]
    esc_reasons = _nontool_needs_escalation(c1, state, is_low_probe=is_low_probe)
    mode_tag = "nontool_fast_path"

    if not esc_reasons:
        state.metrics.inc("nontool_fast_hits", 1)
    else:
        state.metrics.inc("nontool_escalations", 1)
        for r in esc_reasons:
            state.metrics.inc_map("escalations_by_reason", f"nontool_{r}", 1)

        req_esc = dict(req_base)
        req_esc["reasoning_effort"] = "max" if not state.engine_has_0079() else ("auto" if is_auto_mode else (caller_eff or "max"))
        if is_low_probe:
            req_esc["reasoning_effort"] = "max"

        if cfg.has_dual_checkpoint and cfg.nontool_dual_gated:
            # Dual-Gated v2: fire Secondary (B) + Primary tie-breaker (A2) in parallel with Quorum-2 cancel
            q: "queue.Queue[Tuple[str, Dict[str, Any]]]" = queue.Queue()
            cg_a2 = CancelGroup() if cfg.quorum_cancel else None
            ex = concurrent.futures.ThreadPoolExecutor(max_workers=2)

            def _wb() -> None:
                res = _query_nontool_candidate(
                    source_name=cfg.secondary_backend_name,
                    base_url=cfg.secondary_backend,
                    model_override=cfg.secondary_backend_model,
                    is_secondary=True,
                    req_template=req_esc,
                    auth=auth,
                    state=state,
                    caller_want_logprobs=caller_want_logprobs,
                    use_py=use_py,
                    seed=(uuid.uuid4().int & 0x7FFFFFFF) or 2,
                )
                q.put(("B", res))

            def _wa2() -> None:
                res = _query_nontool_candidate(
                    source_name=cfg.backend_name,
                    base_url=cfg.backend,
                    model_override=cfg.backend_model,
                    is_secondary=False,
                    req_template=req_esc,
                    auth=auth,
                    state=state,
                    caller_want_logprobs=caller_want_logprobs,
                    use_py=use_py,
                    cancel_group=cg_a2,
                    seed=(uuid.uuid4().int & 0x7FFFFFFF) or 3,
                )
                q.put(("A2", res))

            ex.submit(_wb)
            ex.submit(_wa2)
            qcancel = False
            rem = 2
            try:
                while rem > 0:
                    tag, res = q.get()
                    rem -= 1
                    if res.get("code") == 200:
                        cands.append(res)
                        if (
                            tag == "B"
                            and rem > 0
                            and c1.get("finished_valid")
                            and res.get("finished_valid")
                            and c1.get("key") is not None
                            and c1["key"] == res.get("key")
                        ):
                            if cg_a2 is not None:
                                cg_a2.cancel()
                                qcancel = True
                                state.metrics.inc("quorum2_early_cancels", 1)
                            break
            finally:
                if cg_a2 is not None and qcancel:
                    cg_a2.cancel()
                ex.shutdown(wait=not qcancel, cancel_futures=True)
            mode_tag = "nontool_dual_gated_qcancel" if qcancel else "nontool_dual_gated_esc"
        else:
            # 5090 / single-backend: escalate with N=2 more parallel samples (or 1 max call + 1 consensus)
            extra = max(1, cfg.nontool_consensus_n - 1)
            q2: "queue.Queue[Dict[str, Any]]" = queue.Queue()
            cg = CancelGroup() if cfg.quorum_cancel else None
            ex2 = concurrent.futures.ThreadPoolExecutor(max_workers=extra)

            def _w(lane: int) -> None:
                res = _query_nontool_candidate(
                    source_name=cfg.backend_name,
                    base_url=cfg.backend,
                    model_override=cfg.backend_model,
                    is_secondary=False,
                    req_template=req_esc,
                    auth=auth,
                    state=state,
                    caller_want_logprobs=caller_want_logprobs,
                    use_py=use_py,
                    cancel_group=cg,
                    seed=(uuid.uuid4().int & 0x7FFFFFFF) or (lane + 10),
                )
                q2.put(res)

            for i in range(extra):
                ex2.submit(_w, i)
            seen_keys: Dict[str, int] = defaultdict(int)
            if c1.get("finished_valid") and c1.get("key") is not None:
                seen_keys[c1["key"]] += 1
            qcancel = False
            rem = extra
            try:
                while rem > 0:
                    res = q2.get()
                    rem -= 1
                    if res.get("code") == 200:
                        cands.append(res)
                        if res.get("finished_valid") and res.get("key") is not None:
                            seen_keys[res["key"]] += 1
                            if seen_keys[res["key"]] >= 2 and rem > 0 and cg is not None:
                                cg.cancel()
                                qcancel = True
                                state.metrics.inc("quorum2_early_cancels", 1)
                                break
            finally:
                if cg is not None and qcancel:
                    cg.cancel()
                ex2.shutdown(wait=not qcancel, cancel_futures=True)
            mode_tag = "nontool_5090_qcancel" if qcancel else "nontool_5090_esc"

    # v5.7 Closed-Book Empty-Py Escape Hatch: if run_python was enabled and ALL samples returned empty/truncated
    usable = [c for c in cands if (c.get("content") or "").strip()]
    if use_py and not usable:
        state.metrics.inc("py_escape_hatches", 1)
        state.log("nontool: all run_python candidates truncated/empty -> firing closed-book escape hatch")
        req_cb = dict(req_base)
        req_cb["reasoning_effort"] = "max" if not state.engine_has_0079() else "auto"
        esc_c = _query_nontool_candidate(
            source_name=cfg.backend_name,
            base_url=cfg.backend,
            model_override=cfg.backend_model,
            is_secondary=False,
            req_template=req_cb,
            auth=auth,
            state=state,
            caller_want_logprobs=caller_want_logprobs,
            use_py=False,
            seed=(uuid.uuid4().int & 0x7FFFFFFF) or 99,
        )
        if esc_c.get("code") == 200:
            cands.append(esc_c)
            mode_tag = "nontool_py_empty_escape_hatch"

    winner, vote_tag = _select_nontool_winner(cands, state)
    state.metrics.inc_map("winner_sources", str(winner.get("source") or cfg.backend_name), 1)

    out = json.loads(json.dumps(winner["j"]))
    out["model"] = body.get("model", base_model)
    if not caller_want_logprobs:
        for ch in out.get("choices") or []:
            if isinstance(ch, dict):
                ch.pop("logprobs", None)

    sum_ptok = sum(c.get("ptok", 0) for c in cands)
    sum_ctok = sum(c.get("ctok", 0) for c in cands)
    sum_cached = sum(c.get("cached_tokens", 0) for c in cands)
    sum_rtok = sum(c.get("rtok", 0) for c in cands)
    state.metrics.add_usage(sum_ptok, sum_cached, sum_ctok, sum_rtok)

    out["usage"] = {
        "prompt_tokens": sum_ptok,
        "completion_tokens": sum_ctok,
        "total_tokens": sum_ptok + sum_ctok,
        "prompt_tokens_details": {"cached_tokens": sum_cached},
        "completion_tokens_details": {"reasoning_tokens": sum_rtok},
    }
    out["unified_meta"] = {
        "version": "v6.2",
        "profile": cfg.profile,
        "engine_has_0079": state.engine_has_0079(),
        "mode": mode_tag,
        "vote": vote_tag,
        "n_samples": len(cands),
        "winner_source": winner.get("source"),
        "escalation_reasons": esc_reasons,
        "wall_s": round(time.time() - t0, 3),
    }
    return 200, out


# ---------------------------------------------------------------------------
# Single-Stream Direct Fallback & Resilient Wrapper
# ---------------------------------------------------------------------------

def single_stream_direct_fallback(
    body: Dict[str, Any],
    base_model: str,
    auth: str,
    state: RuntimeState,
) -> Tuple[int, Dict[str, Any]]:
    req = dict(body)
    req["model"] = state.cfg.backend_model or base_model
    req.pop("stream_options", None)
    req.pop("seed", None)
    req, _ = maybe_compact_proactive(req, state)
    if not state.engine_has_0079() and str(req.get("reasoning_effort") or "").strip().lower() in AUTO_EFFORTS:
        req["reasoning_effort"] = "max"
        req.pop("adaptive_min_budget", None)
    code, j = upstream_stream_collect(state.cfg.backend, "/v1/chat/completions", req, auth, state, is_secondary=False)
    if code != 200 and state.cfg.has_dual_checkpoint and _is_transient_failure(code, j):
        state.metrics.inc("backend_failovers", 1)
        req_b = dict(req, model=state.cfg.secondary_backend_model or base_model)
        code, j = upstream_stream_collect(state.cfg.secondary_backend, "/v1/chat/completions", req_b, auth, state, is_secondary=True)
    if code == 200:
        hollow, hreason = _is_hollow_completion(j)
        if hollow:
            return 502, {"error": {"message": f"unified proxy: direct fallback {hreason}", "type": "hollow_stream"}}
        j = dict(j)
        j["model"] = body.get("model", base_model)
    return code, j


def run_chat_resilient(
    body: Dict[str, Any],
    auth: str,
    state: RuntimeState,
) -> Tuple[int, Dict[str, Any]]:
    """Top-level resilient chat dispatcher: never returns HTTP 500 if backend is reachable."""
    state.metrics.inc("total_requests", 1)
    body, _ = canonicalize_request(body)
    req_model = str(body.get("model") or "")
    base_model, suffix = _base_model_name(req_model)

    if suffix == _DIRECT_SUFFIX:
        state.metrics.inc("passthrough_requests", 1)
        code, j = single_stream_direct_fallback(body, base_model, auth, state)
        if code != 200 and state.cfg.upstream_retry_once and _is_transient_failure(code, j):
            state.metrics.inc("hollow_retries", 1)
            code, j = single_stream_direct_fallback(body, base_model, auth, state)
        return code, j

    agent_flag, out_fmt = is_agent_mode(body)

    try:
        if agent_flag:
            code, j = handle_agent_request(body, base_model, out_fmt, auth, state)
        else:
            code, j = handle_nontool_request(body, base_model, auth, state)
    except Exception as e:
        state.log(f"internal proxy exception ({type(e).__name__}: {e}) -> direct fallback")
        code, j = 500, {"error": {"message": f"unified proxy: {type(e).__name__}: {e}", "type": "proxy_exception"}}

    if code == 200:
        hollow, hreason = _is_hollow_completion(j)
        if hollow:
            code = 502
            j = {"error": {"message": f"unified proxy: {hreason}", "type": "hollow_stream"}}

    if code != 200 and state.cfg.upstream_retry_once and _is_transient_failure(code, j):
        state.metrics.inc("hollow_retries", 1)
        state.metrics.inc("direct_fallbacks", 1)
        state.log(f"transient/proxy failure (code={code}: {_err_summary(j, 120)}) -> 1x direct fallback")
        r_code, r_j = single_stream_direct_fallback(body, base_model, auth, state)
        if r_code == 200:
            r_hollow, _ = _is_hollow_completion(r_j)
            if not r_hollow:
                return 200, r_j
        return r_code, r_j
    return code, j


# ---------------------------------------------------------------------------
# HTTP / SSE Server Handler
# ---------------------------------------------------------------------------

def make_handler_class(state: RuntimeState):
    class UnifiedProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()
            self.close_connection = True

        def _check_auth(self) -> bool:
            api_key = state.cfg.api_key
            path = urllib.parse.urlsplit(self.path).path.rstrip("/")
            if not api_key or path == "/health":
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            expected = f"Bearer {api_key}"
            if hmac.compare_digest(auth, expected):
                return True
            self.send_json(401, {"error": {"message": "Unauthorized"}})
            return False

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            path = urllib.parse.urlsplit(self.path).path.rstrip("/")
            if path == "/health":
                return self.send_json(
                    200,
                    {
                        "status": "ok",
                        "version": "unified_proxy_v6.2",
                        "profile": state.cfg.profile,
                        "engine_has_0079": state.engine_has_0079(),
                        "primary_backend": state.cfg.backend,
                        "secondary_backend": state.cfg.secondary_backend or None,
                        "dual_checkpoint_enabled": state.cfg.has_dual_checkpoint,
                        "allow_arbiter": state.cfg.allow_arbiter,
                        "uptime_s": state.metrics.snapshot()["uptime_s"],
                    },
                )
            if path == "/metrics":
                return self.send_json(200, state.metrics.snapshot())
            if path == "/v1/models":
                code, j = upstream_simple_get(
                    state.cfg.backend, "/v1/models", self.headers.get("Authorization") or "", state, timeout=15.0
                )
                if code == 200 and isinstance(j, dict) and isinstance(j.get("data"), list):
                    base_list = [m for m in list(j["data"]) if isinstance(m, dict) and "id" in m]
                    seen = {m["id"] for m in base_list}
                    for m in base_list:
                        for suf in (_AUTO_SUFFIX, _CONSENSUS_SUFFIX, _DIRECT_SUFFIX):
                            alias = m["id"] + suf
                            if alias not in seen:
                                j["data"].append(dict(m, id=alias))
                                seen.add(alias)
                return self.send_json(code, j)
            self.send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            path = urllib.parse.urlsplit(self.path).path.rstrip("/")
            if path != "/v1/chat/completions":
                return self.send_json(404, {"error": {"message": f"Not found: {path}"}})

            clen = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(clen) if clen > 0 else b""
            try:
                body = json.loads(data)
            except Exception as e:
                return self.send_json(400, {"error": {"message": f"Invalid JSON body: {e}"}})
            if not isinstance(body, dict):
                return self.send_json(400, {"error": {"message": "Request body must be a JSON object"}})

            auth = self.headers.get("Authorization") or ""
            if not body.get("stream"):
                code, j = run_chat_resilient(body, auth, state)
                return self.send_json(code, j)

            # SSE streaming client path with keepalive timer
            lock = threading.Lock()
            alive = [True]
            headers_sent = [False]
            stop_tick = threading.Event()
            cid = "chatcmpl-" + uuid.uuid4().hex

            def _ensure_headers_locked() -> None:
                if headers_sent[0]:
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent[0] = True
                self.wfile.flush()

            def emit(delta: Optional[Dict[str, Any]] = None, finish: Optional[str] = None, raw: Optional[bytes] = None, extra: Optional[Dict[str, Any]] = None) -> None:
                with lock:
                    if not alive[0]:
                        return
                    try:
                        _ensure_headers_locked()
                        if raw is not None:
                            self.wfile.write(raw)
                        else:
                            obj: Dict[str, Any] = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": body.get("model", ""),
                                "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
                            }
                            if extra:
                                obj.update(extra)
                            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
                        self.wfile.flush()
                    except Exception:
                        alive[0] = False

            def tick() -> None:
                wait_s = max(0.05, state.cfg.sse_early_headers_sec)
                while not stop_tick.wait(wait_s):
                    wait_s = 15.0
                    with lock:
                        if not alive[0] or stop_tick.is_set():
                            return
                        try:
                            _ensure_headers_locked()
                            self.wfile.write(b": unified_proxy_v6.2\n\n")
                            self.wfile.flush()
                        except Exception:
                            alive[0] = False
                            return

            threading.Thread(target=tick, daemon=True).start()
            code, j = run_chat_resilient(body, auth, state)
            stop_tick.set()

            if code != 200:
                with lock:
                    alive[0] = False
                    if not headers_sent[0]:
                        self.send_json(code, j)
                    else:
                        err_payload = dict(j) if isinstance(j, dict) else {"error": {"message": str(j)}}
                        try:
                            self.wfile.write(b"event: error\ndata: " + json.dumps(err_payload, ensure_ascii=False).encode("utf-8") + b"\n\n")
                            self.wfile.flush()
                        except Exception:
                            pass
                self.close_connection = True
                return

            emit({"role": "assistant"})
            m = (j.get("choices") or [{}])[0].get("message") or {}
            r_txt = m.get("reasoning_content") or m.get("reasoning") or ""
            for i in range(0, len(r_txt), 400):
                emit({"reasoning_content": r_txt[i : i + 400]})
            c_txt = m.get("content") or ""
            for i in range(0, len(c_txt), 400):
                emit({"content": c_txt[i : i + 400]})
            tcs = m.get("tool_calls") or []
            if tcs:
                deltas = []
                for idx, tc in enumerate(tcs):
                    fn = tc.get("function") or {}
                    args_str = fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                    deltas.append({
                        "index": idx,
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "type": tc.get("type") or "function",
                        "function": {"name": fn.get("name") or "", "arguments": args_str},
                    })
                emit({"tool_calls": deltas})
            fin = (j.get("choices") or [{}])[0].get("finish_reason") or ("tool_calls" if tcs else "stop")
            emit({}, finish=fin)
            if (body.get("stream_options") or {}).get("include_usage"):
                extra_u: Dict[str, Any] = {"choices": [], "usage": j.get("usage")}
                if j.get("unified_meta") is not None:
                    extra_u["unified_meta"] = j["unified_meta"]
                emit(extra=extra_u)
            emit(raw=b"data: [DONE]\n\n")
            with lock:
                alive[0] = False
            self.close_connection = True

    return UnifiedProxyHandler


def create_server(cfg: UnifiedProxyConfig) -> Tuple[http.server.ThreadingHTTPServer, RuntimeState]:
    state = RuntimeState(cfg)
    handler_cls = make_handler_class(state)
    server = http.server.ThreadingHTTPServer((cfg.bind, cfg.port), handler_cls)
    return server, state


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified Proxy v6.2 — Adaptive Effort + 4-Tier Consensus Proxy for RTX 5090 & RTX PRO 6000"
    )
    p.add_argument("--bind", default=None, help="Bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=None, help="Listen port (default: 8897 for 5090, 8888 for 6000)")
    p.add_argument("--profile", choices=("5090", "6000"), default=None, help="GPU hardware profile (5090 or 6000)")
    p.add_argument("--backend", "--upstream", "--upstream-a", dest="backend", default=None, help="Primary engine base URL")
    p.add_argument("--backend-name", "--upstream-a-name", dest="backend_name", default=None, help="Primary model label")
    p.add_argument("--backend-model", "--upstream-a-model", dest="backend_model", default=None, help="Primary upstream model override")
    p.add_argument("--secondary-backend", "--upstream-b", dest="secondary_backend", default=None, help="Optional secondary checkpoint URL (96 GB dual mode)")
    p.add_argument("--secondary-backend-name", "--upstream-b-name", dest="secondary_backend_name", default=None, help="Secondary model label")
    p.add_argument("--secondary-backend-model", "--upstream-b-model", dest="secondary_backend_model", default=None, help="Secondary upstream model override")
    p.add_argument("--engine-has-0079", choices=("0", "1", "auto"), default=None, help="Whether engine supports native 0079 reasoning_effort='auto' (0, 1, auto)")
    p.add_argument("--quiet", action="store_true", help="Suppress verbose logs")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    overrides: Dict[str, Any] = {
        "bind": args.bind,
        "port": args.port,
        "profile": args.profile,
        "backend": args.backend,
        "backend_name": args.backend_name,
        "backend_model": args.backend_model,
        "secondary_backend": args.secondary_backend,
        "secondary_backend_name": args.secondary_backend_name,
        "secondary_backend_model": args.secondary_backend_model,
        "engine_has_0079": args.engine_has_0079,
    }
    if args.quiet:
        overrides["verbose"] = False
    cfg = UnifiedProxyConfig.from_env(overrides)
    server, state = create_server(cfg)
    state.log(
        f"listening on {cfg.bind}:{cfg.port} | profile={cfg.profile} | primary={cfg.backend} ({cfg.backend_name}) | "
        f"secondary={cfg.secondary_backend or 'none'} | dual={int(cfg.has_dual_checkpoint)} | "
        f"engine_has_0079={cfg.engine_has_0079} | presubmit_cap={cfg.presubmit_max_intercepts} | "
        f"loop_guard={int(cfg.loop_guard)} | compact={int(cfg.context_compact)}@{cfg.context_window}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
