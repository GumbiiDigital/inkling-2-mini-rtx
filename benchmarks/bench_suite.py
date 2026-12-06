#!/usr/bin/env python3
"""
Comprehensive, reproducible 7-test benchmark & verification suite for Inkling-2-Mini on TensorFold v6h:
  1. Multi-turn KV reuse (cache hit rate across 8-turn agentic coding sessions)
  2. Cold prefill throughput (4K .. 128K tok/s)
  3. Concurrent decode throughput (1 .. --max-streams)
  4. Agentic Tool DeepConf latency & quality
  5. Multi-needle long-context recall
  6. Near-cliff 259K context handling
  7. 12-item coding / math / SQL / tool-use micro-suite (8 deterministic + 4 stochastic)

Usage:
  export TENSORFOLD_API_KEY="your-key"
  python3 benchmarks/bench_suite.py --base-url http://127.0.0.1:8897 --max-streams 2 --tag rtx5090 --out rtx5090.json
  python3 benchmarks/bench_suite.py --base-url http://127.0.0.1:8888 --max-streams 4 --tag rtx6000 --out rtx6000.json

Never prints or persists API keys.
"""

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from fractions import Fraction
from pathlib import Path

MODEL_DEFAULT = "Inkling-2-Mini-Derisked"
MODEL_DIRECT = "Inkling-2-Mini-Derisked-direct"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_config(args: argparse.Namespace) -> dict:
    base_url = args.base_url.rstrip("/")
    direct_url = args.direct_url.rstrip("/") if args.direct_url else base_url
    model = args.model
    direct_model = model if args.direct_url else f"{model}-direct"
    max_streams = max(1, int(args.max_streams))
    concurrent_ns = [n for n in (1, 2, 4, 8) if n <= max_streams]
    if max_streams not in concurrent_ns:
        concurrent_ns.append(max_streams)
    return {
        "tag": args.tag,
        "proxy_url": base_url,
        "direct_url": direct_url,
        "model": model,
        "direct_model": direct_model,
        "api_key": args.api_key or "",
        "concurrent_ns": concurrent_ns,
    }


def _auth_headers(api_key: str, extra: dict | None = None) -> dict:
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    if extra:
        hdrs.update(extra)
    return hdrs


# ---------------------------------------------------------------------------
# HTTP / SSE helpers
# ---------------------------------------------------------------------------

def post_json(base_url: str, path: str, api_key: str, payload: dict, timeout: int = 300) -> dict:
    url = base_url.rstrip("/") + path
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers=_auth_headers(api_key),
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            elapsed = time.perf_counter() - t0
            data = json.loads(raw.decode("utf-8", "replace"))
            hdrs = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-")}
            return {"status": resp.status, "data": data, "headers": hdrs, "elapsed_s": elapsed, "error": None}
    except urllib.error.HTTPError as e:
        elapsed = time.perf_counter() - t0
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", "replace")[:800]
        except Exception:
            pass
        return {"status": e.code, "data": None, "headers": {}, "elapsed_s": elapsed, "error": err_body}
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return {"status": 0, "data": None, "headers": {}, "elapsed_s": elapsed, "error": f"{type(e).__name__}: {e}"}


def post_sse(base_url: str, path: str, api_key: str, payload: dict, timeout: int = 300) -> dict:
    """Stream SSE via http.client for accurate first-token TTFT measurement."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection

    req_payload = dict(payload)
    req_payload["stream"] = True
    req_payload["stream_options"] = {"include_usage": True}
    body = json.dumps(req_payload).encode("utf-8")

    conn = conn_cls(host, port, timeout=timeout)
    t0 = time.perf_counter()
    ttft_s = None
    first_chunk_s = None
    usage = {}
    tensorfold_meta = {}
    speculative_meta = {}
    finish_reason = None
    content_parts = []
    reasoning_parts = []
    tool_calls_acc = {}
    chunk_count = 0

    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers=_auth_headers(api_key, {"Accept": "text/event-stream"}),
        )
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            err_raw = resp.read().decode("utf-8", "replace")[:800]
            elapsed = time.perf_counter() - t0
            return {
                "status": status,
                "elapsed_s": elapsed,
                "ttft_s": None,
                "error": err_raw,
            }

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            now = time.perf_counter()
            if first_chunk_s is None:
                first_chunk_s = now - t0
            try:
                chunk = json.loads(data_str)
            except Exception:
                continue
            chunk_count += 1
            if "usage" in chunk and chunk["usage"]:
                usage = chunk["usage"]
            if "tensorfold" in chunk and chunk["tensorfold"]:
                tensorfold_meta = chunk["tensorfold"]
            if "speculative" in chunk and chunk["speculative"]:
                speculative_meta = chunk["speculative"]

            choices = chunk.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                c_txt = delta.get("content")
                r_txt = delta.get("reasoning_content")
                if r_txt is None:
                    r_txt = delta.get("reasoning")
                tcs = delta.get("tool_calls")

                has_tok = bool(c_txt) or bool(r_txt) or bool(tcs)
                if has_tok and ttft_s is None:
                    ttft_s = now - t0

                if c_txt:
                    content_parts.append(c_txt)
                if r_txt:
                    reasoning_parts.append(r_txt)
                if tcs:
                    for tc in tcs:
                        idx = tc.get("index", 0)
                        entry = tool_calls_acc.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        if tc.get("type"):
                            entry["type"] = tc["type"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

        elapsed = time.perf_counter() - t0
        tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc.keys())]
        if ttft_s is None:
            ttft_s = elapsed

        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        decode_s = max(elapsed - ttft_s, 1e-6)
        decode_tps = ct / decode_s if ct > 0 else 0.0

        return {
            "status": 200,
            "elapsed_s": round(elapsed, 4),
            "ttft_s": round(ttft_s, 4),
            "first_chunk_s": round(first_chunk_s, 4) if first_chunk_s is not None else None,
            "decode_s": round(decode_s, 4),
            "decode_tps": round(decode_tps, 2),
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "uncached_tokens": max(0, pt - cached),
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "finish_reason": finish_reason,
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "tool_calls": tool_calls,
            "chunk_count": chunk_count,
            "engine_ttft_s": round(tensorfold_meta["time_to_first_token"], 4) if "time_to_first_token" in tensorfold_meta else None,
            "engine_prefill_s": round(tensorfold_meta["prefill_seconds"], 4) if "prefill_seconds" in tensorfold_meta else None,
            "engine_tps": round(tensorfold_meta["tokens_per_second"], 2) if "tokens_per_second" in tensorfold_meta else None,
            "speculative": speculative_meta or None,
            "error": None,
        }
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return {
            "status": 0,
            "elapsed_s": round(elapsed, 4),
            "ttft_s": None,
            "error": f"{type(e).__name__}: {e}",
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Deterministic synthetic repo/log generator + exact token-density calibrator
# ---------------------------------------------------------------------------

def make_code_block(block_id: int, salt: str) -> str:
    """Generate one deterministic synthetic Python module (~180-220 tokens)."""
    a = (block_id * 17 + 3) % 997
    b = (block_id * 31 + 11) % 991
    c = (block_id * 43 + 19) % 983
    return (
        f"# === module_{block_id:05d}.py [salt={salt}] ===\n"
        f"class PipelineNode_{block_id:05d}:\n"
        f"    \"\"\"Deterministic telemetry aggregator node {block_id} for shard {a}.\"\"\"\n"
        f"    WEIGHTS = ({a}, {b}, {c}, {(a + b) % 977})\n"
        f"    def __init__(self, scale: int = {a % 29 + 1}, offset: int = {b % 53}):\n"
        f"        self.scale = scale\n"
        f"        self.offset = offset\n"
        f"        self.bucket = \"shard_{a:03d}_{b:03d}\"\n"
        f"    def transform(self, values: list[int]) -> int:\n"
        f"        acc = self.offset\n"
        f"        for idx, val in enumerate(values):\n"
        f"            acc = (acc * 33 + val * self.scale + idx * {c % 17 + 1}) % 1000003\n"
        f"        return acc\n"
    )


def make_log_block(block_id: int, salt: str) -> str:
    """Generate one deterministic build/test tool log block (~180-220 tokens)."""
    ms1 = 12 + (block_id * 13) % 450
    ms2 = 25 + (block_id * 29) % 620
    code = 1000 + (block_id * 37) % 8999
    return (
        f"[2026-12-06T20:{(block_id // 60) % 60:02d}:{block_id % 60:02d}Z] "
        f"runner={salt} stage=compile_unit_{block_id:05d} status=OK elapsed_ms={ms1} checksum=0x{block_id * 2654435761 & 0xffffffff:08x}\n"
        f"  -> tests/unit/test_pipeline_{block_id:05d}.py::test_batch_ingest PASSED ({ms2}ms, rows={code})\n"
        f"  -> tests/unit/test_pipeline_{block_id:05d}.py::test_schema_guard PASSED ({ms1 + 7}ms, warnings=0)\n"
        f"  -> metrics: mem_mb={210 + block_id % 180} cpu_pct={35 + block_id % 55} io_kb={1024 + (block_id * 73) % 4096}\n"
    )


def calibrate_block_tokens(cfg: dict) -> dict:
    """Measure exact tokens per synthetic code block and log block against the live tokenizer."""
    salt = f"cal_{uuid.uuid4().hex[:6]}"
    n_sample = 20
    code_sample = "\n".join(make_code_block(i, salt) for i in range(n_sample))
    log_sample = "\n".join(make_log_block(i, salt) for i in range(n_sample))

    r_base = post_json(
        cfg["direct_url"],
        "/v1/chat/completions",
        cfg["api_key"],
        {
            "model": MODEL_DIRECT,
            "messages": [{"role": "user", "content": "OK"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
        timeout=60,
    )
    r_code = post_json(
        cfg["direct_url"],
        "/v1/chat/completions",
        cfg["api_key"],
        {
            "model": MODEL_DIRECT,
            "messages": [{"role": "user", "content": code_sample}],
            "max_tokens": 1,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
        timeout=60,
    )
    r_log = post_json(
        cfg["direct_url"],
        "/v1/chat/completions",
        cfg["api_key"],
        {
            "model": MODEL_DIRECT,
            "messages": [{"role": "user", "content": log_sample}],
            "max_tokens": 1,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
        timeout=60,
    )
    base_pt = int((r_base["data"] or {}).get("usage", {}).get("prompt_tokens", 12))
    code_pt = int((r_code["data"] or {}).get("usage", {}).get("prompt_tokens", 3500))
    log_pt = int((r_log["data"] or {}).get("usage", {}).get("prompt_tokens", 3500))
    tok_per_code = max(10.0, (code_pt - base_pt) / n_sample)
    tok_per_log = max(10.0, (log_pt - base_pt) / n_sample)
    log(f"Calibrated block tokenizer density: code={tok_per_code:.2f} tok/block, log={tok_per_log:.2f} tok/block (overhead={base_pt})")
    return {"tok_per_code": tok_per_code, "tok_per_log": tok_per_log, "base_overhead": base_pt}


def build_code_corpus(target_tokens: int, tok_per_block: float, start_id: int, salt: str) -> tuple[str, int]:
    n_blocks = max(1, int(round(target_tokens / tok_per_block)))
    text = "\n".join(make_code_block(start_id + i, salt) for i in range(n_blocks))
    return text, start_id + n_blocks


def build_log_corpus(target_tokens: int, tok_per_block: float, start_id: int, salt: str) -> tuple[str, int]:
    n_blocks = max(1, int(round(target_tokens / tok_per_block)))
    text = "\n".join(make_log_block(start_id + i, salt) for i in range(n_blocks))
    return text, start_id + n_blocks


# ---------------------------------------------------------------------------
# TEST 1: Multi-Turn Interactive Latency & KV Cache (~4K, ~16K, ~64K, ~128K)
# ---------------------------------------------------------------------------

def run_test_1_multiturn_kv(cfg: dict, cal: dict) -> dict:
    log("=== Test 1: Multi-Turn Interactive Latency & KV Cache (4K -> 16K -> 64K -> 128K) ===")
    nonce = uuid.uuid4().hex[:10]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a repository file to inspect pipeline modules",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    tpb = cal["tok_per_code"]
    next_id = 0

    # Turn 1 (~4K)
    c1, next_id = build_code_corpus(3800, tpb, next_id, f"mt1_{nonce}")
    msgs = [
        {
            "role": "system",
            "content": (
                f"You are a concise software engineering agent (session={nonce}). "
                "When asked to inspect a file, call the `read_file` tool immediately."
            ),
        },
        {
            "role": "user",
            "content": f"Initial codebase snapshot (chunk 1):\n```python\n{c1}\n```\nCall `read_file` with path=\"src/shard_b.py\".",
        },
    ]

    turn_targets = [4096, 16384, 65536, 131072]
    # Incremental chunks to reach ~16K, ~64K, ~128K
    deltas = [12000, 48500, 64500]
    next_prompts = [
        ("src/shard_c.py", "Good. Now call `read_file` with path=\"src/shard_c.py\"."),
        ("src/shard_d.py", "Good. Now call `read_file` with path=\"src/shard_d.py\"."),
        (None, "Now stop calling tools and reply in ONE concise sentence confirming how many pipeline shards you inspected."),
    ]

    turns = []
    prev_p = 0
    prev_c = 0

    for t_idx in range(4):
        res = post_sse(
            cfg["direct_url"],
            "/v1/chat/completions",
            cfg["api_key"],
            {
                "model": MODEL_DIRECT,
                "messages": msgs,
                "tools": tools,
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
            timeout=300,
        )
        if res["status"] != 200:
            log(f"  Turn {t_idx+1} FAILED HTTP {res['status']}: {res.get('error')}")
            turns.append({"turn": t_idx + 1, "target_ctx": turn_targets[t_idx], "error": res.get("error"), "status": res["status"]})
            break

        pt = res["prompt_tokens"]
        ct = res["completion_tokens"]
        cached = res["cached_tokens"]
        cache_hit_pct = round(100.0 * cached / pt, 2) if pt > 0 else 0.0
        if t_idx == 0:
            decode_end_reuse_pct = None
            reused_decoded = None
        else:
            denom = max(1, prev_p + prev_c - 1)
            decode_end_reuse_pct = round(100.0 * cached / denom, 2)
            reused_decoded = cached - prev_p

        t_rec = {
            "turn": t_idx + 1,
            "target_ctx": turn_targets[t_idx],
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "uncached_tokens": res["uncached_tokens"],
            "completion_tokens": ct,
            "reasoning_tokens": res["reasoning_tokens"],
            "cache_hit_pct": cache_hit_pct,
            "decode_end_reuse_pct": decode_end_reuse_pct,
            "reused_decoded_tokens": reused_decoded,
            "ttft_s": res["ttft_s"],
            "decode_s": res["decode_s"],
            "total_s": res["elapsed_s"],
            "decode_tps": res["decode_tps"],
            "engine_ttft_s": res["engine_ttft_s"],
            "engine_tps": res["engine_tps"],
            "tool_calls_count": len(res["tool_calls"]),
        }
        turns.append(t_rec)
        log(
            f"  Turn {t_idx+1} (~{turn_targets[t_idx]//1024}K): pt={pt} cached={cached} ({cache_hit_pct:.1f}%) "
            f"dec_reuse={decode_end_reuse_pct}% ttft={res['ttft_s']:.3f}s dec={res['decode_tps']:.1f} tok/s comp={ct}"
        )

        prev_p, prev_c = pt, ct
        if t_idx < 3:
            asst_msg = {"role": "assistant", "content": res["content"] or None}
            if res["reasoning_content"]:
                asst_msg["reasoning_content"] = res["reasoning_content"]
            if res["tool_calls"]:
                asst_msg["tool_calls"] = res["tool_calls"]
            msgs.append(asst_msg)

            chunk_txt, next_id = build_code_corpus(deltas[t_idx], tpb, next_id, f"mt{t_idx+2}_{nonce}")
            if res["tool_calls"]:
                tc_id = res["tool_calls"][0]["id"] or f"call_{t_idx+1}"
                msgs.append({"role": "tool", "tool_call_id": tc_id, "content": chunk_txt})
                msgs.append({"role": "user", "content": next_prompts[t_idx][1]})
            else:
                msgs.append({"role": "user", "content": f"File contents:\n```python\n{chunk_txt}\n```\n{next_prompts[t_idx][1]}"})

    return {"nonce": nonce, "turns": turns}


# ---------------------------------------------------------------------------
# TEST 2: Long-Context Cold Prefill Speed (64K & 128K)
# ---------------------------------------------------------------------------

def run_test_2_cold_prefill(cfg: dict, cal: dict) -> dict:
    log("=== Test 2: Long-Context Cold Prefill Speed (64K & 128K, fresh nonce) ===")
    tpb = cal["tok_per_code"]
    results = []
    for label, target_tok in [("64K", 65536), ("128K", 131072)]:
        nonce = uuid.uuid4().hex[:12]
        corpus, _ = build_code_corpus(target_tok - 120, tpb, 10000, f"cold_{label}_{nonce}")
        prompt = (
            f"UNIQUE_COLD_NONCE={nonce}\n"
            f"Analyze the following synthetic Python repository snapshot and respond with ONLY the word READY.\n"
            f"```python\n{corpus}\n```\nRespond with ONLY the word READY."
        )
        res = post_sse(
            cfg["direct_url"],
            "/v1/chat/completions",
            cfg["api_key"],
            {
                "model": MODEL_DIRECT,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 32,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
            timeout=300,
        )
        if res["status"] != 200:
            log(f"  Cold {label} FAILED HTTP {res['status']}: {res.get('error')}")
            results.append({"label": label, "target_tokens": target_tok, "status": res["status"], "error": res.get("error")})
            continue
        uncached = res["uncached_tokens"]
        ttft = res["ttft_s"]
        prefill_tps = round(uncached / ttft, 1) if ttft and ttft > 0 else 0.0
        eng_pf = res["engine_prefill_s"]
        eng_pf_tps = round(uncached / eng_pf, 1) if eng_pf and eng_pf > 0 else None
        rec = {
            "label": label,
            "target_tokens": target_tok,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "uncached_tokens": uncached,
            "completion_tokens": res["completion_tokens"],
            "ttft_s": ttft,
            "total_s": res["elapsed_s"],
            "prefill_tok_s": prefill_tps,
            "engine_prefill_s": eng_pf,
            "engine_prefill_tok_s": eng_pf_tps,
        }
        results.append(rec)
        log(
            f"  Cold {label}: pt={res['prompt_tokens']} cached={res['cached_tokens']} "
            f"ttft={ttft:.3f}s prefill={prefill_tps:.1f} tok/s (eng_pf={eng_pf}s)"
        )
    return {"runs": results}


# ---------------------------------------------------------------------------
# TEST 3: Concurrent Decode Throughput (n=1,2 on 5090; n=1,2,4 on 6000)
# ---------------------------------------------------------------------------

def run_test_3_concurrent_decode(cfg: dict) -> dict:
    log(f"=== Test 3: Concurrent Decode Throughput (n={cfg['concurrent_ns']}, max_tokens=256) ===")
    topics = [
        "a thread-safe SkipList with range queries, detailed docstrings, and inline complexity notes",
        "a counting BloomFilter with Murmur-style double hashing, serialization helpers, and docstrings",
        "a persistent SegmentTree with lazy range-add propagation and comprehensive docstrings",
        "an LFU cache with O(1) get/put using doubly linked frequency buckets and detailed docstrings",
    ]
    levels = []
    for n in cfg["concurrent_ns"]:
        nonce = uuid.uuid4().hex[:8]
        barrier = threading.Barrier(n)

        def _worker(i: int) -> dict:
            prompt = (
                f"[stream={i} nonce={nonce}] Write a thorough, well-documented Python 3 implementation of "
                f"{topics[i % len(topics)]}. Include full type annotations, class invariants, and helper methods."
            )
            barrier.wait()
            return post_sse(
                cfg["direct_url"],
                "/v1/chat/completions",
                cfg["api_key"],
                {
                    "model": MODEL_DIRECT,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 256,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                },
                timeout=180,
            )

        t_batch0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [ex.submit(_worker, i) for i in range(n)]
            stream_res = [f.result() for f in futs]
        batch_wall_s = time.perf_counter() - t_batch0

        ok_streams = [r for r in stream_res if r["status"] == 200]
        per_tps = [r["decode_tps"] for r in ok_streams]
        eng_tps = [r["engine_tps"] for r in ok_streams if r.get("engine_tps") is not None]
        ttfts = [r["ttft_s"] for r in ok_streams if r.get("ttft_s") is not None]
        total_comp = sum(r["completion_tokens"] for r in ok_streams)
        agg_decode_tps = round(sum(per_tps), 2)
        agg_wall_tps = round(total_comp / max(batch_wall_s, 1e-6), 2)

        rec = {
            "n": n,
            "ok_streams": len(ok_streams),
            "batch_wall_s": round(batch_wall_s, 4),
            "total_completion_tokens": total_comp,
            "per_stream_decode_tps_mean": round(statistics.mean(per_tps), 2) if per_tps else 0.0,
            "per_stream_decode_tps_min": round(min(per_tps), 2) if per_tps else 0.0,
            "per_stream_decode_tps_max": round(max(per_tps), 2) if per_tps else 0.0,
            "engine_tps_mean": round(statistics.mean(eng_tps), 2) if eng_tps else None,
            "ttft_s_mean": round(statistics.mean(ttfts), 4) if ttfts else None,
            "aggregate_decode_tps": agg_decode_tps,
            "aggregate_wall_tps": agg_wall_tps,
            "streams": [
                {
                    "status": r["status"],
                    "comp_tokens": r.get("completion_tokens"),
                    "ttft_s": r.get("ttft_s"),
                    "decode_s": r.get("decode_s"),
                    "decode_tps": r.get("decode_tps"),
                    "engine_tps": r.get("engine_tps"),
                    "error": r.get("error"),
                }
                for r in stream_res
            ],
        }
        levels.append(rec)
        log(
            f"  n={n}: per_stream={rec['per_stream_decode_tps_mean']:.1f} tok/s "
            f"(eng={rec['engine_tps_mean']}) agg_decode={agg_decode_tps:.1f} tok/s "
            f"agg_wall={agg_wall_tps:.1f} tok/s wall={batch_wall_s:.2f}s comp={total_comp}"
        )
    return {"levels": levels}


# ---------------------------------------------------------------------------
# TEST 4: Escalated Tool DeepConf Latency (3 trials, default model + tools)
# ---------------------------------------------------------------------------

def _extract_final_int(text: str):
    if not text:
        return None
    m = re.search(r"FINAL_ANSWER\s*:\s*(-?\d+)", text, re.I)
    if m:
        return int(m.group(1))
    nums = re.findall(r"-?\d+", text.strip())
    return int(nums[-1]) if nums else None


def run_test_4_tool_deepconf(cfg: dict) -> dict:
    log("=== Test 4: Escalated Tool DeepConf Latency (3 trials, default model + tools) ===")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a source file only when code modifications are required",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "patch": {"type": "string"},
                    },
                    "required": ["path", "patch"],
                },
            },
        }
    ]
    cases = [
        {
            "id": "dc_trial_1",
            "prompt": (
                "You have `edit_file` available ONLY if code changes are needed. This is a read-only algorithmic "
                "verification question (do NOT call `edit_file`). Compute the exact number of integers n in [1, 200] "
                "satisfying gcd(n, 30) = 1 and n^2 ≡ 1 (mod 24). Output ONLY the single line `FINAL_ANSWER: <int>` "
                "with no extra text."
            ),
            "expected": 54,
        },
        {
            "id": "dc_trial_2",
            "prompt": (
                "You have `edit_file` available ONLY if code changes are needed. This is a read-only algorithmic "
                "verification question (do NOT call `edit_file`). Compute the exact number of binary strings of length 10 "
                "that contain NO two consecutive 1s and have AT LEAST three 1s. Output ONLY the single line "
                "`FINAL_ANSWER: <int>` with no extra text."
            ),
            "expected": 97,
        },
        {
            "id": "dc_trial_3",
            "prompt": (
                "You have `edit_file` available ONLY if code changes are needed. This is a read-only algorithmic "
                "verification question (do NOT call `edit_file`). Compute the exact number of pairs of positive integers "
                "(a, b) with 1 <= a <= b and lcm(a, b) = 720. Output ONLY the single line `FINAL_ANSWER: <int>` "
                "with no extra text."
            ),
            "expected": 68,
        },
    ]

    trials = []
    for c in cases:
        nonce = uuid.uuid4().hex[:8]
        r = post_json(
            cfg["proxy_url"],
            "/v1/chat/completions",
            cfg["api_key"],
            {
                "model": MODEL_DEFAULT,
                "messages": [{"role": "user", "content": f"[trial={nonce}] {c['prompt']}"}],
                "tools": tools,
                "max_tokens": 2048,
                "reasoning_effort": "low",
                "temperature": 1.0,
            },
            timeout=180,
        )
        if r["status"] != 200:
            log(f"  {c['id']} FAILED HTTP {r['status']}: {r.get('error')}")
            trials.append({"id": c["id"], "status": r["status"], "wall_s": round(r["elapsed_s"], 3), "error": r.get("error")})
            continue
        d = r["data"]
        meta = d.get("consensus_meta") or d.get("verify_meta") or {}
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        got = _extract_final_int(content)
        correct = got == c["expected"]
        usage = d.get("usage") or {}
        rtok_u = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        rec = {
            "id": c["id"],
            "status": 200,
            "wall_s": round(r["elapsed_s"], 3),
            "n_samples": meta.get("n_samples", 1),
            "agreement": meta.get("agreement", "1/1"),
            "mode": meta.get("mode", "passthrough"),
            "rtoks": meta.get("rtoks", [rtok_u] if rtok_u is not None else []),
            "r_mean": meta.get("r_mean"),
            "completion_tokens": usage.get("completion_tokens"),
            "expected": c["expected"],
            "got": got,
            "correct": correct,
            "content": content[:160],
        }
        trials.append(rec)
        log(
            f"  {c['id']}: wall={rec['wall_s']:.2f}s n={rec['n_samples']} agree={rec['agreement']} "
            f"mode={rec['mode']} rtoks={rec['rtoks']} ans={got} (ok={correct})"
        )

    ok_walls = [t["wall_s"] for t in trials if t.get("status") == 200]
    ok_ns = [t["n_samples"] for t in trials if t.get("status") == 200]
    summary = {
        "wall_s_p50": round(statistics.median(ok_walls), 3) if ok_walls else None,
        "wall_s_mean": round(statistics.mean(ok_walls), 3) if ok_walls else None,
        "avg_n_samples": round(statistics.mean(ok_ns), 2) if ok_ns else None,
        "correct": sum(1 for t in trials if t.get("correct")),
        "total": len(cases),
    }
    log(
        f"  Test 4 summary: p50={summary['wall_s_p50']}s mean={summary['wall_s_mean']}s "
        f"avg_n={summary['avg_n_samples']} acc={summary['correct']}/{summary['total']}"
    )
    return {"summary": summary, "trials": trials}


# ---------------------------------------------------------------------------
# TEST 5: Long-Context Multi-Needle Recall Accuracy (96K & 160K, 6 needles)
# ---------------------------------------------------------------------------

def run_test_5_multi_needle(cfg: dict, cal: dict) -> dict:
    log("=== Test 5: Long-Context Multi-Needle Recall Accuracy (96K & 160K, 6 keys each) ===")
    tpb = cal["tok_per_code"]
    configs = [
        (
            "96K",
            98304,
            {
                "KEY_0": "TF-9482-ALPHA-7K3Q",
                "KEY_1": "TF-3175-BRAVO-2N9X",
                "KEY_2": "TF-6804-CHARLIE-5P1V",
                "KEY_3": "TF-2591-DELTA-8R4M",
                "KEY_4": "TF-7740-ECHO-3W6Z",
                "KEY_5": "TF-5128-FOXTROT-9J2L",
            },
        ),
        (
            "160K",
            163840,
            {
                "KEY_0": "ZK-4419-ORION-6T8B",
                "KEY_1": "ZK-8023-LYRA-1C5H",
                "KEY_2": "ZK-1956-DRACO-4D7K",
                "KEY_3": "ZK-6374-VEGA-9F2N",
                "KEY_4": "ZK-2885-CYGNUS-3G6P",
                "KEY_5": "ZK-7531-AQUILA-8M4S",
            },
        ),
    ]

    runs = []
    for label, target_tok, needles in configs:
        nonce = uuid.uuid4().hex[:10]
        n_blocks = max(12, int(round((target_tok - 350) / tpb)))
        depths = [0.10, 0.26, 0.42, 0.58, 0.74, 0.90]
        insert_map = {int(round(d * n_blocks)): f"KEY_{i}" for i, d in enumerate(depths)}

        parts = [f"# Repository Audit Bundle [ctx={label} nonce={nonce}]"]
        for i in range(n_blocks):
            if i in insert_map:
                k = insert_map[i]
                parts.append(
                    f"# --- CONFIG CONSTANT ({k}) ---\n"
                    f"{k} = \"{needles[k]}\"\n"
                )
            parts.append(make_code_block(50000 + i, f"mn_{label}_{nonce}"))
        haystack = "\n".join(parts)

        prompt = (
            f"{haystack}\n\n"
            "Extract the exact string values assigned to the six constants KEY_0, KEY_1, KEY_2, KEY_3, KEY_4, and KEY_5 "
            "from the repository above. Return ONLY a valid JSON object mapping each key name to its exact string value, "
            "with no markdown commentary outside the JSON."
        )
        res = post_sse(
            cfg["direct_url"],
            "/v1/chat/completions",
            cfg["api_key"],
            {
                "model": MODEL_DIRECT,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1024,
                "temperature": 0.0,
                "reasoning_effort": "low",
            },
            timeout=300,
        )
        if res["status"] != 200:
            log(f"  Needle {label} FAILED HTTP {res['status']}: {res.get('error')}")
            runs.append({"label": label, "status": res["status"], "error": res.get("error")})
            continue

        raw_content = (res["content"] or "").strip()
        parsed_obj = {}
        m_json = re.search(r"\{.*\}", raw_content, re.S)
        if m_json:
            try:
                parsed_obj = json.loads(m_json.group(0))
            except Exception:
                parsed_obj = {}

        per_key = {}
        matches = 0
        for k, exp in needles.items():
            got = parsed_obj.get(k)
            if got is None:
                m_fb = re.search(rf"{k}\s*[\"']?\s*[:=]\s*[\"']([^\"'\s,}}]+)[\"']", raw_content)
                if m_fb:
                    got = m_fb.group(1)
            ok = (got == exp)
            if ok:
                matches += 1
            per_key[k] = {"expected": exp, "got": got, "match": ok}

        rec = {
            "label": label,
            "target_tokens": target_tok,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "completion_tokens": res["completion_tokens"],
            "ttft_s": res["ttft_s"],
            "total_s": res["elapsed_s"],
            "exact_matches": matches,
            "total_keys": 6,
            "score": f"{matches}/6",
            "per_key": per_key,
            "raw_content": raw_content[:400],
        }
        runs.append(rec)
        log(
            f"  Needle {label}: pt={res['prompt_tokens']} score={matches}/6 "
            f"ttft={res['ttft_s']:.2f}s total={res['elapsed_s']:.2f}s"
        )
    return {"runs": runs}


# ---------------------------------------------------------------------------
# TEST 6: Near-Cliff 259K Context Resilience Test (~258K prompt + max_tokens=16384)
# ---------------------------------------------------------------------------

def run_test_6_near_cliff(cfg: dict, cal: dict) -> dict:
    log("=== Test 6: Near-Cliff 259K Context Resilience Test (~258K prompt + max_tokens=16384) ===")
    nonce = uuid.uuid4().hex[:10]
    tpl = cal["tok_per_log"]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a shell command and return stdout/stderr",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]
    # Build 6 historical tool-log turns totaling ~257,200 tokens + ~800 overhead/recent = ~258,000 prompt tokens
    # (258,000 + 16,384 = 274,384 > 262,144 context limit!)
    target_total_prompt = 258000
    n_hist_turns = 6
    per_turn_tok = int((target_total_prompt - 900) / n_hist_turns)

    msgs = [
        {
            "role": "system",
            "content": f"You are a production incident triage assistant (session={nonce}). Answer concisely and accurately.",
        },
        {
            "role": "user",
            "content": "Run the CI shards sequentially and inspect the logs.",
        },
    ]
    next_id = 0
    for h in range(n_hist_turns):
        tc_id = f"call_ci_{h+1}"
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": "run_command", "arguments": json.dumps({"command": f"pytest tests/shard_{h+1}"})},
                    }
                ],
            }
        )
        log_txt, next_id = build_log_corpus(per_turn_tok, tpl, next_id, f"cliff_{nonce}")
        msgs.append({"role": "tool", "tool_call_id": tc_id, "content": log_txt})

    # Recent turn with concrete verifiable fact
    recent_err = "ERR_CODE_4719_TIMEOUT"
    msgs.append(
        {
            "role": "user",
            "content": (
                f"Latest canary alert just fired with error `{recent_err}` in service `billing-worker-03` "
                "(exit_code=137). Do NOT call any tool. Reply in ONE short sentence stating the exact error code "
                "and service name from this latest alert."
            ),
        }
    )

    r = post_json(
        cfg["proxy_url"],
        "/v1/chat/completions",
        cfg["api_key"],
        {
            "model": MODEL_DEFAULT,
            "messages": msgs,
            "tools": tools,
            "max_tokens": 16384,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        timeout=360,
    )
    status = r["status"]
    succeeded = status == 200
    d = r["data"] or {}
    usage = d.get("usage") or {}
    content = ""
    if succeeded:
        content = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    preserved = (recent_err in content) and ("billing-worker-03" in content)
    rec = {
        "estimated_prompt_tokens": target_total_prompt,
        "requested_max_tokens": 16384,
        "http_status": status,
        "succeeded": succeeded,
        "latency_s": round(r["elapsed_s"], 3),
        "actual_prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "preserved_recent_fact": preserved,
        "content_preview": content[:220] if content else None,
        "error_snippet": r.get("error")[:300] if r.get("error") else None,
        "proxy_headers": r.get("headers"),
        "consensus_meta": d.get("consensus_meta") or d.get("verify_meta"),
    }
    log(
        f"  Near-cliff 258K+16K: HTTP {status} ok={succeeded} latency={rec['latency_s']:.2f}s "
        f"actual_pt={rec['actual_prompt_tokens']} comp={rec['completion_tokens']} preserved={preserved}"
    )
    if rec["error_snippet"]:
        log(f"    error: {rec['error_snippet'][:160]}")
    return rec


# ---------------------------------------------------------------------------
# TEST 7: Hard General Coding / Reasoning Micro-Suite (8 temp=0 + 4 temp=1)
# ---------------------------------------------------------------------------

def _extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _run_code_tests(code: str, test_script: str) -> tuple[bool, str]:
    ns = {}
    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)
        exec(compile(test_script, "<tests>", "exec"), ns, ns)
        return True, "PASS"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _verify_sql_tool_call(tool_calls: list) -> tuple[bool, str]:
    if not tool_calls:
        return False, "no tool call"
    tc = tool_calls[0]
    fn = tc.get("function") or {}
    if fn.get("name") != "execute_query":
        return False, f"wrong tool {fn.get('name')}"
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception as e:
        return False, f"bad json args: {e}"
    sql = (args.get("sql") or "").strip()
    if not sql:
        return False, "empty sql"

    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE orders (id INT, customer_id INT, status TEXT, amount INT, coupon TEXT)")
    rows = [
        (1, 10, "completed", 120, None),
        (2, 10, "completed", 80, "VIP"),
        (3, 10, "refunded", 500, None),
        (4, 20, "completed", 250, "PROMO10"),
        (5, 20, "completed", 50, None),
        (6, 30, "completed", 90, None),
        (7, 40, "completed", 300, "VIP"),
        (8, 40, "completed", 150, "VIP"),
        (9, 50, "completed", 210, "EARLY"),
    ]
    cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", rows)
    try:
        got = cur.execute(sql).fetchall()
    except Exception as e:
        conn.close()
        return False, f"sql error: {e}"
    conn.close()

    # Expected: customers with total completed non-VIP (including NULL coupon!) spend >= 200, ordered by total desc, customer_id asc
    # cust 10: id=1 (120, NULL) -> 120 (<200, id=2 is VIP, id=3 refunded)
    # cust 20: id=4 (250, PROMO10) + id=5 (50, NULL) -> 300
    # cust 30: id=6 (90, NULL) -> 90
    # cust 40: both VIP -> 0
    # cust 50: id=9 (210, EARLY) -> 210
    expected = [(20, 300), (50, 210)]
    norm_got = [(int(r[0]), int(r[1])) for r in got] if all(len(r) == 2 for r in got) else got
    if norm_got == expected:
        return True, "PASS"
    return False, f"expected {expected}, got {norm_got} (sql={sql[:120]})"


def _verify_patch_tool_call(tool_calls: list) -> tuple[bool, str]:
    if not tool_calls:
        return False, "no tool call"
    tc = tool_calls[0]
    fn = tc.get("function") or {}
    if fn.get("name") != "apply_patch":
        return False, f"wrong tool {fn.get('name')}"
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception as e:
        return False, f"bad json: {e}"
    path = (args.get("path") or "").strip()
    line = args.get("line")
    repl = (args.get("replacement") or "").replace(" ", "")
    ok_path = path.endswith("rate_limiter.py")
    ok_line = line == 4
    ok_expr = ("elapsed=max(0.0,now-self.last)" in repl) or ("self.tokens=min(self.cap,self.tokens+(now-self.last)*self.rate)" in repl) or ("now-self.last" in repl and "self.last-now" not in repl)
    if ok_path and ok_line and ok_expr:
        return True, "PASS"
    return False, f"path={path} line={line} repl={args.get('replacement')}"


def run_test_7_micro_suite(cfg: dict) -> dict:
    log("=== Test 7: Hard General Coding/Reasoning Micro-Suite (8 det temp=0 + 4 stoch temp=1) ===")

    patch_tools = [
        {"type": "function", "function": {"name": "search_code", "description": "Search repo", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
        {"type": "function", "function": {"name": "run_tests", "description": "Run tests", "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}}},
        {
            "type": "function",
            "function": {
                "name": "apply_patch",
                "description": "Replace a single buggy line in a source file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line": {"type": "integer"},
                        "replacement": {"type": "string"},
                    },
                    "required": ["path", "line", "replacement"],
                },
            },
        },
        {"type": "function", "function": {"name": "revert_commit", "description": "Revert a git commit", "parameters": {"type": "object", "properties": {"sha": {"type": "string"}}, "required": ["sha"]}}},
    ]

    sql_tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_query",
                "description": "Execute a read-only SQLite SELECT query",
                "parameters": {
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                    "required": ["sql"],
                },
            },
        }
    ]

    items = [
        # ---- 8 deterministic items (temp=0.0, -direct) ----
        {
            "id": "det_01_interval_peak",
            "kind": "code",
            "temp": 0.0,
            "model": MODEL_DIRECT,
            "prompt": (
                "Write a Python function `min_rooms_and_peak(intervals: list[tuple[int, int]]) -> tuple[int, int]` "
                "for half-open intervals `[start, end)` (`start < end`). Return `(max_overlap, earliest_time)` where "
                "`max_overlap` is the minimum number of rooms needed and `earliest_time` is the smallest integer time at which "
                "`max_overlap` rooms are simultaneously occupied. If `intervals` is empty, return `(0, 0)`. "
                "Output ONLY the Python function in a ```python``` block."
            ),
            "test": """
assert min_rooms_and_peak([]) == (0, 0)
assert min_rooms_and_peak([(1, 3), (3, 5), (5, 7)]) == (1, 1)
assert min_rooms_and_peak([(0, 10), (2, 5), (4, 8), (5, 9)]) == (3, 4)
assert min_rooms_and_peak([(-5, 0), (-3, 2), (-3, -1)]) == (3, -3)
assert min_rooms_and_peak([(1, 4), (2, 4), (4, 6), (4, 7), (4, 8)]) == (3, 4)
""",
        },
        {
            "id": "det_02_expr_eval",
            "kind": "code",
            "temp": 0.0,
            "model": MODEL_DIRECT,
            "prompt": (
                "Write a Python function `eval_expr(expr: str) -> int` that evaluates an arithmetic expression string "
                "containing integers, `+`, `-`, `*`, `/` (integer division truncating toward zero, like C/Java), unary `-`, "
                "spaces, and arbitrarily nested parentheses. Do NOT use `eval()`. "
                "Output ONLY the Python function in a ```python``` block."
            ),
            "test": """
assert eval_expr("3 + 2 * 2") == 7
assert eval_expr("-(3 + -2) * (14 / -3)") == 4
assert eval_expr("((2 + 3) * -(4 - 9)) / 4") == 6
assert eval_expr("-(-(-5)) + 10 / 3 * -2") == -11
assert eval_expr("100 / (2 + 3 * (4 - 7))") == -14
""",
        },
        {
            "id": "det_03_ttl_lru",
            "kind": "code",
            "temp": 0.0,
            "model": MODEL_DIRECT,
            "prompt": (
                "Implement a Python class `TTLLRUCache` with:\n"
                "- `__init__(self, capacity: int)`\n"
                "- `get(self, key: str, now: int)`: returns value if present and `now < expiry` (refreshing recency), else removes if expired and returns `None`.\n"
                "- `put(self, key: str, value: int, now: int, ttl: int)`: sets `expiry = now + ttl`. First purge any expired entries (`expiry <= now`). "
                "If key already exists, update value/expiry and refresh recency. Else if at capacity (>0), evict the least-recently-used live entry before inserting. "
                "If `capacity <= 0` or `ttl <= 0`, do not store.\n"
                "Output ONLY the Python class in a ```python``` block."
            ),
            "test": """
c = TTLLRUCache(2)
c.put("a", 1, now=0, ttl=5)
c.put("b", 2, now=1, ttl=10)
assert c.get("a", now=4) == 1
c.put("c", 3, now=5, ttl=10)  # 'a' expired at 5, so 'b' must NOT be evicted!
assert c.get("a", now=5) is None
assert c.get("b", now=6) == 2  # 'b' is now MRU, 'c' is LRU
c.put("d", 4, now=7, ttl=10)  # evicts 'c'
assert c.get("c", now=7) is None
assert c.get("b", now=10) == 2
assert c.get("b", now=11) is None
assert c.get("d", now=12) == 4
""",
        },
        {
            "id": "det_04_lex_topo",
            "kind": "code",
            "temp": 0.0,
            "model": MODEL_DIRECT,
            "prompt": (
                "Write a Python function `lex_smallest_topo(n: int, edges: list[tuple[int, int]]) -> list[int]` "
                "that returns the lexicographically smallest topological ordering of vertices `0..n-1` for directed "
                "edges `(u, v)` meaning `u` must precede `v`. Duplicate edges may appear in `edges` and should be "
                "deduplicated. Return `[]` if a cycle exists. Output ONLY the Python function in a ```python``` block."
            ),
            "test": """
assert lex_smallest_topo(4, [(2, 0), (2, 1), (1, 3), (2, 1)]) == [2, 0, 1, 3]
assert lex_smallest_topo(3, [(0, 1), (1, 2), (2, 0)]) == []
assert lex_smallest_topo(5, [(4, 2), (3, 1)]) == [0, 3, 1, 4, 2]
assert lex_smallest_topo(3, []) == [0, 1, 2]
assert lex_smallest_topo(2, [(0, 0)]) == []
""",
        },
        {
            "id": "det_05_math_crt",
            "kind": "int",
            "temp": 0.0,
            "model": MODEL_DIRECT,
            "prompt": (
                "Find the smallest positive integer x such that:\n"
                "  x ≡ 5 (mod 7)\n"
                "  x ≡ 8 (mod 11)\n"
                "  x ≡ 10 (mod 13)\n"
                "End with a single line: FINAL_ANSWER: <int>"
            ),
            "expected": 712,
        },
        {
            "id": "det_06_math_k4_walks",
            "kind": "int",
            "temp": 0.0,
            "model": MODEL_DIRECT,
            "prompt": (
                "In the complete graph K_4 on 4 vertices (no self-loops), how many distinct closed walks of length 6 "
                "start at vertex 0 and end at vertex 0? End with a single line: FINAL_ANSWER: <int>"
            ),
            "expected": 183,
        },
        {
            "id": "det_07_math_bit_dp",
            "kind": "int",
            "temp": 0.0,
            "model": MODEL_DIRECT,
            "prompt": (
                "How many integers n with 1 <= n <= 1000 are divisible by 3 AND have NO two adjacent 1-bits in their "
                "standard binary representation? End with a single line: FINAL_ANSWER: <int>"
            ),
            "expected": 47,
        },
        {
            "id": "det_08_python_trace",
            "kind": "int",
            "temp": 0.0,
            "model": MODEL_DIRECT,
            "prompt": (
                "What exact integer does the following Python 3 code print?\n"
                "```python\n"
                "def acc(v, box=[]):\n"
                "    box.append(v)\n"
                "    return sum(box)\n"
                "fns = [lambda: acc(i) for i in range(1, 4)]\n"
                "print(fns[0]() + fns[2]())\n"
                "```\n"
                "End with a single line: FINAL_ANSWER: <int>"
            ),
            "expected": 9,  # i=3 for both closures: fns[0]() -> box=[3]->3, fns[2]() -> box=[3,3]->6, sum=9
        },
        # ---- 4 temp=1.0 items (default model: 2 tool-calling + 1 coding + 1 math) ----
        {
            "id": "stoch_09_tool_patch",
            "kind": "tool_patch",
            "temp": 1.0,
            "model": MODEL_DEFAULT,
            "tools": patch_tools,
            "prompt": (
                "Look at `src/net/rate_limiter.py`:\n"
                "1: class TokenBucket:\n"
                "2:     def __init__(self, cap, rate, now): self.cap, self.rate, self.tokens, self.last = cap, rate, cap, now\n"
                "3:     def refill(self, now):\n"
                "4:         elapsed = max(0.0, self.last - now)\n"
                "5:         self.tokens = min(self.cap, self.tokens + elapsed * self.rate)\n"
                "6:         self.last = now\n\n"
                "Bug report: tokens never refill as time advances! Fix the single buggy line immediately by calling `apply_patch`."
            ),
        },
        {
            "id": "stoch_10_tool_sql",
            "kind": "tool_sql",
            "temp": 1.0,
            "model": MODEL_DEFAULT,
            "tools": sql_tools,
            "prompt": (
                "SQLite table `orders(id INT, customer_id INT, status TEXT, amount INT, coupon TEXT)` where `coupon` can be NULL. "
                "Call `execute_query` with a single SQLite SELECT returning `(customer_id, total_amount)` for customers whose total "
                "amount across `status = 'completed'` orders EXCLUDING orders with `coupon = 'VIP'` (note: orders with NULL coupon "
                "MUST BE INCLUDED!) is >= 200. Order results by `total_amount DESC, customer_id ASC`."
            ),
        },
        {
            "id": "stoch_11_code_regex",
            "kind": "code",
            "temp": 1.0,
            "model": MODEL_DEFAULT,
            "prompt": (
                "Write a Python function `is_match(s: str, p: str) -> bool` implementing full-string regular expression matching "
                "with `.` (matches any single char) and `*` (matches zero or more of the preceding element). Must run in polynomial "
                "time (no exponential backtracking on `s='aaaaaaaaaaaaaaaaaaaa'`, `p='a*a*a*a*a*a*a*a*a*b'`). "
                "Output ONLY the Python function in a ```python``` block."
            ),
            "test": """
assert is_match("aa", "a") is False
assert is_match("aa", "a*") is True
assert is_match("ab", ".*") is True
assert is_match("aab", "c*a*b") is True
assert is_match("mississippi", "mis*is*p*.") is False
assert is_match("mississippi", "mis*is*ip*.") is True
assert is_match("a" * 24, "a*" * 12 + "b") is False
""",
        },
        {
            "id": "stoch_12_math_prob",
            "kind": "frac",
            "temp": 1.0,
            "model": MODEL_DEFAULT,
            "prompt": (
                "A bag contains 4 red, 5 blue, and 3 green balls. Four balls are drawn uniformly at random without replacement. "
                "What is the exact probability that at least one ball of each color is drawn? "
                "Give your answer as a reduced fraction p/q on the final line: FINAL_ANSWER: p/q"
            ),
            "expected": Fraction(6, 11),
        },
    ]

    t_suite0 = time.perf_counter()
    results = []
    for item in items:
        payload = {
            "model": item["model"],
            "messages": [{"role": "user", "content": item["prompt"]}],
            "max_tokens": 4096,
            "temperature": item["temp"],
            "reasoning_effort": "medium",
        }
        if "tools" in item:
            payload["tools"] = item["tools"]

        target_url = cfg["direct_url"] if item["model"] == cfg["direct_model"] else cfg["proxy_url"]
        r = post_json(target_url, "/v1/chat/completions", cfg["api_key"], payload, timeout=180)
        if r["status"] != 200:
            log(f"  {item['id']} FAILED HTTP {r['status']}: {r.get('error')}")
            results.append({"id": item["id"], "passed": False, "status": r["status"], "wall_s": round(r["elapsed_s"], 3), "reason": r.get("error")})
            continue

        d = r["data"]
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        tcs = msg.get("tool_calls") or []
        comp_tok = int((d.get("usage") or {}).get("completion_tokens") or 0)

        passed = False
        reason = ""
        if item["kind"] == "code":
            code = _extract_python_code(content)
            passed, reason = _run_code_tests(code, item["test"])
        elif item["kind"] == "int":
            got = _extract_final_int(content)
            passed = got == item["expected"]
            reason = f"got={got} expected={item['expected']}"
        elif item["kind"] == "frac":
            m = re.search(r"FINAL_ANSWER\s*:\s*(\d+)\s*/\s*(\d+)", content, re.I)
            if not m:
                m = re.search(r"\\frac\{(\d+)\}\{(\d+)\}", content)
            if m:
                got_f = Fraction(int(m.group(1)), int(m.group(2)))
                passed = got_f == item["expected"]
                reason = f"got={got_f} expected={item['expected']}"
            else:
                reason = f"no fraction parsed in: {content[-80:]!r}"
        elif item["kind"] == "tool_patch":
            passed, reason = _verify_patch_tool_call(tcs)
        elif item["kind"] == "tool_sql":
            passed, reason = _verify_sql_tool_call(tcs)

        rec = {
            "id": item["id"],
            "temp": item["temp"],
            "model": item["model"],
            "kind": item["kind"],
            "passed": passed,
            "reason": reason,
            "completion_tokens": comp_tok,
            "wall_s": round(r["elapsed_s"], 3),
        }
        results.append(rec)
        log(f"  {item['id']}: {'PASS' if passed else 'FAIL'} ({reason}) comp={comp_tok} wall={rec['wall_s']:.2f}s")

    total_wall = round(time.perf_counter() - t_suite0, 2)
    pass_cnt = sum(1 for x in results if x.get("passed"))
    det_pass = sum(1 for x in results if x.get("temp") == 0.0 and x.get("passed"))
    stoch_pass = sum(1 for x in results if x.get("temp") == 1.0 and x.get("passed"))
    comps = [x["completion_tokens"] for x in results if x.get("completion_tokens") is not None]
    summary = {
        "passed": pass_cnt,
        "total": len(items),
        "score": f"{pass_cnt}/{len(items)}",
        "det_passed": f"{det_pass}/8",
        "stoch_passed": f"{stoch_pass}/4",
        "avg_completion_tokens": round(statistics.mean(comps), 1) if comps else 0.0,
        "total_wall_s": total_wall,
    }
    log(
        f"  Test 7 summary: {summary['score']} (det={summary['det_passed']}, stoch={summary['stoch_passed']}) "
        f"avg_comp={summary['avg_completion_tokens']} wall={total_wall}s"
    )
    return {"summary": summary, "items": results}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global MODEL_DEFAULT, MODEL_DIRECT
    ap = argparse.ArgumentParser(description="7-test benchmark & verification suite for Inkling-2-Mini on TensorFold v6h.")
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8888"), help="Proxy base URL (default: http://127.0.0.1:8888)")
    ap.add_argument("--direct-url", default=os.environ.get("DIRECT_URL", ""), help="Optional direct engine URL (default: use --base-url with <model>-direct)")
    ap.add_argument("--model", default=os.environ.get("MODEL", "Inkling-2-Mini-Derisked"), help="Served model ID (default: Inkling-2-Mini-Derisked)")
    ap.add_argument("--api-key", default=os.environ.get("TENSORFOLD_API_KEY") or os.environ.get("OPENAI_API_KEY") or "", help="Bearer API key (default: $TENSORFOLD_API_KEY)")
    ap.add_argument("--max-streams", type=int, default=2, help="Max concurrent decode streams for Test 3 (e.g., 2 for RTX 5090, 4 for RTX PRO 6000)")
    ap.add_argument("--tag", default="run", help="Label recorded in the output JSON (e.g., before, after, rtx5090, rtx6000)")
    ap.add_argument("--out", default="bench_results.json", help="Output JSON path (default: bench_results.json)")
    ap.add_argument("--tests", default="1,2,3,4,5,6,7", help="Comma-separated subset of tests to run")
    args = ap.parse_args()

    wanted = {int(x.strip()) for x in args.tests.split(",") if x.strip()}
    cfg = build_config(args)
    MODEL_DEFAULT = cfg["model"]
    MODEL_DIRECT = cfg["direct_model"]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_all0 = time.perf_counter()
    report = {
        "meta": {
            "tag": cfg["tag"],
            "model": cfg["model"],
            "proxy_url": cfg["proxy_url"],
            "direct_url": cfg["direct_url"],
            "concurrent_ns": cfg["concurrent_ns"],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "calibration": None,
        "tests": {},
    }

    def _save():
        report["meta"]["total_wall_s"] = round(time.perf_counter() - t_all0, 2)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(out_path)

    log(f"Starting {cfg['tag']} benchmark on {cfg['proxy_url']} (model={cfg['model']}, max_streams={args.max_streams})")

    cal = calibrate_block_tokens(cfg)
    report["calibration"] = cal
    _save()

    runners = [
        (1, "t1_multiturn_kv", lambda: run_test_1_multiturn_kv(cfg, cal)),
        (2, "t2_cold_prefill", lambda: run_test_2_cold_prefill(cfg, cal)),
        (3, "t3_concurrent_decode", lambda: run_test_3_concurrent_decode(cfg)),
        (4, "t4_tool_deepconf", lambda: run_test_4_tool_deepconf(cfg)),
        (5, "t5_multi_needle", lambda: run_test_5_multi_needle(cfg, cal)),
        (6, "t6_near_cliff_259k", lambda: run_test_6_near_cliff(cfg, cal)),
        (7, "t7_micro_suite", lambda: run_test_7_micro_suite(cfg)),
    ]

    for num, key, fn in runners:
        if num not in wanted:
            continue
        try:
            report["tests"][key] = fn()
        except Exception as e:
            log(f"ERROR in {key}: {e}\n{traceback.format_exc()}")
            report["tests"][key] = {"error": f"{type(e).__name__}: {e}"}
        _save()

    log(f"ALL DONE ({cfg['tag']}) in {report['meta']['total_wall_s']}s -> {out_path}")


if __name__ == "__main__":
    main()
