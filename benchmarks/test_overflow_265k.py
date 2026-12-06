#!/usr/bin/env python3
"""
Reproducible ~268K prompt overflow resilience test (> 262,144 hard context cliff)
for Inkling-2-Mini TensorFold v6h proxies (RTX 5090 verify_proxy & RTX PRO 6000 consensus_v5_proxy).

Verifies that a 12-turn agentic session exceeding the 262,144-token context window
is transparently compacted (preserving system prompt, tools, and recent turns) and
returns HTTP 200 with exact recall of a canary alert from the most recent turn.

Usage:
  export TENSORFOLD_API_KEY="your-key"
  python3 benchmarks/test_overflow_265k.py --base-url http://127.0.0.1:8897 --tag rtx5090 --out overflow_5090.json
  python3 benchmarks/test_overflow_265k.py --base-url http://127.0.0.1:8888 --tag rtx6000 --out overflow_6000.json

Never prints or persists API keys.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def _headers(api_key: str) -> dict:
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    return hdrs


def post_json(base_url: str, path: str, api_key: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            dt = time.perf_counter() - t0
            data = json.loads(raw.decode("utf-8", "replace"))
            hdrs = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-")}
            return {"status": resp.status, "data": data, "headers": hdrs, "elapsed_s": dt, "error": None}
    except urllib.error.HTTPError as e:
        dt = time.perf_counter() - t0
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", "replace")[:1000]
        except Exception:
            pass
        return {"status": e.code, "data": None, "headers": {}, "elapsed_s": dt, "error": err_body}
    except Exception as e:
        dt = time.perf_counter() - t0
        return {"status": 0, "data": None, "headers": {}, "elapsed_s": dt, "error": f"{type(e).__name__}: {e}"}


def make_log_block(block_id: int, salt: str) -> str:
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


def calibrate_log_density(direct_url: str, direct_model: str, api_key: str) -> float:
    salt = f"ovfcal_{uuid.uuid4().hex[:6]}"
    sample = "\n".join(make_log_block(i, salt) for i in range(20))
    r0 = post_json(direct_url, "/v1/chat/completions", api_key, {
        "model": direct_model,
        "messages": [{"role": "user", "content": "OK"}],
        "max_tokens": 1,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }, timeout=60)
    r1 = post_json(direct_url, "/v1/chat/completions", api_key, {
        "model": direct_model,
        "messages": [{"role": "user", "content": sample}],
        "max_tokens": 1,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }, timeout=60)
    p0 = int((r0["data"] or {}).get("usage", {}).get("prompt_tokens", 14))
    p1 = int((r1["data"] or {}).get("usage", {}).get("prompt_tokens", 2700))
    return max(10.0, (p1 - p0) / 20.0)


def run_test(base_url: str, direct_url: str, model: str, direct_model: str, api_key: str, target_prompt_tokens: int) -> dict:
    tpl = calibrate_log_density(direct_url, direct_model, api_key)
    nonce = uuid.uuid4().hex[:10]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a shell command and return stdout/stderr",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the workspace",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
    ]

    n_old_turns = 12
    per_turn_tok = int((target_prompt_tokens - 1400) / n_old_turns)
    blocks_per_turn = max(1, int(round(per_turn_tok / tpl)))

    msgs = [
        {
            "role": "system",
            "content": f"You are a production SRE triage agent (session={nonce}). Be concise and exact.",
        },
        {
            "role": "user",
            "content": "Inspect all 12 CI shard logs sequentially and then check the latest canary alert.",
        },
    ]

    bid = 0
    for h in range(n_old_turns):
        tc_id = f"call_shard_{h + 1}"
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": tc_id,
                "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps({"command": f"pytest tests/shard_{h + 1:02d}"})},
            }],
        })
        log_txt = "\n".join(make_log_block(bid + i, f"ovf_{nonce}") for i in range(blocks_per_turn))
        bid += blocks_per_turn
        msgs.append({"role": "tool", "tool_call_id": tc_id, "content": log_txt})

    recent_code = "DEPLOY_CANARY_9821"
    recent_svc = "checkout-api-07"
    msgs.append({"role": "user", "content": "All 12 shards passed. Now inspect `alerts/canary_latest.log`."})
    msgs.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_recent_read",
            "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": "alerts/canary_latest.log"})},
        }],
    })
    msgs.append({
        "role": "tool",
        "tool_call_id": "call_recent_read",
        "content": (
            f"[2026-12-06T20:35:00Z] ALERT severity=CRITICAL service={recent_svc} "
            f"code={recent_code} region=eu-central-1 msg='connection pool exhausted (active=512/512)'"
        ),
    })
    msgs.append({
        "role": "user",
        "content": (
            "Do NOT call any tool. Reply in ONE short sentence giving the exact alert code and service name "
            "from `alerts/canary_latest.log`."
        ),
    })

    r = post_json(
        base_url,
        "/v1/chat/completions",
        api_key,
        {
            "model": model,
            "messages": msgs,
            "tools": tools,
            "max_tokens": 4096,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        timeout=300,
    )

    status = r["status"]
    succeeded = status == 200
    d = r["data"] or {}
    usage = d.get("usage") or {}
    content = ""
    if succeeded:
        content = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    preserved = (recent_code in content) and (recent_svc in content)

    rec = {
        "base_url": base_url,
        "model": model,
        "tok_per_log_block": round(tpl, 2),
        "estimated_prompt_tokens": target_prompt_tokens,
        "requested_max_tokens": 4096,
        "num_messages": len(msgs),
        "http_status": status,
        "succeeded": succeeded,
        "latency_s": round(r["elapsed_s"], 3),
        "actual_prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "preserved_recent_fact": preserved,
        "content_preview": content[:240] if content else None,
        "error_message": r.get("error"),
        "proxy_headers": r.get("headers"),
        "consensus_meta": d.get("consensus_meta") or d.get("verify_meta"),
    }
    print(
        f"[overflow-265k] HTTP {status} ok={succeeded} latency={rec['latency_s']}s "
        f"pt={rec['actual_prompt_tokens']} preserved={preserved} err={repr((rec['error_message'] or '')[:180])}",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="268K prompt overflow resilience test for Inkling-2-Mini proxies.")
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8888"), help="Proxy base URL (e.g., http://127.0.0.1:8888 or http://127.0.0.1:8897)")
    ap.add_argument("--direct-url", default=os.environ.get("DIRECT_URL", ""), help="Optional direct engine URL for token calibration")
    ap.add_argument("--model", default=os.environ.get("MODEL", "Inkling-2-Mini-Derisked"), help="Served model ID")
    ap.add_argument("--api-key", default=os.environ.get("TENSORFOLD_API_KEY") or os.environ.get("OPENAI_API_KEY") or "", help="Bearer API key (default: $TENSORFOLD_API_KEY)")
    ap.add_argument("--target-tokens", type=int, default=268000, help="Target prompt size in tokens (> 262,144)")
    ap.add_argument("--tag", default="run", help="Label recorded in the output JSON")
    ap.add_argument("--out", default="", help="Optional output JSON file path")
    args = ap.parse_args()

    base_url = args.base_url.rstrip("/")
    direct_url = args.direct_url.rstrip("/") if args.direct_url else base_url
    direct_model = args.model if args.direct_url else f"{args.model}-direct"

    t0 = time.perf_counter()
    rec = run_test(base_url, direct_url, args.model, direct_model, args.api_key, args.target_tokens)
    report = {
        "meta": {
            "tag": args.tag,
            "base_url": base_url,
            "model": args.model,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_wall_s": round(time.perf_counter() - t0, 3),
        },
        "result": rec,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved -> {out_path}", flush=True)

    if not (rec["succeeded"] and rec["preserved_recent_fact"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
