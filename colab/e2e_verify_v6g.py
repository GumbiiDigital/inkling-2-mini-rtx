#!/usr/bin/env python3
"""
End-to-End Verification Suite for TensorFold v6h + Consensus v5.5 Proxy.

Reads configuration strictly from environment variables (no hardcoded keys or IPs):
  BASE_URL            Proxy base URL (default: http://127.0.0.1:8888)
  DIRECT_URL          Optional direct engine URL (default: unset -> uses BASE_URL with <MODEL>-direct)
  MODEL               Base model ID (default: Inkling-2-Mini-Derisked)
  TENSORFOLD_API_KEY  Bearer API key (falls back to OPENAI_API_KEY if unset)

Verifies all 6 release gates:
  1. Health & /v1/models (base, -consensus, -direct aliases)
  2. P1 Decode-End KV Retention + P0 Paged 2048-tok Host/VRAM KV (4-turn tool session, >=98% reuse)
  3. Bit-Exact temp=0 Determinism (decode-end cached continuation vs cold uncached prefill)
  4. Transparent Context-Clamp (max_tokens=300000 > 262K window -> clamped & HTTP 200) + -direct bypass
  5. Clean SSE Streaming (real reasoning_content intact, progress in SSE comments, cached_tokens usage)
  6. Request Canonicalization (reordered tools & schema keys -> cache hit, accounting for n_samples)
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8888").rstrip("/")
DIRECT_URL = os.environ.get("DIRECT_URL", "").rstrip("/")
MODEL = os.environ.get("MODEL", "Inkling-2-Mini-Derisked")
API_KEY = os.environ.get("TENSORFOLD_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""


def _headers(extra=None):
    hdrs = {}
    if API_KEY:
        hdrs["Authorization"] = f"Bearer {API_KEY}"
    if extra:
        hdrs.update(extra)
    return hdrs


def post_json(base, path, body, timeout=180):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=_headers({"Content-Type": "application/json"}),
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read()), time.time() - t0


def get_json(base, path, timeout=30):
    req = urllib.request.Request(base + path, headers=_headers())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def post_sse(base, path, body, timeout=180):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=_headers({"Content-Type": "application/json", "Accept": "text/event-stream"}),
    )
    comments, chunks = [], []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            if line.startswith(":"):
                comments.append(line)
            elif line.startswith("data: "):
                d = line[6:]
                if d == "[DONE]":
                    break
                chunks.append(json.loads(d))
    return comments, chunks


def main():
    nonce = uuid.uuid4().hex[:8]
    direct_base = DIRECT_URL or BASE_URL
    direct_model = MODEL if DIRECT_URL else f"{MODEL}-direct"
    print(f"=== v6h + v5.5 E2E Verification Suite (nonce={nonce}) ===")
    print(f"BASE_URL={BASE_URL}  DIRECT_TARGET={direct_base} ({direct_model})  MODEL={MODEL}")

    # Gate 1: Health & /v1/models
    st, _ = get_json(BASE_URL, "/health")
    assert st == 200, f"Health check failed: HTTP {st}"
    st, m = get_json(BASE_URL, "/v1/models")
    assert st == 200, f"/v1/models failed: HTTP {st}"
    mids = [x["id"] for x in m.get("data", []) if isinstance(x, dict) and "id" in x]
    print(f"[1/6] Health OK; Proxy models: {mids}")
    for want in (MODEL, f"{MODEL}-consensus", f"{MODEL}-direct"):
        assert want in mids, f"Missing model {want!r} in {mids}"

    # Gate 2: 4-turn decode-end KV retention (>2048-tok paged column boundary)
    print("\n[2/6] 4-turn decode-end KV retention (>2048-tok paged column boundary)...")
    tools = [{
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }]
    big_ctx = "\n".join(
        f"def helper_{i:03d}(x): return (x * {i + 3} + {i * 7}) % 9973  # module_{nonce}"
        for i in range(130)
    )
    msgs = [
        {"role": "system", "content": f"You are a precise coding assistant. Always call bash tool when asked. Session {nonce}."},
        {"role": "user", "content": f"Here is the repository snapshot:\n```python\n{big_ctx}\n```\nFirst, run `pwd` using the bash tool."},
    ]
    prev_p = prev_c = 0
    tool_cmds = [
        ("/workspace/demo", "Now inspect `ls -la` using bash tool."),
        ("total 12\n-rw-r--r-- 1 root root 42 app.py", "Now run `python3 -c 'print(2+2)'` using bash tool."),
        ("4", "Finally, reply in plain text (no tool call) with the exact result of helper_005(10) and the output of your commands."),
    ]
    for t_idx in range(4):
        st, resp, dt = post_json(direct_base, "/v1/chat/completions", {
            "model": direct_model,
            "messages": msgs,
            "tools": tools,
            "max_tokens": 1024,
            "temperature": 0.0,
            "reasoning_effort": "medium",
        })
        assert st == 200, f"Turn {t_idx + 1} failed: HTTP {st}"
        u = resp["usage"]
        pt = u["prompt_tokens"]
        ct = u["completion_tokens"]
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        msg = resp["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        print(f"  Turn {t_idx + 1}: prompt={pt} cached={cached} uncached={pt - cached} comp={ct} (reas={rt}) tc={len(tcs)} {dt:.2f}s")
        if t_idx > 0:
            assert cached > prev_p, (
                f"FAIL Turn {t_idx + 1}: cached={cached} <= prev_p={prev_p}! "
                f"Decode-end KV was NOT reused (expected ~{prev_p + prev_c - 1})."
            )
            denom = prev_p + prev_c - 1
            reuse_of_prev = (cached / denom) if denom > 0 else 0.0
            print(f"    -> Reused {cached - prev_p} decoded tokens! Cacheable-prefix reuse = {reuse_of_prev * 100:.2f}%")
            assert reuse_of_prev >= 0.98, f"Expected >=98% reuse of prev_p+prev_c-1, got {reuse_of_prev * 100:.2f}%"
        prev_p, prev_c = pt, ct
        if t_idx < 3:
            asst = {"role": "assistant", "content": msg.get("content")}
            if msg.get("reasoning_content"):
                asst["reasoning_content"] = msg["reasoning_content"]
            if tcs:
                asst["tool_calls"] = tcs
            msgs.append(asst)
            if tcs:
                msgs.append({"role": "tool", "tool_call_id": tcs[0]["id"], "content": tool_cmds[t_idx][0]})
            msgs.append({"role": "user", "content": tool_cmds[t_idx][1]})

    # Gate 3: Bit-exact temp=0 determinism (decode-end cached resume vs cold uncached prefill)
    print("\n[3/6] Bit-exact temp=0 determinism (decode-end cached resume vs cold uncached prefill)...")
    det_nonce = uuid.uuid4().hex[:8]
    det_msgs = [
        {"role": "system", "content": f"You are a concise math tutor. Nonce={det_nonce}"},
        {"role": "user", "content": "Compute 17 * 23 and explain in one short sentence."},
    ]
    _, r_t1, _ = post_json(direct_base, "/v1/chat/completions", {
        "model": direct_model,
        "messages": det_msgs,
        "max_tokens": 512,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })
    m_t1 = r_t1["choices"][0]["message"]
    asst_t1 = {"role": "assistant", "content": m_t1.get("content")}
    if m_t1.get("reasoning_content"):
        asst_t1["reasoning_content"] = m_t1["reasoning_content"]
    t2_msgs_cached = det_msgs + [asst_t1, {"role": "user", "content": "Now multiply that result by 2 and give ONLY the integer."}]
    _, r_t2_cached, _ = post_json(direct_base, "/v1/chat/completions", {
        "model": direct_model,
        "messages": t2_msgs_cached,
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })
    c_cached = (r_t2_cached["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ans_cached = (r_t2_cached["choices"][0]["message"].get("content") or "").strip()
    assert c_cached > r_t1["usage"]["prompt_tokens"], (
        f"Expected decode-end hit on det T2, got cached={c_cached} vs p1={r_t1['usage']['prompt_tokens']}"
    )

    t2_msgs_cold = [
        {"role": "system", "content": f"You are a concise math tutor. Nonce={det_nonce} "},
        det_msgs[1],
        asst_t1,
        {"role": "user", "content": "Now multiply that result by 2 and give ONLY the integer."},
    ]
    _, r_t2_cold, _ = post_json(direct_base, "/v1/chat/completions", {
        "model": direct_model,
        "messages": t2_msgs_cold,
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })
    c_cold = (r_t2_cold["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ans_cold = (r_t2_cold["choices"][0]["message"].get("content") or "").strip()
    print(f"  Cached T2 (cached={c_cached}/{r_t2_cached['usage']['prompt_tokens']}): {ans_cached!r}")
    print(f"  Cold   T2 (cached={c_cold}/{r_t2_cold['usage']['prompt_tokens']}): {ans_cold!r}")
    assert "782" in ans_cached and "782" in ans_cold, f"Wrong math output: cached={ans_cached!r} cold={ans_cold!r}"
    assert ans_cached == ans_cold, f"Bit-exact answer mismatch: cached={ans_cached!r} != cold={ans_cold!r}"

    # Gate 4: Transparent context-clamp (max_tokens=300000 -> HTTP 200) + -direct bypass
    print("\n[4/6] Context-clamp (max_tokens=300000 > 262K window -> HTTP 200) + -direct bypass...")
    st_clamp, rd_clamp, dt_clamp = post_json(BASE_URL, "/v1/chat/completions", {
        "model": f"{MODEL}-direct",
        "messages": [{"role": "user", "content": "Reply with only OK."}],
        "max_tokens": 300000,
        "temperature": 0.0,
        "reasoning_effort": "none",
    })
    assert st_clamp == 200, f"Context-clamp failed: HTTP {st_clamp}"
    assert "consensus" not in rd_clamp, "-direct should bypass consensus!"
    clamp_txt = (rd_clamp["choices"][0]["message"].get("content") or "").strip()
    assert clamp_txt, f"Empty content after context-clamp: {rd_clamp}"
    print(f"  OK status={st_clamp} content={clamp_txt!r} usage={rd_clamp.get('usage')} ({dt_clamp:.2f}s)")

    # Gate 5: Clean SSE streaming (real reasoning_content intact, ZERO status-banner pollution)
    print("\n[5/6] Clean SSE streaming (real reasoning_content, SSE comment progress, cached_tokens usage)...")
    comments, chunks = post_sse(BASE_URL, "/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": f"What is 13 + 29? Reply with only the number. (sse {nonce})"}],
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    rc_full = "".join((c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks if c.get("choices"))
    ct_full = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
    usage_chunks = [c["usage"] for c in chunks if c.get("usage")]
    assert "42" in ct_full, f"Bad SSE content: {ct_full!r}"
    assert "[consensus" not in rc_full and "[verify" not in rc_full, (
        f"Proxy banner leaked into reasoning_content: {rc_full!r}"
    )
    assert any("[consensus" in cm for cm in comments), f"Expected progress as SSE comment, got comments={comments}"
    assert usage_chunks, "Missing include_usage chunk in SSE stream"
    u_sse = usage_chunks[-1]
    assert "prompt_tokens_details" in u_sse and "cached_tokens" in u_sse["prompt_tokens_details"], (
        f"Missing prompt_tokens_details.cached_tokens in SSE usage: {u_sse}"
    )
    print(f"  OK content={ct_full.strip()!r} reasoning_len={len(rc_full)} sse_comments={len(comments)} usage={u_sse}")

    # Gate 6: Reordered-tool canonicalization cache hit (accounting for n_samples)
    print("\n[6/6] Reordered-tool canonicalization cache hit (accounting for n_samples)...")
    tools_a = [
        {"type": "function", "function": {"name": "zebra", "description": "Z", "parameters": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "alpha", "description": "A", "parameters": {"type": "object", "properties": {"y": {"type": "string"}, "x": {"type": "string"}}}}},
    ]
    tools_b = [
        {"type": "function", "function": {"name": "alpha", "description": "A", "parameters": {"type": "object", "properties": {"x": {"type": "string"}, "y": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "zebra", "description": "Z", "parameters": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}}},
    ]
    _, rt_a, _ = post_json(BASE_URL, "/v1/chat/completions", {
        "model": MODEL,
        "tools": tools_a,
        "messages": [{"role": "user", "content": f"Canon test {nonce}: say hello without tools."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "reasoning_effort": "none",
    })
    _, rt_b, _ = post_json(BASE_URL, "/v1/chat/completions", {
        "model": MODEL,
        "tools": tools_b,
        "messages": [{"role": "user", "content": f"Canon test {nonce}: say hello without tools."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "reasoning_effort": "none",
    })
    meta_b = rt_b.get("consensus_meta") or {}
    n_samples = max(1, int(meta_b.get("n_samples") or 1))
    cb = (rt_b["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    pb = rt_b["usage"]["prompt_tokens"]
    per_sample = meta_b.get("cached_tokens")
    hit_pct = (cb / pb * 100.0) if pb > 0 else 0.0
    print(f"  Canonicalized reordered tools: cached={cb}/{pb} ({hit_pct:.1f}%) n_samples={n_samples} per_sample={per_sample}")
    assert cb >= pb - 2 * n_samples, (
        f"Canonicalization failed: reordered tools missed cache (cached={cb}, prompt={pb}, n_samples={n_samples})"
    )
    if isinstance(per_sample, list) and len(per_sample) == n_samples and pb > 0:
        single_ptok = pb // n_samples
        assert min(per_sample) >= single_ptok - 2, (
            f"Per-sample cache miss after canonicalization: per_sample={per_sample} vs single_ptok={single_ptok}"
        )

    print("\nALL 6/6 E2E VERIFICATION GATES PASSED!")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        print(f"HTTP ERROR {exc.code}: {body}", file=sys.stderr)
        sys.exit(1)
