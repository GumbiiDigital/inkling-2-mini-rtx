#!/usr/bin/env python3
"""Apples-to-apples v3.5 decode & prefill benchmark against MiaAI-Lab published RTX PRO 6000 600W numbers.

Uses the same prompt styles, fresh uncached prose generator, and server-reported tensorfold timings
as MiaAI-Lab's tools/bench_streams.py + tools/client.py.
"""
import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request

PROSE_PROMPT = "Explain why the sky is blue in a few paragraphs."
CODE_PROMPT = "Write a Python quicksort with docstring and tests."

# Published MiaAI-Lab RTX PRO 6000 600W v3.5 prefill table (README.md)
PUBLISHED_PREFILL_600W = {
    4096: (37411.3, 0.172),
    8192: (32217.6, 0.317),
    16384: (29769.1, 0.613),
    32768: (28432.2, 1.22),
    65536: (24610.4, 2.73),
    131072: (19965.7, 6.63),
}

_NOUNS = (
    "river mountain lantern harbor meadow orchard village bridge window garden engine letter signal market "
    "teacher farmer sailor painter traveler merchant scholar shepherd weaver miller baker child neighbor "
    "forest valley island road kitchen library tower field winter summer morning evening storm cloud "
    "candle basket wagon ladder kettle quilt fence stream pebble feather shadow chapel tavern mill"
).split()
_ADJS = (
    "quiet old narrow bright gray patient distant gentle crooked steady golden cold warm early late "
    "small wide heavy simple careful humble faded green silver hollow"
).split()
_VERBS = (
    "watched carried followed remembered crossed repaired described opened gathered visited painted "
    "mended counted studied lifted wrapped measured noticed planted guarded"
).split()
_ENDS = (
    "before the rain came", "after the long harvest", "while the bells rang", "at the edge of the town",
    "under a pale sky", "beside the slow water", "as the lamps were lit", "for the rest of the season",
    "without a single word", "near the end of the road", "when the frost had gone", "in the usual way"
)


def make_prose(words: int, seed: int) -> str:
    rng = random.Random(seed)
    out = []
    count = 0
    while count < words:
        a, b = rng.choice(_NOUNS), rng.choice(_NOUNS)
        pick = rng.random()
        if pick < 0.4:
            s = f"the {rng.choice(_ADJS)} {a} {rng.choice(_VERBS)} the {b} {rng.choice(_ENDS)}"
        elif pick < 0.7:
            s = f"a {a} and a {rng.choice(_ADJS)} {b} were {rng.choice(_ADJS)} {rng.choice(_ENDS)}"
        else:
            s = f"in the {rng.choice(_ADJS)} {a} someone {rng.choice(_VERBS)} every {b}, and the {rng.choice(_NOUNS)} {rng.choice(_VERBS)} it {rng.choice(_ENDS)}"
        s = s[0].upper() + s[1:] + "."
        out.append(s)
        count += len(s.split())
    return " ".join(out)


def headers(api_key: str | None) -> dict:
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def get_model(base_url: str, api_key: str | None) -> str:
    req = urllib.request.Request(f"{base_url}/v1/models", headers=headers(api_key))
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    return data["data"][0]["id"]


def run_stream_chat(base_url: str, api_key: str | None, model: str, prompt: str, max_tokens: int,
                    temperature: float = 0.0, top_k: int | None = None,
                    reasoning_effort: str | None = None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_k is not None:
        body["top_k"] = top_k
    if reasoning_effort is not None:
        body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers(api_key),
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    tf = {}
    spec = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            if isinstance(chunk.get("tensorfold"), dict):
                tf = chunk["tensorfold"]
            if isinstance(chunk.get("speculative"), dict):
                spec = chunk["speculative"]
            for ch in chunk.get("choices") or []:
                delta = ch.get("delta") or {}
                if ttft is None and (delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content")):
                    ttft = time.perf_counter() - t0
    wall = time.perf_counter() - t0
    prompt_toks = usage.get("prompt_tokens", 0)
    comp_toks = usage.get("completion_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    prefill_s = tf.get("prefill_seconds") or tf.get("prefill_s") or 0.0
    decode_tps = tf.get("tokens_per_second") or 0.0
    if not decode_tps and comp_toks and ttft is not None and wall > ttft:
        decode_tps = comp_toks / (wall - ttft)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "cached": cached,
        "prefill_s": prefill_s,
        "decode_tps": decode_tps,
        "ttft": ttft if ttft is not None else wall,
        "wall": wall,
        "spec": spec,
        "tf": tf,
    }


def bench_decode(base_url, api_key, model, prompt, streams, max_tokens, temperature, top_k, effort):
    out = [None] * streams
    errs = []

    def worker(idx):
        try:
            out[idx] = run_stream_chat(base_url, api_key, model, prompt, max_tokens, temperature, top_k, effort)
        except Exception as e:
            errs.append(e)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(streams)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    per = [r["decode_tps"] for r in out]
    return {
        "agg_tps": sum(per),
        "per_stream_tps": statistics.mean(per),
        "ttft_ms": statistics.median(r["ttft"] for r in out) * 1000.0,
        "tokens": sum(r["completion_tokens"] for r in out),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:8888"))
    ap.add_argument("--api-key", default=os.environ.get("TENSORFOLD_API_KEY") or os.environ.get("API_KEY"))
    ap.add_argument("--streams", default="1,2,4,8")
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--prefill-words", default="3330,6660,13320,26640,53280,106560")
    ap.add_argument("--decode-effort", default="", help="Optional chat_template_kwargs.reasoning_effort for decode (e.g. 'none' to match MiaAI-Lab bench_streams.py)")
    ap.add_argument("--skip-decode", action="store_true")
    ap.add_argument("--skip-prefill", action="store_true")
    args = ap.parse_args()

    base_url = args.url.rstrip("/")
    model = get_model(base_url, args.api_key)
    print(f"Benchmarking model={model} at {base_url}", flush=True)

    if not args.skip_decode:
        effort_opt = args.decode_effort or None
        print(f"\n=== DECODE BENCHMARK (DFlash2, 8x256k server, decode_effort={effort_opt or 'server-default(max)'}) ===", flush=True)
        # Warm up CUDA graphs
        run_stream_chat(base_url, args.api_key, model, PROSE_PROMPT, 32, 0.0, None, "none")

        configs = [
            ("greedy_prose", PROSE_PROMPT, 0.0, None, effort_opt),
            ("greedy_code", CODE_PROMPT, 0.0, None, effort_opt),
            ("sampled_prose_t0.7_k20", PROSE_PROMPT, 0.7, 20, effort_opt),
        ]
        stream_list = [int(x) for x in args.streams.split(",")]
        for label, prompt, temp, topk, effort in configs:
            print(f"\n-- {label} (temp={temp}, top_k={topk}, max_tokens={args.decode_tokens}) --", flush=True)
            for s in stream_list:
                runs = [bench_decode(base_url, args.api_key, model, prompt, s, args.decode_tokens, temp, topk, effort) for _ in range(args.reps)]
                agg = statistics.median(r["agg_tps"] for r in runs)
                per = statistics.median(r["per_stream_tps"] for r in runs)
                ttft = statistics.median(r["ttft_ms"] for r in runs)
                toks = runs[0]["tokens"]
                print(f"  x{s:<2d} | agg: {agg:7.1f} tok/s | per-stream: {per:6.1f} tok/s | TTFT: {ttft:6.0f} ms | tokens: {toks}", flush=True)

    if not args.skip_prefill:
        print("\n=== PREFILL BENCHMARK (Fresh uncached prose vs MiaAI-Lab 600W v3.5) ===", flush=True)
        seed = int(time.time())
        for w in [int(x) for x in args.prefill_words.split(",")]:
            prompt = make_prose(w, seed + w * 131) + "\n\nSummarize the text above in one sentence."
            r = run_stream_chat(base_url, args.api_key, model, prompt, 16, 0.0, None, "none")
            prefilled = max(1, r["prompt_tokens"] - r["cached"])
            prefill_s = r["prefill_s"] if r["prefill_s"] > 0 else r["ttft"]
            tps = prefilled / prefill_s if prefill_s > 0 else 0.0
            # Match closest published bucket
            bucket = min(PUBLISHED_PREFILL_600W.keys(), key=lambda k: abs(k - r["prompt_tokens"]))
            pub_tps, pub_ttft = PUBLISHED_PREFILL_600W[bucket]
            pct = (tps / pub_tps * 100.0) if pub_tps else 0.0
            print(
                f"  prompt {r['prompt_tokens']:>7,} tok (cached {r['cached']:>3d}) | "
                f"{tps:8.1f} tok/s ({pct:5.1f}% of pub {pub_tps:,.0f}) | "
                f"prefill_s: {prefill_s:6.2f}s | TTFT: {r['ttft']:6.2f}s (pub {pub_ttft:.2f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
