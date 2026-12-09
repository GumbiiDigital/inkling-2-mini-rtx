# Changelog

All notable changes to `inkling-2-mini-rtx` are documented in this file.

## [v6p + Unified Proxy v6.2] — Internal Testing PR

### Added
- **18 ordered TensorFold `v6p` engine patches** (`patches/0062`–`0080`, excluding rejected `0064`), with [`patches/PATCH_ORDER.txt`](patches/PATCH_ORDER.txt) and [`patches/SHA256SUMS.txt`](patches/SHA256SUMS.txt):
  - `0062` + `0072`: Hybrid Suffix-Lookup + DFlash2 speculative decoding (`+36.7%`–`+40.7%` codebase edit speed, `6/6` SHA-256 bit-exact) and multi-threaded `pread` NVMe KV restore (`10.89×` faster than 160K cold prefill at `4.9 GB/s`).
  - `0063`: Content-addressed persistent NVMe KV cache across container restarts (`TF_INKLING2_KV_DISK_DIR`).
  - `0065`–`0077`: Verified SM120 Blackwell decode/prefill kernels (`SLIDING_V2=1`, `CONV_V2=1`, `QKV_V2=1`, `COMBINE_V2=1`, `QMMF_HALF_BELOW=600`, dynamic `PROMPT_ROWS`, two-phase `ANSWER_TEMP=0.0`, calibrated SM120 speculative cost curves) achieving `321.1 tok/s` `n=1` (`+39.0%` vs `v6h`), `449.8–465.9 tok/s` `n=2` (`+47.6%` vs stock TF `v3.5`), and `597.5 tok/s` `n=4` on RTX PRO 6000 (`+23.6%` vs `v6g`).
  - `0075`: Self-healing wide CUDA-graph cache (`WIDE_GRAPH_CAP=48`, evict-before-capture, eager fallback) eliminating `GraphNotPermitted` crashes (`0` across >10,000 completions).
  - `0070` + `0078`: Soft thinking landing (`thinking_budget = max_tokens - reserve`) without capping early-ending answer length.
  - `0079`: Native `reasoning_effort="auto"` with KV-prefix-safe `max` chat template (`99.97%` live `auto ↔ max` KV cache hit), in-stream draft-confidence and backtracking-cue tier promotion, and per-request `adaptive_min_budget`.
  - `0080`: Zig typed slice coercion fix in `stream.zig` unit tests (`2,875 / 2,875` Zig tests passing).
- **Unified Proxy `v6.2`** ([`proxy/unified_proxy_v6.py`](proxy/unified_proxy_v6.py) + 58 unit tests in [`proxy/test_unified_proxy_v6.py`](proxy/test_unified_proxy_v6.py)):
  - Single-weight architecture serving `Inkling-2-Mini-Derisked` for both RTX 5090 (`--profile 5090`) and RTX PRO 6000 (`--profile 6000`).
  - KV-prefix-safe 4-tier routing integrated with `0079` (`--engine-has-0079 1`), Quorum-2 semantic bash consensus with early cancellation, `ALLOW_ARBITER=0` default (`0.00s` deterministic tie-break), Active Poll-Loop Breaker, watermark-quantized `>92%` context compaction, `LOOP_GUARD=1`, diff-aware Pre-Submit Audit (`max 2` intercepts), and `<model>-direct` passthrough.
- **Lightweight fallback proxy `verify_proxy_v34.py`** ([`proxy/verify_proxy_v34.py`](proxy/verify_proxy_v34.py) + 16 unit tests in [`proxy/test_verify_proxy_v34.py`](proxy/test_verify_proxy_v34.py)) with hollow-completion and transient-error 1× retry resilience.
- **Reproducible `v6p` builder** ([`scripts/build_v6p.sh`](scripts/build_v6p.sh)) with automatic patch SHA-256 verification and `v6p` symbol checks.
- **Documentation & Benchmarks:** Added [`RECOMMENDED_ENV.md`](RECOMMENDED_ENV.md), [`BENCHMARKS.md`](BENCHMARKS.md), and this [`CHANGELOG.md`](CHANGELOG.md), including complete verified Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`CORE6` & `Suite 12`) results on both RTX PRO 6000 and RTX 5090, `General-72` (`69/72`), zero-leakage `Disjoint-Val24` (`21/24` fresh-sandbox), full `51/51` pure `v6p` Direct (`auto`, ZERO proxy) SWE-bench Pro V2 `HARD-51` (`35/51 = 68.63%`, `51/51` shared=fresh parity, `0` exceptions, `272.3 tok/s` med decode, `98.37%` KV hit, `854.3s` med trial wall = `-36.6%` faster vs `v6p` v1), and rejected-optimization records.

### Changed
- Upgraded [`rtx5090/docker-compose.yml`](rtx5090/docker-compose.yml), [`rtx5090/.env.example`](rtx5090/.env.example), [`rtx6000/docker-compose.yml`](rtx6000/docker-compose.yml), and [`rtx6000/.env.example`](rtx6000/.env.example) to `tensorfold-inkling2:shared-kv-v6p`, `--reasoning-effort auto`, verified SM120 flags, and `unified_proxy_v6.py` (`v6.2`) in single-weight `Inkling-2-Mini-Derisked` mode.
- Standardized single-weight **`Inkling-2-Mini-Derisked`** as the recommended default across both RTX 5090 (32 GB) and RTX PRO 6000 (96 GB).

---

## [v6h + Proxies v5.5 / v3.3]

- Added patches `0058`–`0061`: mixed-precision BF16 full-attention KV (`TF_INKLING2_FULL_KV_BF16=1`), async pinned DMA + hot-slot VRAM KV residency, 256-entry LRU wide CUDA-graph cache + SM120 split-K scaling, and SM120 DFlash2 cost profiles.
- Added Quorum-2 early-cancellation in `consensus_v5_proxy.py` (`v5.5`), real-time SSE `LOOP_GUARD=1`, and prefix-preserving `>262K` `CONTEXT_COMPACT=1`.

---

## [v6g + Consensus v5.4]

- Added patches `0054`–`0057`: Shared KV pool, two-stage soft thinking landing, `32K` `warn1` cap + native logprobs, and 2,048-token paged global KV with host RAM spill + `P0b` pruning + `P1` decode-end snapshotting (`37/51 = 72.55%` fresh-sandbox on SWE-bench Pro V2 `HARD-51` on 1× RTX 5090).
