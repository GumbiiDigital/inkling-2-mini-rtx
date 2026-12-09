# Inkling-2-Mini `v6p` — Recommended Environment Configuration

Empirically verified, copy-pasteable configurations for the **`v6p`** engine patch stack ([`patches/`](patches/), 18 ordered patches `0062`–`0080` excluding rejected `0064`) and optional stdlib-only proxy layer ([`proxy/unified_proxy_v6.py`](proxy/unified_proxy_v6.py) `v6.2`, lightweight fallback [`proxy/verify_proxy_v34.py`](proxy/verify_proxy_v34.py)).

**Unified Single-Weight Architecture:** Both **1× RTX 5090 (32 GB)** and **1× RTX PRO 6000 Blackwell (96 GB)** serve **single-weight `Inkling-2-Mini-Derisked` ONLY** (with its matched `incoai/Inkling-2-Mini-DFlash2` draft head). No dual-checkpoint ensembling is required or recommended for production deployment.

All SM120 kernel optimizations listed below were verified on real Blackwell hardware (`1× RTX 5090 32 GB` and `1× RTX PRO 6000 96 GB`) with 100% `temperature=0.0` SHA-256 bit-exact parity checks and `2,875 / 2,875` passing Zig unit tests.

---

## 1. Choosing Direct `v6p` (`auto`) vs. Optional Proxy (`unified_proxy_v6.2`)

| Mode | Recommended For | Key Trade-Offs |
|---|---|---|
| **Direct `v6p` (`--reasoning-effort auto`)** *(Default)* | Interactive coding, IDE/CLI agents, low-latency serving, single-pass workflows, and simplest ops (zero proxy hop) | Lowest wall-clock latency & token spend (`5/6 = 37/38 = 97.4%` on Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) `CORE6` in `16.4m` on RTX PRO 6000, tying Sonnet 5.5 `high` — `5.44×` faster than Mia `v6h` `medium` and `2.07×` faster than Mia stock `medium`; `8/12 = 47/56 = 83.9%` Full Suite 12 in `21.4m` on RTX 5090; **`35/51 = 68.63%`** fresh-sandbox SWE-bench Pro V2 `HARD-51` at `1.008` calls/req, `854.3s` med trial wall `-36.6%` vs `v6p` v1, `272.3 tok/s` med decode), `99.97%` live `auto ↔ max` KV prefix invariance, native `0079` elastic thinking budget (`1024 -> 4096 -> 12288 -> full`). |
| **Optional `unified_proxy_v6.py` (`v6.2`, `ALLOW_ARBITER=0`)** | Long autonomous multi-hour software engineering agents, closed-book math/logic verification (`run_python`), or ultra-long `>262K` trajectories | Adds KV-prefix-safe 4-tier routing (`adaptive_min_budget`), Quorum-2 semantic bash consensus on stuck/post-edit failures, Active Poll-Loop Breaker, watermark-quantized `>92%` context compaction, `LOOP_GUARD=1` rumination abort, and diff-aware Pre-Submit Audit (`max 2` intercepts) at moderate overhead (`~1.33–1.72` avg calls/req; `10/12 = 54/56 = 96.4%` Full Suite 12 on 6000, `4/6 = 36/38 = 94.7%` CORE6 in `17.2m` on 5090, `69/72 = 95.8%` on General-72, `21/24 = 87.5%` fresh-sandbox on Disjoint-Val24). Clients can still bypass proxy consensus per-request via `"model": "<id>-direct"`. |
| **Lightweight Fallback (`verify_proxy_v34.py`)** | Minimal single-backend guardrails (Bearer auth, Loop-Guard, `>262K` compaction, 1× transient error/hollow retry) | Simpler legacy proxy without `0079` 4-tier routing or active poll-loop breaker. |

---

## 2. Ordered Engine Patch Stack (`patches/`, 18 Patches)

See [`patches/PATCH_ORDER.txt`](patches/PATCH_ORDER.txt) for the exact sequential apply order on top of the TensorFold `v3.5` + `shared-kv-v6h` (`0054`–`0061`) base tree (excluding rejected `0064`), and verify integrity with:

```bash
cd patches && sha256sum -c SHA256SUMS.txt   # macOS: shasum -a 256 -c SHA256SUMS.txt
```

Key additions over `v6h` (`0054`–`0061`):
- **`0062` + `0072`:** Suffix-lookup + DFlash2 hybrid speculation (`+36.7–40.7%` codebase edit speed, bit-exact) + multi-threaded `pread` NVMe KV restore (`10.89×` vs 160K cold prefill).
- **`0063`:** Content-addressed persistent NVMe KV cache across restarts (opt-in via `TF_INKLING2_KV_DISK_DIR`).
- **`0067`–`0077`:** Verified SM120 decode & prefill kernels (`SLIDING_V2=1`, `CONV_V2=1`, `QKV_V2=1`, `COMBINE_V2=1`, `QMMF_HALF_BELOW=600`, dynamic `PROMPT_ROWS`, two-phase `ANSWER_TEMP=0.0`, self-healing CUDA graph cache `0075` with `WIDE_GRAPH_CAP=48` eliminating `GraphNotPermitted`).
- **`0070` + `0078`:** Soft thinking landing (`thinking_budget = max_tokens - reserve`) without clamping early-ending answers.
- **`0079` (v2):** Native `reasoning_effort="auto"` (KV-prefix-safe `max` chat template + in-stream draft-confidence & backtracking-cue tier promotion + per-request `adaptive_min_budget`).
- **`0080`:** Fixes Zig 0.14/0.17 typed slice coercion (`&[_]u32{...}`) in `zig/src/core/lanes/stream.zig` so the full Zig test suite passes cleanly (`2,875 / 2,875`).

---

## 3. Profile A — 1× RTX 5090 (32 GB VRAM, SM120, 170 SMs)

- **Weights:** `Inkling-2-Mini-Derisked` + matched `Inkling-2-Mini-DFlash2` draft head (single-weight ONLY)
- **Server CLI flag:** `--reasoning-effort auto` (alongside your model/draft paths, `--port 8899`, and `--parallel 4`)

### Pure Direct `v6p` Engine `.env` (RTX 5090 32 GB)

```bash
# --- Memory & Shared Paged KV (32 GB VRAM + Host RAM Spill) ---
TENSORFOLD_MEMORY_RESERVE_GIB=0.5
TF_INKLING2_EMBED_HOST=1
TF_INKLING2_KV_HOST_GIB=38
TF_INKLING2_PAGE_POOL=0
TF_INKLING2_PROMPT_RING=1
TF_INKLING2_SHARED_KV=1
TF_INKLING2_SLOT_PAGES=0
TF_INKLING2_HOST_ASYNC_DMA=1
TF_INKLING2_HOST_HOT_SLOT=1
TF_INKLING2_FULL_KV_BF16=1
TF_INKLING2_ATTN_FP8=1
TF_INKLING2_ATTN_FP8_TC=1
TF_INKLING2_PREFILL_TC=1
TF_REASONING_FIELD=both
TF_INKLING2_THINK_WARN_MAX=32768

# --- SM120 Calibrated Speculative Cost Curve (RTX 5090 Measured Exact) ---
# IMPORTANT: Leave TF_INKLING2_DRAFT_CONFIDENCE UNSET (setting it disables vcap).
TF_INKLING2_COST_PROFILE=sm120
TF_INKLING2_SHARED_COSTS=1
TF_INKLING2_HOLD_COSTS=1
TF_INKLING2_SHARED_COSTS_SPEC="1:6.85,2:7.54,3:8.23,4:8.98,5:9.42,6:10.27,7:10.75,8:11.22,10:12.40,12:13.09,16:15.40,20:16.82,24:18.20,28:19.53,32:21.10,36:22.60,48:26.80,64:32.40"
TF_INKLING2_HOLD_COSTS_SPEC="1:0.70,2:0.74,3:0.86,4:0.90,5:1.16,8:1.33"

# --- Verified SM120 Kernel & Occupancy Flags (RTX 5090 Winners) ---
TF_INKLING2_SLIDING_V2=1
TF_INKLING2_CONV_V2=1
TF_INKLING2_QKV_V2=1
TF_INKLING2_COMBINE_V2=1
TF_INKLING2_PDL=0
TF_NVFP4_SPLIT_DOWN=1
TF_INKLING2_DFLASH_CHUNKS=32
TF_QMMF_HALF_BELOW=600
TF_INKLING2_PROMPT_ROWS=4096
TF_INKLING2_WIDE_GRAPH_CAP=48

# --- Explicitly Disabled / Rejected Kernels ---
TF_INKLING2_LOOP_V2=0
TF_INKLING2_MOE_V2=0
TF_INKLING2_MOE_GLUE_V2=0
TF_INKLING2_EXPERTS_SM120=0
TF_INKLING2_LOOP_LIN_V2=0
TF_INKLING2_LOOP_DOWN_V2=0

# --- Hybrid Suffix-Lookup Speculation (0062 + 0072) ---
TF_INKLING2_SUFFIX_SPEC=1
TF_INKLING2_SUFFIX_MAX_DRAFT=11

# --- Native Adaptive Effort + Soft Think Landing + Two-Phase Answer Temp (0079 + 0070 + 0078 + 0069) ---
# Also pass `--reasoning-effort auto` on the tensorfold server CLI.
TF_INKLING2_ADAPTIVE_TEMPLATE_EFFORT=max
TF_INKLING2_ADAPTIVE_CONF_THR=0.75
TF_INKLING2_ADAPTIVE_CUE_THR=1
TF_INKLING2_AUTO_THINK_LANDING=1
TF_INKLING2_AUTO_ANSWER_RESERVE=4096
TF_INKLING2_ANSWER_TEMP=0.0

# --- Optional: Persistent NVMe KV Cache Across Restarts (0063 + 0072b) ---
# Enables ~4.9 GB/s cold restore (10.89x faster than 160K cold prefill):
# TF_INKLING2_KV_DISK_DIR=/var/cache/inkling2-kv
# TF_INKLING2_KV_DISK_GIB=64
TF_INKLING2_NVME_IO_THREADS=8
```

### Optional `unified_proxy_v6.py` (`v6.2`) Launch (RTX 5090)

```bash
export TENSORFOLD_API_KEY="<SET_YOUR_API_KEY>"
export ALLOW_ARBITER=0
export CONTEXT_COMPACT=1
export CONTEXT_WINDOW=262144
export LOOP_GUARD=1

python3 proxy/unified_proxy_v6.py \
  --profile 5090 \
  --bind 127.0.0.1 \
  --port 8897 \
  --backend http://127.0.0.1:8899 \
  --engine-has-0079 1
```

---

## 4. Profile B — 1× RTX PRO 6000 (96 GB VRAM, SM120, 188 SMs)

- **Weights:** `Inkling-2-Mini-Derisked` + matched `Inkling-2-Mini-DFlash2` draft head (single-weight ONLY — identical weights & behavior to RTX 5090, with full-VRAM KV pool and 188-SM occupancy tuning)
- **Server CLI flag:** `--reasoning-effort auto` (alongside your model/draft paths, `--port 8889`, and `--parallel 8`)

### Pure Direct `v6p` Engine `.env` (RTX PRO 6000 96 GB)

```bash
# --- Memory & Full-VRAM Shared Paged KV (96 GB VRAM) ---
TF_INKLING2_SHARED_KV=1
TF_INKLING2_KV_HOST_GIB=0
TF_INKLING2_FULL_KV_BF16=1
TF_REASONING_FIELD=both
TF_INKLING2_THINK_WARN_MAX=32768

# --- SM120 Calibrated Speculative Cost Curve (RTX PRO 6000 Measured Exact) ---
# IMPORTANT: Leave TF_INKLING2_DRAFT_CONFIDENCE UNSET (setting it disables vcap).
TF_INKLING2_COST_PROFILE=sm120
TF_INKLING2_SHARED_COSTS_SPEC="1:10.2,2:10.98,3:11.94,4:12.40,5:13.04,6:13.68,7:14.10,8:14.68,10:15.73,12:16.75,14:17.31,16:20.21,20:21.74,24:23.03,28:24.49,32:25.72,36:27.93,40:29.45,48:33.0,64:40.0"
TF_INKLING2_HOLD_COSTS_SPEC="1:0.83,2:0.85,3:0.94,4:0.96,5:1.22,8:1.23"

# --- Verified SM120 Kernel & Occupancy Flags (RTX PRO 6000 Winners) ---
TF_INKLING2_SLIDING_V2=1
TF_INKLING2_CONV_V2=1
TF_INKLING2_QKV_V2=1
TF_INKLING2_COMBINE_V2=1
TF_INKLING2_PDL=1
TF_INKLING2_DFLASH_CHUNKS=32
TF_QMMF_HALF_BELOW=600
TF_INKLING2_PROMPT_ROWS=8192
TF_INKLING2_WIDE_GRAPH_CAP=48

# --- Explicitly Disabled / Rejected Kernels ---
TF_INKLING2_LOOP_V2=0
TF_INKLING2_MOE_V2=0
TF_INKLING2_MOE_GLUE_V2=0
TF_INKLING2_EXPERTS_SM120=0
TF_INKLING2_LOOP_LIN_V2=0
TF_INKLING2_LOOP_DOWN_V2=0

# --- Hybrid Suffix-Lookup Speculation (0062 + 0072) ---
TF_INKLING2_SUFFIX_SPEC=1
TF_INKLING2_SUFFIX_MAX_DRAFT=15

# --- Native Adaptive Effort + Soft Think Landing + Two-Phase Answer Temp (0079 + 0070 + 0078 + 0069) ---
# Also pass `--reasoning-effort auto` on the tensorfold server CLI.
TF_INKLING2_ADAPTIVE_TEMPLATE_EFFORT=max
TF_INKLING2_ADAPTIVE_CONF_THR=0.75
TF_INKLING2_ADAPTIVE_CUE_THR=1
TF_INKLING2_AUTO_THINK_LANDING=1
TF_INKLING2_AUTO_ANSWER_RESERVE=4096
TF_INKLING2_ANSWER_TEMP=0.0

# --- Optional: Persistent NVMe KV Cache Across Restarts (0063 + 0072b) ---
# Uncomment if local NVMe persistence is desired:
# TF_INKLING2_KV_DISK_DIR=/var/cache/inkling2-kv
# TF_INKLING2_KV_DISK_GIB=64
TF_INKLING2_NVME_IO_THREADS=8
```

### Optional `unified_proxy_v6.py` (`v6.2`) Launch (RTX PRO 6000 — Single-Weight)

```bash
export TENSORFOLD_API_KEY="<SET_YOUR_API_KEY>"
export ALLOW_ARBITER=0
export NONTOOL_FAST_RTOK_6000=4096
export CONTEXT_COMPACT=1
export CONTEXT_WINDOW=262144
export LOOP_GUARD=1

python3 proxy/unified_proxy_v6.py \
  --profile 6000 \
  --bind 127.0.0.1 \
  --port 8888 \
  --backend http://127.0.0.1:8889 \
  --engine-has-0079 1
```

> **Note:** Leave `SECONDARY_BACKEND` / `--secondary-backend` unset so `unified_proxy_v6.py` runs in single-weight `Inkling-2-Mini-Derisked` mode (`dual_checkpoint_enabled=false`). Use `"model": "Inkling-2-Mini-Derisked-direct"` on any request to bypass proxy consensus and stream straight from the `v6p` engine.

---

## 5. RTX 5090 vs. RTX PRO 6000 Key Parameter Differences

| Parameter | RTX 5090 (32 GB, 170 SMs) | RTX PRO 6000 (96 GB, 188 SMs) | Reason |
|---|---|---|---|
| `TF_INKLING2_KV_HOST_GIB` / `EMBED_HOST` | `38` / `1` | `0` / unset | 5090 spills cold KV & embeddings to host RAM; 6000 holds full KV in 96 GB VRAM |
| `TF_INKLING2_PDL` | `0` | `1` | `PDL=1` wins `+2.5–3.4%` on 6000 (`SPLIT_DOWN=0`); interacts negatively with `SPLIT_DOWN=1` on 5090 |
| `TF_NVFP4_SPLIT_DOWN` | `1` | unset (`0`) | 5090 (`170 SMs`) benefits from split-down |
| `TF_INKLING2_PROMPT_ROWS` | `4096` | `8192` | `8192` yields `+9.3%` 128K prefill on 96 GB 6000 without VRAM pressure |
| `TF_INKLING2_SUFFIX_MAX_DRAFT` | `11` | `15` | Optimal suffix-lookup depth calibrated per GPU |
| `--parallel` | `4` | `8` | Matches VRAM KV slot headroom |

---

## 6. Flags That MUST Remain Disabled / Unset

| Flag | Setting | Verified Reason |
|---|---|---|
| `TF_INKLING2_DRAFT_CONFIDENCE` | **UNSET** | Setting it disables `vcap` and hurts speculative decode throughput on both GPUs. |
| `TF_INKLING2_LOOP_V2` | `0` | `0066` regressed vs stock loop decode on SM120; defaulted OFF in `0076`. |
| `TF_INKLING2_MOE_V2` | `0` | `0073` RegRing regressed `-15.1%` (5090) / `-16.3%` (6000); defaulted OFF in `0076`. |
| `TF_INKLING2_MOE_GLUE_V2` | `0` | `0076` added `+1.6–3.6 ms/step`; defaulted OFF in `0077`. |
| `TF_INKLING2_EXPERTS_SM120` | `0` | `0076` RingWS trailed stock by `-1.5..4.3%` on both GPUs. |
| `TF_INKLING2_LOOP_LIN_V2` | `0` | `0077` regressed `-0.57%` on 6000 (`188 SMs`). |
| `TF_INKLING2_LOOP_DOWN_V2` | `0` | `0077` regressed `-11.46%` on 6000 (`188 SMs`). |
| `ALLOW_ARBITER` | `0` | Uncached 3-way LLM arbiter added latency without net accuracy gain; `v6.2` resolves splits deterministically in `0.00s`. |
| `TF_INKLING2_OP_PROFILE` / `*_TRACE` / `*_CHECK` | **UNSET** | Diagnostic / parity-check hooks only; keep unset in production. |
