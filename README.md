# inkling-2-mini-rtx

**Turn a single NVIDIA RTX 5090 (32 GB) or RTX PRO 6000 Blackwell (96 GB) into a fast, crash-free local coding powerhouse running Inkling-2-Mini at full 262K context.**

`inkling-2-mini-rtx` is a complete open-source inference recipe combining custom **TensorFold `v6h`** CUDA/Zig engine patches (`0054`–`0061`) with hardened OpenAI-compatible proxies (**Verify Proxy `v3.3`** for 32 GB RTX 5090 and **Consensus Proxy `v5.5`** for 96 GB RTX PRO 6000) for **Inkling-2-Mini** (`17.6B` total / `5.4B` active NVFP4 looped MoE, 262,144-token context, DFlash2 speculative decoding).

> **Built On / Credits:** Standing on the shoulders of open-source giants —
> **[Ash](https://github.com/ashhart)** ([@ashxhart](https://x.com/ashxhart)) — original creator & author of [**TensorFold**](https://github.com/ashhart/TensorFold) ·
> **[Mia (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** ([@MiaAI_lab](https://x.com/MiaAI_lab)) — original author of the [**Inkling-2-Mini RTX TensorFold recipe**](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold) (`v1`–`v3.5`, patches `0001`–`0050`) ·
> **[Blackfrost-AI](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks)** ([@Blackfrost_SI](https://x.com/Blackfrost_SI)) — `Inkling-2-Mini-Derisked` & `Zero-Cool-Mini` checkpoints and SWE-bench replication ·
> **[Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (`Inkling-2-Mini` base model) & **[Inco AI](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** (`Inkling-2-Mini-DFlash2` drafter).

![1x RTX 5090 (32 GB) Beats Claude Sonnet 5.5 on SWE-bench Pro V2 HARD-51](docs/assets/rtx5090-hard51-vs-sonnet55.png)

### Headline Verified Result

On the full **SWE-bench Pro V2 `HARD-51` (51/51 tasks)** benchmark using the identical `mini-swe-agent 2.4.6` harness and authoritative fresh-sandbox re-grading (`PatchReplayAgent`):

- **1× RTX 5090 (32 GB)** (`Inkling-2-Mini-Derisked` + `TensorFold v6g/v6h` + `context-clamp`): **`37/51 (72.55%)`** fresh-sandbox (**`38/51`** direct) — beating official **Claude Sonnet 5.5 `xhigh` (`36/51`, `70.59%`)** on the Scale V2 leaderboard and beating **stock Inkling-2-Mini + TensorFold `v3.5` on a 96 GB RTX PRO 6000 (`34/51`, `66.67%`)** by **`+5.9 pp` (`+8.8%` relative)**.
- **Feels genuinely interactive all day:** **`0.25s`** median TTFT (`0.31s` at `>=100K` context), **`194 tok/s`** median decode (**`519 tok/s`** peak, `177 tok/s` at `>=100K` context), **`99.98%`** request / **`98.81%`** token KV cache hit rate, **`97.7%`** decode-end KV reuse, **`49`** automatic context-clamp rescues, and **`0`** timeouts across 4,986 turns.
- **Upgraded in `v6h` + Proxies `v5.5`/`v3.3`:** adds mixed-precision **BF16 full-attention KV** (fitting cleanly inside both 32 GB 5090 and 96 GB 6000), async pinned DMA + hot-slot VRAM KV residency, 256-entry LRU CUDA-graph cache + SM120 split-K scaling, SM120 DFlash2 cost profiles, **Quorum-2 early-cancellation** (`-56.2%` p50 tool-consensus latency on RTX PRO 6000), real-time **Loop-Guard**, and **prefix-preserving context compaction** that turns `>262K` hard overflow crashes (`HTTP 400`) into clean `HTTP 200` completions on both GPUs.

---

## Quick Start — Pick Your GPU

### Prerequisites

- **GPU:** NVIDIA Blackwell (`sm_120`) — **RTX 5090 (32 GB)** (64 GB+ system RAM recommended for 38 GiB pinned host KV spill; reduce `KV_HOST_GIB` to `16`–`24` on 32 GB hosts) or **RTX PRO 6000 Blackwell (96 GB)** (all-VRAM, `KV_HOST_GIB=0`).
- **Software:** NVIDIA Driver + CUDA `12.8+`, Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), and Python `3.10+` (standard library only for proxies & verification scripts).
- **Model Weights & Speculative Drafter** (downloaded from Hugging Face, mounted read-only):

```bash
# Install Hugging Face CLI if needed: pip install -U "huggingface_hub[cli]"
mkdir -p ./models

# Pick ONE base checkpoint (Derisked is the default in .env.example; Zero-Cool-Mini is a drop-in swap):
hf download Blackfrost-AI/Inkling-2-Mini-Derisked --local-dir ./models/Inkling-2-Mini-Derisked
# Optional alternatives:
# hf download Blackfrost-Research/Zero-Cool-Mini    --local-dir ./models/Zero-Cool-Mini
# hf download thinkingmachines/Inkling-2-Mini       --local-dir ./models/Inkling-2-Mini

# Required: DFlash2 block-diffusion speculative drafter (Apache-2.0)
hf download incoai/Inkling-2-Mini-DFlash2         --local-dir ./models/Inkling-2-Mini-DFlash2
```

### Step 1 — Build the `TensorFold v6h` Container Image

Builds `tensorfold-inkling2:shared-kv-v6h` by compiling TensorFold with MiaAI-Lab's `v3.5` foundation (`0001`–`0050`) plus our `v6h` patch series (`patches/0054`–`0061`):

```bash
# Native build on your RTX 5090 / RTX PRO 6000 host
./scripts/build_v6h.sh

# Portable build (x86_64_v3) + tarball export for Intel/AMD servers & Google Colab G4
./scripts/build_v6h.sh --cpu x86_64_v3 --export-tarball
```

### Step 2A — Launch on RTX 5090 (32 GB)

Exposes **Verify Proxy `v3.3`** at `http://127.0.0.1:8897/v1` (direct `v6h` engine at `http://127.0.0.1:8899/v1`):

```bash
cd rtx5090
cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, and TENSORFOLD_API_KEY (e.g. `openssl rand -hex 24`)
docker compose up -d
docker compose logs -f
```

### Step 2B — Launch on RTX PRO 6000 (96 GB)

Exposes **Consensus Proxy `v5.5`** at `http://127.0.0.1:8888/v1` (direct `v6h` engine at `http://127.0.0.1:8889/v1`):

```bash
cd rtx6000
cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, and TENSORFOLD_API_KEY (e.g. `openssl rand -hex 24`)
docker compose up -d
docker compose logs -f
```

> **Running on Google Colab G4 (1× RTX PRO 6000)?** Use `./colab/switch_g4_arm.sh ours` (and `./colab/switch_g4_arm.sh stock` for A/B baselines) via [`colab/`](colab/).

### Step 3 — Verify Everything in 10 Seconds

```bash
# 1. Offline proxy unit tests (canonicalization, compaction, loop-guard, Quorum-2, SSE)
python3 proxy/test_proxies.py

# 2. Live 6-gate E2E verifier against your running stack (5090: :8897, 6000: :8888)
TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  BASE_URL="http://127.0.0.1:8897" \
  MODEL="Inkling-2-Mini-Derisked" \
  python3 colab/e2e_verify_v6g.py

# 3. Full reproducible 7-test benchmark suite (KV reuse, prefill, decode, DeepConf, needles, cliff, micro-suite)
TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  python3 benchmarks/bench_suite.py --base-url http://127.0.0.1:8897 --model Inkling-2-Mini-Derisked

# 4. Optional >262K hard context-cliff compaction resilience test
TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  python3 benchmarks/test_overflow_265k.py --base-url http://127.0.0.1:8897 --tag rtx5090 --out overflow_5090.json
```

### Step 4 — Connect Any OpenAI-Compatible Client

Point **Claude Code**, **Pi**, **Codex**, **mini-swe-agent**, **OpenHands**, or `curl` at your local proxy URL (`http://127.0.0.1:8897/v1` on 5090 or `http://127.0.0.1:8888/v1` on 6000) with `Authorization: Bearer $TENSORFOLD_API_KEY`:

| Model ID Suffix | Behavior | Recommended For |
|---|---|---|
| `<model>` *(default, e.g. `Inkling-2-Mini-Derisked`)* | **Default-On Proxy** (`DEFAULT_CONSENSUS=1`): fast `N=1` path on routine turns, automatic DeepConf escalation on uncertain/deep turns, Loop-Guard, Context Compaction, `context-clamp`, canonicalization | Daily coding agents, SWE-bench, multi-turn debugging, hard math/reasoning |
| `<model>-consensus` | Explicitly forces consensus routing even if `DEFAULT_CONSENSUS=0` | Per-request opt-in consensus |
| `<model>-direct` | Raw 1-pass passthrough to TensorFold `v6h` **with** request canonicalization, Loop-Guard, Context Compaction, and transparent `context-clamp` | Lowest-latency single-pass calls & A/B benchmarking |
| `<model>-verified` *(RTX 5090 proxy `v3.3` only)* | Enables optional Docker-isolated Python execution verification (requires uncommenting the Docker socket mount in [`rtx5090/docker-compose.yml`](rtx5090/docker-compose.yml)) | Code/math tasks where you want local script execution on 5090 |

```bash
curl -s http://127.0.0.1:8897/v1/chat/completions \
  -H "Authorization: Bearer $TENSORFOLD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini-Derisked",
    "messages": [{"role": "user", "content": "Write a concise Python LRU cache with TTL support."}],
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 4096
  }' | jq -r '.choices[0].message.content'
```

---

## Architecture — What `v6h` + Proxies `v5.5`/`v3.3` Add Over Stock `v3.5`

```text
OpenAI Clients (Claude Code / Pi / Codex / mini-swe-agent / OpenHands / curl)
   │
   ├── RTX 5090 (32 GB):     http://127.0.0.1:8897/v1 ──► proxy/verify_proxy.py (v3.3)
   │     • Uncertainty-gated N=2 Tool DeepConf, Loop-Guard, Context Compaction, context-clamp
   │     • Routes to TensorFold v6h (:8899) with Paged Host KV (38 GiB) + BF16 Full-Attn KV
   │
   └── RTX PRO 6000 (96 GB): http://127.0.0.1:8888/v1 ──► proxy/consensus_v5_proxy.py (v5.5)
         • Quorum-2 Early-Cancel N=4 Tool DeepConf + 3-Wave Python-Verified DeepConf
         • Loop-Guard, Context Compaction, context-clamp, canonicalization, clean SSE
         • Routes to TensorFold v6h (:8889) with All-VRAM Paged KV (8×262K) + BF16 Full-Attn KV
```

### Foundation Inherited from Stock MiaAI-Lab TensorFold `v3.5` (Patches `0001`–`0050`)

- **NVFP4 weights + lossless 12-bit `bf16x` LM head + FP8 attention projections** with Blackwell native `sm_120` tensor-core prefill.
- **DFlash2 speculative drafter** (`7` drafts/block, full-vocabulary Block Verification) and native CUDA multimodal vision (`--vision`).
- **Patch `0050`** (stray tool-call rescue when no tools are supplied) and official sampling (`temperature=1.0`, `top_p=1.0`, `top_k=0`, `--thinking --reasoning-effort max`).

### Engine Patches `v6h` (`patches/0054`–`0061`)

| Patch | Name | Key Improvement |
|---|---|---|
| [`0054`](patches/0054-shared-kv-stack-on-v35-think-guard.patch) | Shared-KV Pool + Think Guard | Enables dynamic virtual-memory shared KV pooling (`TF_INKLING2_SHARED_KV=1`) and per-request `thinking_budget` support. |
| [`0055`](patches/0055-v6e-two-stage-think.patch) | Two-Stage Soft Thinking Landing | Injects `warn1` at `60%`, `warn2` at `85%`, and a clean non-placeholder `close` at `100%` of `thinking_budget` — eliminates empty `finish_reason=length` truncations (`3 → 0` on 100-task eval). |
| [`0056`](patches/0056-v6f-kv-warn-logprobs.patch) | `32K` `warn1` Cap, Tight KV Leases & Native Logprobs | Decouples `warn1` cap (`TF_INKLING2_THINK_WARN_MAX=32768`), bounds KV reservation to `thinking_budget + close + answer_max` (cutting queue stalls), and extracts exact zero-cost host `logprobs` (`content` + `reasoning_content`) straight from DFlash2 block verification (~0.5% delta, bit-identical outputs). |
| [`0057`](patches/0057-v6g-paged-host-kv-decode-snap-v2.patch) | **Paged 2,048-tok Global KV + P0b Pruning + P1 Decode-End Snapshotting** | Stores prefix KV in 2,048-token paged columns (all-VRAM on 96 GB 6000; seamless host RAM spill on 32 GB 5090), evicts superseded intermediate turn snapshots while pinning the system/repo root (`P0b`), and snapshots every stream's post-decode `prompt ++ emitted` KV (`P1`) → **`97.7%` decode reuse** and **`0.25s` median TTFT** on `HARD-51`. |
| [`0058`](patches/0058-v6h-mixed-kv-full-bf16.patch) | **Mixed-Precision BF16 Full-Attention KV** | `TF_INKLING2_FULL_KV_BF16=1`: keeps the 8 global full-attention visits in native **BF16** (zero long-context FP8 quantization drift, native BF16 FA2 without kv8 expand scratch) while keeping the 40 sliding visits in FP8 — fits cleanly inside **both** 32 GB RTX 5090 and 96 GB RTX PRO 6000. |
| [`0059`](patches/0059-v6h-async-dma-hot-slot-kv.patch) | **Async Pinned DMA + Zero-Copy Hot-Slot VRAM Cache** | `TF_INKLING2_HOST_ASYNC_DMA=1` + `TF_INKLING2_HOST_HOT_SLOT=1`: overlaps host KV spills/restores on a dedicated DMA stream and prefers reusing idle GPU slots whose VRAM already holds the conversation's prefix columns. |
| [`0060`](patches/0060-v6h-decode-graph-lru-and-sm120-zcap.patch) | **256-Entry LRU Wide CUDA-Graph Cache + SM120 Split-K Scaling** | Expands `wide_graphs` from 64 round-robin entries to **256 LRU entries** (eliminating graph recapture thrashing across varying stream/tile shapes) and scales `zBlocks` global decode split-K waves by GPU SM count (`max(192, sms * 4)`: `680` CTAs on 170-SM 5090, `752` CTAs on 188-SM 6000). |
| [`0061`](patches/0061-v6h-dflash2-sm120-cost-profiles.patch) | **SM120 DFlash2 Cost Profiles** | `TF_INKLING2_COST_PROFILE=sm120` (plus custom `TF_INKLING2_SHARED_COSTS_SPEC` / `TF_INKLING2_HOLD_COSTS_SPEC` overrides): calibrates multi-stream verify and DFlash2 draft-hold cost tables for Blackwell GDDR7 bandwidth instead of GB10. |

### Hardened OpenAI Proxies — `v5.5` (RTX PRO 6000) & `v3.3` (RTX 5090)

| Feature | `consensus_v5_proxy.py` (`v5.5`, 96 GB) | `verify_proxy.py` (`v3.3`, 32 GB) | Why It Matters |
|---|---|---|---|
| **Agentic Tool DeepConf** | Fast `N=1` → adaptive `N=4` with **Quorum-2 Early-Cancel** (`TOOL_QUORUM_CANCEL=1`): streams parallel lanes and cancels stragglers the instant 2 clean confident candidates agree on the exact canonical tool action | Fast `N=1` → **Uncertainty-Gated `N=2`** (`TOOL_CONSENSUS_N=2`) firing on DeepConf uncertainty (`r_mean < -0.92` / `r_tail512 < -1.10`), deep turns (`rtok >= 6000`), malformed/missing tool calls, or cap-hits | Zero latency tax on routine tool steps; cuts 6000 escalated tool latency by **`-56.2%` p50** while preserving accuracy |
| **Non-Tool Consensus** | Isolated `run_python` sandbox (`<40K` chars) + 3-Wave Sharpened DeepConf (`N=2 → N=7 → N=15` + `2×112K` escape) | Adaptive multi-horizon Consensus (`52K`/`62K` + `112K` escape) + optional `-verified` Docker Python sandbox | Lifts 100-task closed-book/tool-verified accuracy to **`92–94/100`** (`30/30` AIME 25, `15/15` Zebra, `15/15` Long-Ctx) |
| **Real-Time Loop-Guard** | `LOOP_GUARD=1` (monitors live SSE `reasoning_content` chunks; aborts runaway repetition and retries with tighter landing `<=12288`) | `LOOP_GUARD=1` (identical real-time SSE rumination guard) | Prevents stuck reasoning loops from burning minutes of wall-clock or exhausting context |
| **Prefix-Preserving Context Compaction** | `CONTEXT_COMPACT=1`: fires only above `85%` of `262K` or on `HTTP 400` (`avail < 4096`); keeps `messages[0]`, `tools`, and last 8 messages 100% verbatim while compacting old bulky tool outputs | `CONTEXT_COMPACT=1`: identical prefix-preserving compaction | Turns `>262K` hard overflow crashes (`HTTP 400`) into clean `HTTP 200` replies while preserving recent facts and normal-turn KV hits |
| **Transparent `context-clamp`** | Intercepts upstream HTTP `400` reply-token overflows on both consensus and `-direct`, clamps `max_tokens`/`thinking_budget`/`answer_max` to available room, and retries | Same transparent `context-clamp` on all routes | `49` rescues and **`0` `BadRequestError`s** across all 51 `HARD-51` repos |
| **Cache Hygiene & Telemetry** | Request canonicalization (`tools` + historical `tool_calls` JSON `sort_keys=True`), pure SSE comments (never pollutes `reasoning_content`), `prompt_tokens_details.cached_tokens` forwarding | Same canonicalization, clean SSE, and `cached_tokens` forwarding | Eliminates spurious KV cache invalidations from clients that reorder JSON keys |

#### Key Environment Variables

| Variable | Default (5090 / 6000) | Description |
|---|---|---|
| `TENSORFOLD_API_KEY` | *(required)* | Shared Bearer token enforced via constant-time comparison by both engine and proxy. |
| `TF_INKLING2_KV_HOST_GIB` | `38` / `0` | Pinned host RAM pool (GiB) for paged Global KV spill (`0` = all-VRAM on 96 GB 6000). |
| `TF_INKLING2_FULL_KV_BF16` | `1` / `1` | Keeps the 8 full-attention visits in native BF16 while 40 sliding visits stay FP8. |
| `TF_INKLING2_HOST_ASYNC_DMA` | `1` / `0` | Enables async pinned DMA overlap for host KV transfers (5090). |
| `TF_INKLING2_HOST_HOT_SLOT` | `1` / `0` | Keeps recently used prefix columns resident in idle VRAM slots (5090). |
| `TF_INKLING2_COST_PROFILE` | `sm120` / `sm120` | Selects Blackwell `sm_120` DFlash2 verify & hold cost profiles. |
| `DEFAULT_CONSENSUS` | `1` / `1` | Enables default-on proxy intelligence on the bare `<model>` ID (`0` = passthrough unless `-consensus`). |
| `TOOL_CONSENSUS_RTOK` | `6000` / `6000` | Reasoning-token threshold that triggers adaptive tool-call consensus escalation. |
| `TOOL_QUORUM_CANCEL` | — / `1` | Enables Quorum-2 early straggler cancellation on RTX PRO 6000 (`v5.5`). |
| `LOOP_GUARD` | `1` / `1` | Enables real-time SSE repetition / rumination abort-and-retry. |
| `CONTEXT_COMPACT` | `1` / `1` | Enables prefix-preserving context compaction above `85%` of `CONTEXT_WINDOW` or on overflow. |
| `CONSENSUS_PY_TOOL` | — / `1` | Enables isolated `run_python` tool for non-tool requests in `consensus_v5_proxy.py` (`0` to disable). |

---

## Verified Benchmarks (Primary-Data-Verified)

### 1. SWE-bench Pro V2 `HARD-51` (51/51 Tasks — Apples-to-Apples)

Locked `mini-swe-agent 2.4.6` scaffold (`HostMiniSweAgent`, `step_limit=120`, `reasoning_effort=max`, `max_tokens=32768`) + authoritative fresh-sandbox re-grading (`patch_replay:PatchReplayAgent`) across all 51 hard tasks, compared alongside official Scale SWE-bench Pro V2 leaderboard scores on the same `mini-swe-agent` harness:

| Hardware & Stack | Direct Pass | Fresh-Sandbox Re-Grade | Delta vs Stock | Runtime / Cache / Reliability Telemetry |
|---|---:|---:|---:|---|
| **1× RTX 5090 (32 GB)** — `Inkling-2-Mini-Derisked` + **`v6g` + `clamp`** | **38/51 (74.5%)** | **37/51 (72.55%)** | **+5.9 pp (+8.8% rel.)** | Beats Claude Sonnet 5.5 `xhigh`; `0.25s` med TTFT, `194 tok/s` med decode (`519` peak), `99.98%` req / `98.81%` tok cache hit, `97.7%` decode reuse, `49` clamp rescues, `0` timeouts |
| *Cloud API reference (Scale V2 #13)* — **Claude Sonnet 5.5 (`xhigh`)** | — | **36/51 (70.59%)** | +3.9 pp | Official Scale SWE-bench Pro V2 leaderboard (`mini-swe-agent`) |
| **1× RTX PRO 6000 (96 GB)** — `Zero-Cool-Mini` + `v6f` + Consensus `v5.3` *(pre-v6g/clamp)* | 37/51 (72.5%) | **36/51 (70.59%)** | +3.9 pp (+5.9% rel.) | Ties Claude Sonnet 5.5 `xhigh`; hit `2` `BadRequestError` + `1` timeout (the exact failure modes `v6g`/`v6h` + `v5.5` eliminate) |
| **1× RTX PRO 6000 (96 GB)** — Stock `Inkling-2-Mini` + TF `v3.5` | 38/51 (74.5%) | 34/51 (66.67%) | baseline | `3` timeouts, `2` `BadRequestError` |
| *Cloud API reference (Scale V2 #16)* — **Claude Haiku 5.5 (`high`)** | — | 27/51 (52.94%) | −13.7 pp | Official Scale SWE-bench Pro V2 leaderboard (`mini-swe-agent`) |
| **Union (5090 ∪ 6000)** | — | **39/51 (76.47%)** | +9.8 pp (+14.7% rel.) | Complementary passes across `Derisked` (5090) and `Zero-Cool-Mini` (6000) |

### 2. BEFORE (`v6g`) vs AFTER (`v6h` + Proxies `v5.5`/`v3.3`) — Primary Suite Measurements

Measured end-to-end with [`benchmarks/bench_suite.py`](benchmarks/bench_suite.py) and [`benchmarks/test_overflow_265k.py`](benchmarks/test_overflow_265k.py) on live hardware (RTX 5090 32 GB running `v6g` → `v6h` + Proxy `v3.3`; RTX PRO 6000 96 GB running `v6g` + `v5.4` → `v6h` + `v5.5`). Every figure below is taken directly from the primary JSON benchmark outputs:

| Benchmark Metric | RTX 5090 BEFORE (`v6g`) | RTX 5090 AFTER (`v6h` + `v3.3`) | 5090 Delta | RTX PRO 6000 BEFORE (`v6g` + `v5.4`) | RTX PRO 6000 AFTER (`v6h` + `v5.5`) | 6000 Delta |
|---|---:|---:|---:|---:|---:|---:|
| **Full 7-Test Suite Wall-Clock** | `133.92s` | **`118.13s`** | **`-11.8%`** | `195.33s` | **`136.84s`** | **`-29.9%`** |
| **T1: Multi-Turn KV 131K TTFT** *(100% decode reuse)* | `5.963s` | **`5.488s`** | **`-8.0%`** | `6.969s` | **`6.476s`** | **`-7.1%`** |
| **T1: Multi-Turn Engine Decode (4K → 16K → 64K)** | `416 / 347 / 303 tok/s` | **`424 / 366 / 341 tok/s`** | **`+1.8%` to `+12.7%`** | `277 / 238 / 209 tok/s` | **`318 / 290 / 237 tok/s`** | **`+13.4%` to `+22.0%`** |
| **T2: Cold Prefill (64K / 128K)** | `18,417` / `14,107 tok/s` | **`18,524` / `14,602 tok/s`** | `+0.6%` / **`+3.5%`** | `13,322` / `11,324 tok/s` | **`13,916` / `12,105 tok/s`** | **`+4.5%`** / **`+6.9%`** |
| **T3: Concurrent Decode (`n=1` / `n=2` agg.)** | `208.7` / `337.5 tok/s` | **`230.9` / `394.4 tok/s`** | **`+10.6%`** / **`+16.9%`** | `242.1` / `366.8 tok/s` | `203.9` / `314.0 tok/s`\* | `-15.8%` / `-14.4%`\* |
| **T3: Concurrent Decode (`n=4` agg., 96 GB)** | — | — | — | `483.4 tok/s` | **`503.7 tok/s`** | **`+4.2%`** |
| **T4: Tool DeepConf Latency (p50 / mean)** | `2.63s` / `2.55s` (`N=1` passthrough) | `4.31s` / `4.50s` (`N=2` active)† | `N=1 → N=2`† | `11.57s` / `9.18s` (`N=4`, `3/3`) | **`5.07s` / `4.29s`** (`Quorum-2`, `3/3`) | **`-56.2%` p50** (`-53.2%` mean) |
| **T5: 6-Needle Retrieval (96K / 160K)** | `6/6` (`6.31s`) / `6/6` (`13.34s`) | **`6/6` (`6.18s`) / `6/6` (`13.01s`)** | `-2.2%` / `-2.5%` TTFT | `6/6` (`7.64s`) / `6/6` (`15.67s`) | **`6/6` (`7.68s`) / `6/6` (`14.25s`)** | `+0.5%` / **`-9.1%` TTFT** |
| **T6: Near-Cliff 259K Context** | `HTTP 200` (`27.17s`, fact ✓) | **`HTTP 200` (`19.89s`, fact ✓)** | **`-26.8%` latency** | `HTTP 200` (`30.11s`, fact ✓) | `HTTP 200` (`41.81s`, fact ✓) | `200 OK` (Quorum-2) |
| **T7: 12-Task Micro-Suite (`8 det + 4 stoch`)** | `9/12` (`47.34s`) | `8/12` (`54.53s`) | `100%` BF16 full KV | `10/12` (`71.30s`) | **`10/12` (`58.18s`)** | **`-18.4%` wall-clock** |
| **Overflow Cliff `>262K` (~268K Prompt, 30 msgs)** | **`HTTP 400` CRASH** (`273,465` tok) | **`HTTP 200` PASS** (`40.97s`, fact ✓) | **Crash → 100% Pass** | **`HTTP 400` CRASH** (`264,618` tok) | **`HTTP 200` PASS** (`23.14s`, fact ✓, Quorum-2) | **Crash → 100% Pass** |

- **\*Note on RTX PRO 6000 T3 `n=1`/`n=2` vs T1 & `n=4`:** With `TF_INKLING2_FULL_KV_BF16=1`, full-attention visits read native BF16 KV (2× bytes vs FP8) which trades a modest amount of short-prompt single-stream memory-bandwidth speed (`n=1`/`n=2`) for zero long-context FP8 KV quantization error while **accelerating** `n=4` batched decode (`+4.2%`), multi-turn 4K–131K engine decode (`+10.8%` to `+22.0%`), 128K cold prefill (`+6.9%`), and 160K needle TTFT (`-9.1%`). Set `FULL_KV_BF16=0` in `.env` if you prefer pure FP8 KV.
- **†Note on RTX 5090 T4:** Before `v3.3`, RTX 5090 passed tool requests straight through at `N=1` (`2.63s` p50, `3/3`). After `v3.3`, uncertainty-gated `N=2` tool verification activated (`mode: tool_deepconf_5090:no_tc`, `2/3` on this 3-trial micro-probe, `4.31s` p50). Set `TOOL_CONSENSUS_ENABLE=0` in `rtx5090/.env` if you prefer pure `N=1` tool passthrough on 5090.

### 3. `Zero-Cool-Mini` Cross-Suite Verified Reference

`Blackfrost-Research/Zero-Cool-Mini` is a drop-in NVFP4 checkpoint (`312/1,244` tensors updated vs `Derisked`; all `932/932` expert, vision, and MTP tensors byte-exact) that works identically with this stack and the same `incoai/Inkling-2-Mini-DFlash2` drafter. Full SHA-256-verified trajectories and offline recomputation scripts are published at [`Blackfrost-AI/Blackfrost-Benchmarks`](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks):

![Zero-Cool-Mini: 19.5 GB NVFP4 Across 5 Verified Suites](docs/assets/zero-cool-mini-verified.png)

### 4. SWE-bench Pro V2 `pilot10` (10 Stratified Repos) & 100-Task Evaluation Suite

#### SWE-bench Pro V2 `pilot10` (Local Docker, Locked `mini-swe-agent 2.4.6` + Fresh-Sandbox Re-Grade)

| Arm | Stack | Direct Pass | Fresh-Sandbox Re-Grade | Exceptions | Avg Turns | Completion Tokens |
|---|---|---:|---:|---:|---:|---:|
| **`ours-consensus` (pure SSH)** | `Zero-Cool-Mini` + `v6f` + Consensus `v5.3` Default-On | **10/10 (100.0%)** | **9/9 exported (100%)** + `webclients` `21/21` live\* | `1`\* | — | — |
| **`ours-direct`** | `Zero-Cool-Mini` + `v6f` | **9/10 (90.0%)** | **9/10 (90.0%)** | `0` | **82.6** | **405,650 (−11.8%)** |
| **`stock`** | Official `thinkingmachines/Inkling-2-Mini` + stock `v3.5` | 9/10 (90.0%) | 8/10 (80.0%) | `0` | 84.1 | 460,134 |

- **\*Note:** On `protonmail/webclients`, `ours-consensus` passed all `21/21` required verifier tests (`reward=1.0`) right at Harbor's `3000s` wall-clock cap before `host-mini-swe-agent` exported `agent/model.patch`, so fresh-sandbox `PatchReplayAgent` covers the `9/9` (`100%`) tasks with exported patches. See [`swebench/REGRADING.md`](swebench/REGRADING.md) for the verification script, Spot recovery procedure, and Blackfrost-AI's independent `10/10` SGLang RTX PRO 6000 replication.

#### Pinned 100-Task Closed-Book / Tool-Verified Suite (`Inkling-Eval v1.0`, `n = 100`)

All runs below used the exact same pinned 100-task closed-book/tool-verified evaluation suite (deterministic `grade.py`, zero scoring changes):

| Setup | AIME 25 (30) | HE+ (20) | SuperGPQA (20) | Zebra (15) | Long-Ctx (15) | **Overall** | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Derisked` RTX PRO 6000 `v3.5` (1-pass) | 28/30 | 18/20 | 12/20 | 15/15 | 14/15 | **87/100** | `1.09M` |
| `Zero-Cool` RTX PRO 6000 `v3.5` (1-pass) | 26/30 | 18/20 | 14/20 | 15/15 | 15/15 | **88/100** | `0.98M` |
| `Zero-Cool` RTX PRO 6000 `v6f` + `v4.0` | 29/30 | 18/20 | 14/20 | 15/15 | 14/15 | **90/100** | `4.74M` |
| `Zero-Cool` RTX PRO 6000 `v6f` + `v4.1` | 29/30 | 18/20 | 14/20 | 15/15 | 15/15 | **91/100** | `5.14M` |
| **`Zero-Cool` RTX PRO 6000 `v6f` + `v5.2` (Py+DC)** | **30/30** | **18/20** | 14/20 | **15/15** | **15/15** | **92/100** | `4.94M` |
| `Zero-Cool` RTX 5090 `v6f` + `v3.1` | **30/30** | **18/20** | 14/20 | **15/15** | **15/15** | **92/100** | `2.00M` |
| **`Derisked` RTX 5090 `v6f` + `v3.1`** | **30/30** | **18/20** | **16/20** | **15/15** | **15/15** | **94/100** | `2.75M` |
| *Frontier cloud reference (`gemini-4-neon-high`)* | 30/30 | 19/20 | 19/20 | 15/15 | 15/15 | **98/100** | — |

### 5. Empirical Decisions — What Worked vs What We Rejected

| Hypothesis Tested | Measured Result | Decision |
|---|---|---|
| `temperature=1.0` vs `0.95` (paired 100-task A/B) | `94/100` (`65m 27s`) vs `92/100` (`68m 59s`, `-2` AIME) | **Keep `temp=1.0`** (both more accurate and 5.9% faster) |
| Generic REPL `run_python` (`effort=high`, `tb=16K`) | `83/100` (`-6 pp` regression; rushed brittle scripts) | **Rejected** generic REPL; kept `effort=max`, `52K/62K` budgets, DeepConf-first ranking (`92/100`) |
| LLM MCQ Arbiter & Colleague-Draft Self-Critique | Strong recency/confirmation bias (`4/4` recency on `supergpqa_09`, `4/4` wrong on `19`) | **Removed** MCQ arbiters; replaced with Wave-3 `N=15` Sharpened Relative DeepConf (`beta=5.0`) |
| `escape + panic` weight (`0.70` vs `0.25`) | `0.70` let a panicked escape trace override `2×` natural `60` on `aime25_13` | **Fixed** to `0.25` → restored **`30/30 (100%)` AIME 25** |
| Tool injection on long-context (`>=40K` chars) | Broke 32K/64K VRAM prompt cache reuse | **Bypassed** `run_python` for `>=40K` chars → **`15/15 (100%)` Long-Ctx** |
| SWE-bench Pro on Apple Silicon Docker | Task images are `linux/amd64`, Harbor sidecar builds `linux/arm64` | Pre-pull task images with `--platform linux/amd64`, run Harbor with `DOCKER_DEFAULT_PLATFORM` **unset** |

---

## Security & Threat Model

- **Localhost-only by default + constant-time auth:** Both Docker Compose stacks bind ports strictly to `127.0.0.1` (`:8897`/`:8899` on RTX 5090, `:8888`/`:8889` on RTX PRO 6000), and both proxies enforce constant-time Bearer token verification against `TENSORFOLD_API_KEY`.
- **`run_python` execution surface:** For non-tool requests (`<40K` chars), `consensus_v5_proxy.py` can execute LLM-generated Python via `run_python` (`CONSENSUS_PY_TOOL=1` by default, with `15s` timeout and `2 GiB` memory limit). Set `CONSENSUS_PY_TOOL=0` to disable Python execution entirely.
- **Isolation guidance:** For untrusted prompts or shared networks, **always** run the proxy inside the provided Docker Compose containers ([`rtx5090/`](rtx5090/) or [`rtx6000/`](rtx6000/)) rather than bare-metal host Python, do not mount `/var/run/docker.sock` unless you explicitly trust callers of `-verified`, and **never** bind `0.0.0.0` without strong `TENSORFOLD_API_KEY` authentication plus container/network isolation.

---

## Running SWE-bench Pro V2 Locally

Prepare the pinned SWE-bench Pro V2 checkout in a sibling directory (Python `3.12`):

```bash
export INKLING_ROOT="$(pwd -P)"
export SWEBENCH_ROOT="$(dirname "$INKLING_ROOT")/SWE-bench_Pro-os"
git clone https://github.com/scaleapi/SWE-bench_Pro-os.git "$SWEBENCH_ROOT"
git -C "$SWEBENCH_ROOT" checkout --detach 66f92766bba642462d4bbe5479e83f91f9211862
python3.12 -m venv "$SWEBENCH_ROOT/.venv"
"$SWEBENCH_ROOT/.venv/bin/python" -m pip install 'harbor==0.22.0' 'mini-swe-agent==2.4.6'
"$SWEBENCH_ROOT/.venv/bin/python" "$SWEBENCH_ROOT/v2/tooling/make_subset.py" \
  "$SWEBENCH_ROOT/v2/tasks" "$INKLING_ROOT/swebench/pilot10_ids.txt" "$SWEBENCH_ROOT/datasets/pilot10"
```

Point `OPENAI_API_BASE` at your running proxy (`:8897` on 5090 or `:8888` on 6000), run patch generation, and run authoritative fresh-sandbox re-grading:

```bash
export OPENAI_API_BASE="http://127.0.0.1:8897/v1"
export OPENAI_API_KEY="$TENSORFOLD_API_KEY"

"$INKLING_ROOT/swebench/run_inkling_swebench.sh" openai/Inkling-2-Mini-Derisked \
  sbp-pilot10-local datasets/pilot10 1 docker

cd "$SWEBENCH_ROOT"
PYTHONPATH=v2/tooling .venv/bin/harbor run -p datasets/pilot10 -e docker -n 1 \
  -a patch_replay:PatchReplayAgent -m replay \
  --ak source_job=jobs/sbp-pilot10-local \
  --job-name sbp-pilot10-local-regrade
```

Verify completeness and patch integrity with `python3 swebench/verify_regrade.py` — see [`swebench/REGRADING.md`](swebench/REGRADING.md).

---

## Repository Layout

```text
inkling-2-mini-rtx/
├── rtx5090/
│   ├── docker-compose.yml       # Turnkey 1x RTX 5090 (32 GB) v6h + Verify Proxy v3.3 stack (:8897)
│   └── .env.example             # Ready-to-copy env template (KV_HOST_GIB=38, FULL_KV_BF16=1)
├── rtx6000/
│   ├── docker-compose.yml       # Turnkey 1x RTX PRO 6000 (96 GB) v6h + Consensus Proxy v5.5 stack (:8888)
│   └── .env.example             # Ready-to-copy env template (All-VRAM 8x262K, Quorum-2)
├── scripts/
│   └── build_v6h.sh             # Reproducible TensorFold v6h image builder (--cpu x86_64_v3, --export-tarball)
├── patches/
│   ├── 0054-shared-kv-stack-on-v35-think-guard.patch
│   ├── 0055-v6e-two-stage-think.patch
│   ├── 0056-v6f-kv-warn-logprobs.patch
│   ├── 0057-v6g-paged-host-kv-decode-snap-v2.patch
│   ├── 0058-v6h-mixed-kv-full-bf16.patch
│   ├── 0059-v6h-async-dma-hot-slot-kv.patch
│   ├── 0060-v6h-decode-graph-lru-and-sm120-zcap.patch
│   └── 0061-v6h-dflash2-sm120-cost-profiles.patch
├── proxy/
│   ├── consensus_v5_proxy.py    # Consensus Proxy v5.5 (96 GB: Quorum-2 N=4 Tool DeepConf + Py-Verified 3-Wave)
│   ├── verify_proxy.py          # Verify Proxy v3.3 (32 GB: Uncertainty-Gated N=2 + Loop-Guard + Compaction)
│   └── test_proxies.py          # Offline unit tests for both proxies
├── benchmarks/
│   ├── bench_suite.py           # 7-test reproducible BEFORE/AFTER suite (KV, prefill, decode, DeepConf, needles, cliff)
│   └── test_overflow_265k.py    # >262K hard context-cliff compaction resilience test
├── colab/
│   ├── inkling2-colab           # Start/stop/tunnel/status controller for Colab G4 (RTX PRO 6000)
│   ├── inkling2_mini_colab_g4.sh# Bare-metal Colab G4 TensorFold server launcher
│   ├── switch_g4_arm.sh         # Cleanly switch G4 between `stock`, `derisked`, and `ours`
│   ├── e2e_verify_v6g.py        # 6-gate live E2E release verifier
│   └── bench_v35.py             # Multi-stream decode & prefill micro-benchmark
├── swebench/
│   ├── mini_inkling_local.yaml  # Locked HostMiniSweAgent config (step_limit=120, effort=max, max_tokens=32768)
│   ├── run_inkling_swebench.sh  # SWE-bench Pro V2 runner with Apple Silicon amd64 pre-pull
│   ├── compare_jobs.py          # Side-by-side Harbor job comparator
│   ├── verify_regrade.py        # Paired direct + fresh-sandbox regrade verifier
│   ├── pilot10_ids.txt          # Stratified 10-repo SWE-bench Pro V2 pilot manifest
│   └── REGRADING.md             # Verification instructions, Spot recovery & SGLang baseline
├── docs/
│   └── assets/
│       ├── rtx5090-hard51-vs-sonnet55.png
│       └── zero-cool-mini-verified.png
├── LICENSE                      # Apache License 2.0
├── NOTICE                       # Upstream & third-party license notices (TensorFold, MiaAI-Lab, Thinking Machines, Inco AI)
└── CREDITS.md                   # Full attribution roll
```

---

## Credits & License

This recipe builds directly on the foundational open-source work of:

- **Ash** ([GitHub `@ashhart`](https://github.com/ashhart) · [X `@ashxhart`](https://x.com/ashxhart)) — original creator & author of [**TensorFold**](https://github.com/ashhart/TensorFold) (`tensorfold-native`), the Zig/CUDA inference engine at the heart of this stack.
- **Mia (`MiaAI-Lab`)** ([GitHub `MiaAI-Lab`](https://github.com/MiaAI-Lab) · [X `@MiaAI_lab`](https://x.com/MiaAI_lab)) — original author of the [**Inkling-2-Mini RTX PRO 6000**](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold) and [**DGX Spark**](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) TensorFold recipes (`v1`–`v3.5`, patches `0001`–`0050`), whose `sm_120` kernels, DFlash2 integration, and `v3.5` foundation make `v6h` possible.
- **Blackfrost-AI** ([GitHub `Blackfrost-AI`](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks) · [X `@Blackfrost_SI`](https://x.com/Blackfrost_SI)) — [`Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) & [`Zero-Cool-Mini`](https://huggingface.co/Blackfrost-Research/Zero-Cool-Mini) weights and independent SWE-bench Pro V2 SGLang replication.
- **Thinking Machines Lab** ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) — base Inkling-2-Mini looped MoE model, & **Inco AI** ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)) — Apache-2.0 DFlash2 block-diffusion speculative drafter.

All patches (`0054`–`0061`), OpenAI proxies, Docker Compose recipes, scripts, benchmarks, and documentation in this repository are licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

Model weights and speculative drafters are **not** included in this repository and remain subject to their respective upstream licenses (Thinking Machines Lab Apache-2.0 + Model Acceptable Use Policy, Blackfrost-AI / Blackfrost-Research derivative terms, and Inco AI Apache-2.0). See [`NOTICE`](NOTICE) and [`CREDITS.md`](CREDITS.md) for complete third-party notices and acknowledgments.
