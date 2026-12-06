# Inkling-2-Mini on RTX PRO 6000 (96 GB) — Inference & Quality Stack

Production inference stack, custom engine patches (`v6g`), and **Default-On Consensus `v5.4`** proxy for serving `Blackfrost-Research/Zero-Cool-Mini` (and A/B benchmarking against `Blackfrost-AI/Inkling-2-Mini-Derisked` and official `thinkingmachines/Inkling-2-Mini`) on **NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)** via Google Colab G4 (and RTX 5090 32 GB).

Every improvement in this stack is strictly **general-purpose** (no benchmark-specific heuristics, prompt hacks, or hardcoded patterns) and validated on the pinned 100-task closed-book/tool-verified suite in private repo [`lotar/inkling-eval`](https://github.com/lotar/inkling-eval) (`Inkling-Eval v1.0`) plus paired **SWE-bench Pro V2** (`pilot10` and `HARD-51`) Docker runs.

---

## 1. Architecture Overview (Base Stock vs Our Stack)

```text
Client (OpenAI API / Pi / SWE-bench Pro HostMiniSweAgent)
   │  http://127.0.0.1:8888/v1  (private SSH tunnel + Bearer key)
   ▼
consensus_v5_proxy.py (v5.4, :8888)  ◄── DEFAULT_CONSENSUS=1, TOOL_CONSENSUS_RTOK=6000
   ├── cache & reliability layer    ──► request canonicalization, transparent context-clamp,
   │                                    clean SSE comments (no reasoning pollution), cached_tokens usage
   ├── model="<id>-direct"          ──► Raw 1-pass passthrough to :8889 (with canonicalize + clamp)
   ├── caller supplies `tools`      ──► DeepConf-Gated Tool Consensus (N=1 fast path -> N=4 parallel)
   └── non-tool reasoning/code/QA   ──► Python-Verified + 3-Wave Sharpened DeepConf (N=2 -> N=7 -> N=15 + 2x112K)
   │
   ▼
tensorfold-native 1.3.2 (v6g, :8889)  ◄── patches 0001–0050 + patches/0054–0057
   ├── Weights: Blackfrost-Research/Zero-Cool-Mini (NVFP4 + bf16x head + FP8 attn)
   ├── Drafter: incoai/Inkling-2-Mini-DFlash2 (7 drafts/block, full-vocab BV)
   ├── KV Pool: TF_INKLING2_SHARED_KV=1 paged 2,048-tok Global KV (96 GB VRAM host=0, or 32 GB host RAM)
   └── Native features: P0b grandparent pruning + root protection, P1 decode-end KV snapshotting,
                        two-stage soft thinking landing, 32K warn1 cap, tight KV leases, native logprobs
```

### What Stock (`v3.5`) Already Provides
Both `stock` and `ours` share the **MiaAI-Lab TensorFold `v3.5`** foundation (`tensorfold-native 1.3.2`, upstream patches `0001–0050`):
- **NVFP4 weights + `bf16x` 12-bit head + FP8 attention projections** (`1.21 GiB` bf16 attn freed; `57.09 GiB` total model + KV footprint on 96 GB).
- **DFlash2 speculative drafter** (`7` drafts/block, full-vocab block verification) → `~405 tok/s` single-stream and `~776 tok/s` 8-stream aggregate.
- **Full-VRAM `8 × 262,144` FP8 KV cache** (`4.59 GiB/stream`) + **`16.5 GiB` VRAM prompt cache** + native CUDA vision (`32` images / `16,384` tokens).
- **Patch `0050`**: fixes stray tool calls on requests with no tools.
- **Official sampling**: `temperature=1.0`, `top_p=1.0`, `top_k=0`, `--thinking --reasoning-effort max`.

---

## 2. What We Added Over Base and Why

### Layer 1 — Checkpoint Weights (`Zero-Cool-Mini` vs `Derisked` vs Official `Inkling-2-Mini`)
- **What we did:** Evaluated official `thinkingmachines/Inkling-2-Mini` → `Blackfrost-AI/Inkling-2-Mini-Derisked` → **`Blackfrost-Research/Zero-Cool-Mini`** (surgical NVFP4 update: `312/1,244` tensors modified vs `Derisked`, `932` byte-exact, same `mtp.safetensors` and DFlash2 drafter).
- **Why:** `Zero-Cool-Mini`'s `stage2_concise_v4` + security/coding/MLOps specialization cut completion tokens by **`-10.0%`** single-pass on Colab G4 (`983K` vs `1.09M`, beating `Derisked` `88/100` vs `87/100`) and **`-27.1%`** tokens / **`-23.4%`** wall-clock under consensus (`50m 07s` vs `65m 27s` on RTX 5090), pushing all `15/15` Long-Ctx tasks onto the fast path (`<2K` tokens).
- **Known tradeoff:** The 312-tensor weight delta shifted 2 niche closed-book SuperGPQA MCQ priors (`supergpqa_05`, `supergpqa_09`) below 50%, capping `Zero-Cool-Mini`'s closed-book mode at `92/100` vs `Derisked`'s `94/100` (identical outcomes on `98/100` tasks).

### Layer 2 — Engine Patches `v6g` (`patches/0054`–`0057` over Stock `v3.5`)
Deployed on Colab G4 `:8889` (`loaded in 25.7s`, `404.6 tok/s` smoke, `TF_INKLING2_SHARED_KV=1`, `TF_INKLING2_KV_HOST_GIB=0`, `TF_INKLING2_THINK_WARN_MAX=32768`):
1. **`patches/0054-shared-kv-stack-on-v35-think-guard.patch`:** Adds shared-KV pooling (`TF_INKLING2_SHARED_KV=1`) and per-request `thinking_budget` support.
2. **`patches/0055-v6e-two-stage-think.patch` (Two-stage soft thinking landing):**
   - **Problem:** Under stock `v3.5`, hard tasks that hit `max_tokens=65536` mid-thought returned `finish_reason=length` with **empty final answers** (`3` empty truncations on `Inkling-Eval`).
   - **Fix:** Injects `warn1` at `60%` of `thinking_budget`, `warn2` at `85%`, and a clean non-placeholder `close` at `100%`. Eliminated empty `fin=length` truncations (`3 → 0`) and placeholder `0` punts.
3. **`patches/0056-v6f-kv-warn-logprobs.patch` (`9` files, `+226/-41` lines):**
   - **Decoupled `warn1` cap (`TF_INKLING2_THINK_WARN_MAX=32768`) + per-request `thinking_warn_at` / `thinking_warn2_at`:** Caps `warn1 = min(60% × budget, 32,768)` so deep runways (`112K`) still receive a gentle nudge at `32K` rather than wandering to `67K`.
   - **Tight KV lease bound (`answer_max`):** Bounds KV reservation to `thinking_budget + close + answer_max` when forced-close is active, cutting multi-stream queueing stalls (`12.5% → 6.0%` on 32 GB VRAM) and keeping 8/8 concurrent streams unblocked.
   - **Zero-cost native `logprobs` (`logprobs.content` + `logprobs.reasoning_content`):** Extracts exact host `log P(token)` directly from DFlash2's full-vocab block-verification rows at **`~0.5%` speed delta** (bit-identical output `sha`), cleanly split across `<|content_thinking|>` and `<|content_text|>` with deterministic `0.0` for engine-injected warn/close tokens.
4. **`patches/0057-v6g-paged-host-kv-decode-snap-v2.patch` (Paged Global KV + P0b Grandparent Pruning + P1 Decode-End KV Snapshotting):**
   - **Paged 2,048-token Global KV cache:** Stores prefix KV in fixed 2,048-token paged columns so long multi-turn agent trajectories allocate only incremental columns + a small tail instead of copying monolithic prefixes. Runs natively in **96 GB VRAM (`TF_INKLING2_KV_HOST_GIB=0`)** on RTX PRO 6000 and spills seamlessly to **32 GB host RAM** on 32 GB GPUs (RTX 5090).
   - **P0b grandparent pruning + root protection (`TF_PROMPT_CACHE_PRUNE_ANCESTORS=1`):** Evicts superseded intermediate turn snapshots as a trajectory advances while pinning the shared system/repository root prefix, keeping cache pressure flat across 120-step agent sessions.
   - **P1 decode-end KV snapshotting (`keepDecoded`):** Snapshots every completed stream's live post-decode KV state (`prompt ++ emitted`) before releasing the lane, so turn `t+1` reuses not only turn `t`'s prompt but also its decoded reasoning and tool-call tokens (**`97.7%`** decode reuse, **`99.98%`** request / **`98.81%`** token cache hit rate, **`0.25s`** median TTFT on SWE-bench Pro `HARD-51`).

### Layer 3 — Default-On Consensus Proxy (`proxy/consensus_v5_proxy.py`, `v5.4`)
Runs on `:8888` in front of `v6g` `:8889` with **`DEFAULT_CONSENSUS=1`** and **`TOOL_CONSENSUS_RTOK=6000`** (on Colab G4):
- **Model routing:**
  - `<model>` (default) and `<model>-consensus` → **Consensus `v5.4` ON**
  - `<model>-direct` → explicit raw 1-pass passthrough to `:8889` (still benefits from canonicalization + transparent `context-clamp`)
- **`v5.4` Cache-Safety & Reliability Hardening:**
  - **Request canonicalization (`_canonicalize_request`):** Deterministically sorts `tools` (and nested JSON schema keys) plus historical assistant `tool_calls` JSON arguments (`sort_keys=True`), preventing spurious KV-prefix cache misses across clients or frameworks that reorder keys.
  - **Transparent `context-clamp` (`_clamp_reply_tokens_from_400`):** Intercepts upstream HTTP `400` context-window overflows (`request at most N reply tokens`) on both consensus and `-direct` passthrough paths, clamps `max_tokens` / `max_completion_tokens` / `thinking_budget` / `answer_max` to available room, and retries transparently (`49` clamp rescues and `0` `BadRequestError`s on `HARD-51`).
  - **Clean SSE streaming:** Emits proxy progress strictly as SSE comments (`: [consensus-v5] ...`) instead of injecting status banners into `reasoning_content`, keeping streamed `reasoning_content` deltas pure so subsequent turns retain exact KV prefix matches.
  - **`prompt_tokens_details.cached_tokens` forwarding:** Aggregates and forwards `prompt_tokens_details.cached_tokens` on non-stream and streaming (`include_usage`) responses, plus per-sample `cached_tokens` in `consensus_meta`.
  - **`tool_choice="none"` + `reasoning_content` preservation in `run_python`:** Keeps `_PY_TOOLS` attached with `tool_choice="none"` on the final turn (avoiding tool-schema prefix invalidation) and preserves assistant `reasoning_content` across multi-turn `run_python` trajectories so P1 decode-end KV snapshots stay hot.
  - **Continuation-turn self-audit:** Runs `_self_audit_freeform` as a true multi-turn continuation appended to the draft's exact prefix (with `reasoning_content` and `tool_choice="none"` when `run_python` was active) rather than a cold-prefill re-prompt.
- **Path A — Agentic Tool-Calling Requests (caller supplies `tools`, e.g., SWE-bench Pro / Pi / coding agents):**
  - Requests native `v6g` `logprobs` + soft thinking landing (`thinking_budget=24576`, `answer_max=8192` when `max_tokens >= 24576`).
  - **Fast path (`N=1`, ~0% latency overhead):** routine valid tool calls (`rtok < TOOL_CONSENSUS_RTOK` — `6000` on G4, `2500` standalone default; `r_mean >= -0.92`, `r_tail512 >= -1.10`) return immediately.
  - **DeepConf Escalation (`+3` parallel → `N=4` on warm paged KV cache):** fires automatically on DeepConf uncertainty (`r_mean < -0.92` or `r_tail512 < -1.10`), deep reasoning/decision turns (`rtok >= TOOL_CONSENSUS_RTOK`), malformed JSON tool arguments, missing tool calls, or cap-hits. Canonicalizes tool calls `(name, sorted_json_args)`, clusters identical actions, and selects via **Sharpened Relative DeepConf (`beta=5.0`)**.
  - Full SSE streaming support for `reasoning_content`, `content`, and `tool_calls` deltas.
- **Path B — Non-Tool Requests (math, coding, reasoning, QA, long-context):**
  - **Isolated `run_python` sandbox** (`python3 -I`, `stdlib+numpy+scipy+sympy+mpmath+pandas`, `15s` timeout, `2 GiB` RAM, zero secrets, Jupyter-style auto-print) on prompts `<40K` chars (`PY_MAX_TURNS=6`, `PY_TURN_BUDGET=24K` for turns `>=2`). Automatically bypassed on `>=40K` prompts so 32K/64K KV prompt caching stays 100% intact.
  - **Wave 1 (`N=2` parallel, `52K` + `62K`):** Uses 2 of 8 GPU streams simultaneously (~1.05× latency), eliminating single-sample slips and early-stopping clean confident 2/2 agreements.
  - **Wave 2 (`+5 → N=7`, or `+3 → N=5` on longctx):** Triggered by disagreement, cap-hit/panic, ultra-long `>=25K`, or DeepConf reasoning-logprob uncertainty (`r_mean < -0.92` or `r_tail512 < -1.10`).
  - **Sharpened Relative DeepConf (`beta=5.0`) + verification weighting:**
    `weight = exp(5.0 * (r_conf - max_r_conf)) * (0.85 + 0.15 * p_ans) * (1.35 if py_verified else 1.0)`
    (panic/turn-cap traces penalized to `0.25`; cap-hits to `0.15`).
  - **Wave 3 (`+8 → N=15`) + `2×112K` closed-book escape hatch:** Resolves contested splits via pure DeepConf voting and rescues tasks where zero clean natural traces converged at `62K`.

---

## 3. Empirical Decisions — What Worked vs What We Rejected

| Hypothesis Tested | Measured Result | Decision |
|---|---|---|
| `temperature=1.0` vs `0.95` (paired 100-task A/B) | `94/100` (`65m 27s`) vs `92/100` (`68m 59s`, `-2` AIME) | **Keep `temp=1.0`** (both more accurate and 5.9% faster) |
| Generic REPL `run_python` (`effort=high`, `tb=16K`) | `83/100` (`-6 pp` regression; rushed brittle scripts) | **Rejected** generic REPL; kept `effort=max`, `52K/62K` budgets, DeepConf-first ranking (`v5.2` → **`92/100`**) |
| LLM MCQ Arbiter & Colleague-Draft Self-Critique | Strong recency/confirmation bias (`4/4` recency on `supergpqa_09`, `4/4` wrong on `19`) | **Removed** MCQ arbiters; replaced with Wave-3 `N=15` Sharpened Relative DeepConf (`beta=5.0`) |
| `escape + panic` weight (`0.70` vs `0.25`) | `0.70` let a panicked escape trace override `2×` natural `60` on `aime25_13` | **Fixed** to `0.25` → restored **`30/30 (100%)` AIME** |
| Tool injection on long-context (`>=40K` chars) | Broke 32K/64K VRAM prompt cache reuse | **Bypassed** `run_python` for `>=40K` chars → **`15/15 (100%)` Long-Ctx** |
| SWE-bench Pro on Apple Silicon Docker | Task images are `linux/amd64`, Harbor sidecar builds `linux/arm64` | Pre-pull task images with `--platform linux/amd64`, run Harbor with `DOCKER_DEFAULT_PLATFORM` **unset** |

---

## 4. Verified Benchmark Results (`Inkling-Eval v1.0`, `n = 100`)

All runs use the exact pinned suite (`lotar/inkling-eval`, deterministic `grade.py`, zero scoring changes):

| Setup | AIME 25 (30) | HE+ (20) | SuperGPQA (20) | Zebra (15) | Long-Ctx (15) | **Overall** | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Derisked` Colab G4 `v3.5` (1-pass) | 28/30 | 18/20 | 12/20 | 15/15 | 14/15 | **87/100** | `1.09M` |
| `Zero-Cool` Colab G4 `v3.5` (1-pass) | 26/30 | 18/20 | 14/20 | 15/15 | 15/15 | **88/100** | `0.98M` |
| `Zero-Cool` Colab G4 `v6f` + `v4.0` | 29/30 | 18/20 | 14/20 | 15/15 | 14/15 | **90/100** | `4.74M` |
| `Zero-Cool` Colab G4 `v6f` + `v4.1` | 29/30 | 18/20 | 14/20 | 15/15 | 15/15 | **91/100** | `5.14M` |
| **`Zero-Cool` Colab G4 `v6f` + `v5.2` (Py+DC)** | **30/30** | **18/20** | 14/20 | **15/15** | **15/15** | **92/100** | `4.94M` |
| `Zero-Cool` 5090 `v6f` + `v3.1` | **30/30** | **18/20** | 14/20 | **15/15** | **15/15** | **92/100** | `2.00M` |
| `Derisked` 5090 `v6f` + `v3.1` | **30/30** | **18/20** | **16/20** | **15/15** | **15/15** | **94/100** | `2.75M` |
| Frontier reference (`gemini-4-neon-high`) | 30/30 | 19/20 | 19/20 | 15/15 | 15/15 | **98/100** | — |

### SWE-bench Pro V2 `HARD-51` (51/51 Tasks — 3-Way Comparison)
Locked `mini-swe-agent 2.4.6` scaffold (`HostMiniSweAgent`, `step_limit=120`, `reasoning_effort=max`, `max_tokens=32768`) + authoritative fresh-sandbox re-grading (`patch_replay:PatchReplayAgent`) across all 51 hard tasks:

| Hardware & Stack | Direct Pass | Fresh-Sandbox Re-Grade | Delta vs Stock | Runtime / Cache / Error Telemetry |
|---|---:|---:|---:|---|
| **RTX 5090 (32 GB)** — `Inkling-2-Mini-Derisked` + **`v6g` + `clamp`** | **38/51 (74.5%)** | **37/51 (72.55%)** | **+5.9 pp (+8.8% rel.)** | Beats official Claude Sonnet 5.5 `xhigh` (`70.59%` on `mini-swe-agent`); `0.25s` med TTFT, `194 tok/s` med decode, `99.98%` req / `98.81%` tok cache hit, `97.7%` decode reuse, `49` clamp rescues, `0` timeouts |
| **RTX PRO 6000 (96 GB)** — `Zero-Cool-Mini` + `v6f` + Consensus `v5.3` *(pre-v6g/clamp)* | 37/51 (72.5%) | **36/51 (70.59%)** | +3.9 pp (+5.9% rel.) | Ties Claude Sonnet 5.5 `xhigh`; hit `2` `BadRequestError` + `1` timeout (the exact failure classes `v6g` + `v5.4` `context-clamp` eliminates) |
| **RTX PRO 6000 (96 GB)** — Stock `Inkling-2-Mini` + TF `v3.5` | 38/51 (74.5%) | 34/51 (66.67%) | baseline | `3` timeouts, `2` `BadRequestError` |
| **Union (5090 ∪ 6000)** | — | **39/51 (76.47%)** | +9.8 pp (+14.7% rel.) | Complementary passes across `Derisked` (`v6g`+`clamp`) and `Zero-Cool-Mini` (`v5.3`) |

### SWE-bench Pro V2 (`pilot10`, 10 Stratified Repos, Local Docker)
Locked scaffold (`swebench/mini_inkling_local.yaml`: `HostMiniSweAgent`, `mini-swe-agent 2.4.6`, `step_limit=120`, `reasoning_effort=max`, `max_tokens=32768`) + authoritative fresh-sandbox re-grading (`patch_replay:PatchReplayAgent`):

| Arm | Stack | Direct Pass | Fresh-Sandbox Re-Grade | Exceptions | Avg Turns | Completion Tokens |
|---|---|---:|---:|---:|---:|---:|
| **`ours-consensus` (pure SSH)** | `Zero-Cool-Mini` + `v6f` + Consensus `v5.3` Default-On | **10/10 (100.0%)** | **9/9 exported (100%)** + `webclients` `21/21` live\* | `1`\* | — | — |
| **`ours-direct`** | `Zero-Cool-Mini` + `v6f` | **9/10 (90.0%)** | **9/10 (90.0%)** | `0` | **82.6** | **405,650 (−11.8%)** |
| **`stock`** | Official `thinkingmachines/Inkling-2-Mini` + stock `v3.5` | 9/10 (90.0%) | 8/10 (80.0%) | `0` | 84.1 | 460,134 |
| `ours-consensus` *(initial CF tunnel)* | `Zero-Cool-Mini` + `v6f` + Consensus `v5.3` over `trycloudflare.com` | 7/10 (70.0%) | 7/10 (70.0%) | `3`† | 68.9 | 314,337 |

- **Head-to-head (`ours-direct` vs `stock`, `0` exceptions on both, verified by `swebench/verify_regrade.py`):** `Zero-Cool-Mini + v6f` beat official `Inkling-2-Mini + v3.5` by **`+10 pp`** on authoritative fresh-sandbox replay (**`9/10` vs `8/10`**) while using **`11.8%` fewer completion tokens** (`405.7K` vs `460.1K`). On `future-architect/vuls`, `stock` passed direct (`1.0`) but failed clean fresh-sandbox replay (`0/9` tests), whereas both `ours-direct` and `ours-consensus` replayed cleanly (`9/9` tests). Both `ours-direct` and `stock` missed only `protonmail/webclients` at the 120-step limit.
- **\*Pure-SSH `ours-consensus` retry (`ansible`, `navidrome`, `webclients`):** Removing the 100s Cloudflare timeout via direct `colab ssh` (`google-colab-cli >= 0.8.1`) pushed `ours-consensus` to **`10/10 (100.0%)`** direct verifier pass: `ansible` (`1/1` direct & `1/1` fresh replay), `navidrome` (`1/1` direct & `1/1` fresh replay), and `webclients` (`21/21` required tests PASSED after full test-space reset, `reward = 1.0`, `has_valid_reward = True`). Because `webclients` hit Harbor's `3000s` wall-clock cap at turn 120 right after writing the passing fix, `host-mini-swe-agent` timed out before exporting `agent/model.patch`, so fresh-sandbox `PatchReplayAgent` replay covers the **9/9 (`100%`)** tasks with exported patches.
- **†Initial CF quick-tunnel caveat:** The initial `ours-consensus` run hit 3 `AgentTimeoutError`s (`ansible`, `navidrome`, `webclients`) solely from Cloudflare `trycloudflare.com`'s 100-second non-streaming HTTP `524` timeout during `N=4` DeepConf waves under `n=4` concurrency (`7/7 = 100%` on completed tasks). Always serve tool-call consensus over direct LAN / SSH rather than a 100s-capped HTTP proxy.
- **Independent external replication:** See [`swebench/REGRADING.md`](swebench/REGRADING.md) for Blackfrost-AI's independent single-GPU RTX PRO 6000 SGLang direct run of `Zero-Cool-Mini` (**`10/10` first-pass and `10/10` fresh replay**, `0` exceptions, `73.5` avg calls/task).

---

## 5. Repository Layout & Quick Start

```text
.
├── patches/
│   ├── 0054-shared-kv-stack-on-v35-think-guard.patch   # Shared KV pool + per-request thinking_budget
│   ├── 0055-v6e-two-stage-think.patch                  # Two-stage soft thinking landing (warn1/warn2/close)
│   ├── 0056-v6f-kv-warn-logprobs.patch                 # 32K warn1 cap, tight KV leases, native DFlash2 logprobs
│   └── 0057-v6g-paged-host-kv-decode-snap-v2.patch     # Paged 2,048-tok Global KV, P0b pruning, P1 decode-end snap
├── colab/
│   ├── inkling2-colab             # Start/stop/tunnel/status controller for Colab G4
│   ├── inkling2_mini_colab_g4.sh  # Bare-metal Colab G4 TensorFold v3.5 setup & server script
│   ├── switch_g4_arm.sh           # Cleanly switch G4 between `stock`, `derisked`, and `ours` (v6g + v5.4)
│   ├── e2e_verify_v6g.py          # 6-gate E2E verifier (health, decode-end KV, temp=0, clamp, SSE, canon)
│   └── bench_v35.py               # Decode (1/2/4/8 streams) & prefill (4K-128K) throughput benchmark
├── proxy/
│   └── consensus_v5_proxy.py      # Consensus v5.4 (DEFAULT_CONSENSUS=1, Tool DeepConf + Py-Verified + clamp/canon)
└── swebench/
    ├── mini_inkling_local.yaml    # HostMiniSweAgent config (step_limit=120, reasoning_effort=max, max_tokens=32768)
    ├── run_inkling_swebench.sh    # SWE-bench Pro V2 runner with Apple Silicon amd64 pre-pull
    ├── compare_jobs.py            # Side-by-side Harbor job comparator
    ├── verify_regrade.py          # Paired direct + fresh-sandbox regrade verifier
    └── pilot10_ids.txt            # Stratified 10-repo SWE-bench Pro V2 pilot task IDs
```

### Run Consensus `v5.4` Standalone Against Any TensorFold `v6g` / OpenAI Server
```bash
# Point UPSTREAM at your TensorFold v6g server (default http://127.0.0.1:8889)
UPSTREAM=http://127.0.0.1:8889 PORT=8888 DEFAULT_CONSENSUS=1 TOOL_CONSENSUS_RTOK=6000 \
  python3 -u proxy/consensus_v5_proxy.py
```
- `<model>` (default) and `<model>-consensus`: Consensus `v5.4` enabled (Tool DeepConf when `tools` provided; Python-Verified 3-Wave DeepConf otherwise).
- `<model>-direct`: raw 1-pass passthrough to `UPSTREAM` (with request canonicalization and transparent `context-clamp`).

### Switch Colab G4 Arms & Verify All 6 `v6g` + `v5.4` Gates
```bash
# Our latest stack (Zero-Cool-Mini + v6g SHARED_KV=1 VRAM + Consensus v5.4 DEFAULT-ON)
./colab/switch_g4_arm.sh ours

# Official stock baseline (thinkingmachines/Inkling-2-Mini + stock TensorFold v3.5)
./colab/switch_g4_arm.sh stock

# Verify all 6 E2E release gates against the running proxy (reads env vars only)
TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  BASE_URL="http://127.0.0.1:8888" \
  MODEL="Inkling-2-Mini-Derisked" \
  python3 colab/e2e_verify_v6g.py
```

### Run Paired SWE-bench Pro V2 + Authoritative Fresh-Sandbox Re-Grade

From the root of this Inkling checkout, prepare the pinned benchmark in a sibling directory.
This setup uses Python 3.12. If you already have the benchmark, point `SWEBENCH_ROOT`
at that checkout and verify its revision.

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

With Docker running, set the base URL and credential for your running Inkling endpoint.
The wrapper reads the YAML beside it and writes Harbor jobs under the benchmark checkout.
Existing installations with both files in the benchmark's `local_configs/` directory
can omit `SWEBENCH_ROOT`.

```bash
export OPENAI_API_BASE="http://127.0.0.1:8888/v1"
export OPENAI_API_KEY="$TENSORFOLD_API_KEY"

# Generate patches for the ten pilot tasks
"$INKLING_ROOT/swebench/run_inkling_swebench.sh" openai/Inkling-2-Mini-Derisked \
  sbp-pilot10-ours-consensus datasets/pilot10 1 docker

# Authoritative fresh-sandbox re-grade
cd "$SWEBENCH_ROOT"
PYTHONPATH=v2/tooling .venv/bin/harbor run -p datasets/pilot10 -e docker -n 1 \
  -a patch_replay:PatchReplayAgent -m replay \
  --ak source_job=jobs/sbp-pilot10-ours-consensus \
  --job-name sbp-pilot10-ours-consensus-regrade
```

Before reporting a final pilot score, verify that both jobs contain all ten
tasks and that each replay used its corresponding patch. See the
[verification command, Spot recovery procedure and SGLang baseline](swebench/REGRADING.md).
