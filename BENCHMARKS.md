# Inkling-2-Mini `v6p` + `unified_proxy_v6.2` — Verified Benchmarks

Strictly factual summary of empirically measured throughput, correctness, reliability, and coding evaluation results for **`TensorFold v6p`** (`patches/0062`–`0080`, excluding rejected `0064`) and **`unified_proxy_v6.py` (`v6.2`, `ALLOW_ARBITER=0`)**.

Every row specifies exact **hardware**, **weights**, **engine/proxy stack**, and **reasoning effort**. All evaluations below are complete and verified.

---

## 1. Pure `v6p` SM120 Engine Speedups, Parity & Stability (`v6p` vs. `v6g`/`v6h` & Stock TF `v3.5`)

All active SM120 kernel optimizations (`SLIDING_V2=1`, `CONV_V2=1`, `QKV_V2=1`, `COMBINE_V2=1`, `QMMF_HALF_BELOW=600`, `SUFFIX_SPEC=1`, `NVME_IO_THREADS=8`, calibrated SM120 cost curves) passed **100% `temperature=0.0` SHA-256 bit-exact output parity** against unoptimized baselines on real Blackwell GPUs.

| Metric | Hardware | Weights | Baseline (`v6g`/`v6h` / Stock `v3.5` / Cold) | `v6p` Measured | Verified Delta / Note |
|---|---|---|---:|---:|---|
| **Concurrent Decode `T3 n=1`** | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `231.0 tok/s` (`v6h` uncal) | **`321.1 tok/s`** (`314.5` eng) | **`+39.0%`** vs `v6h` |
| **Concurrent Decode `T3 n=2` agg.** | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `315.6 tok/s` (stock `v3.5`) / `417.6` (`v6h`) | **`449.8–465.9 tok/s`** | **`+47.6%`** vs stock `v3.5` (`+7.7%–+11.6%` vs `v6h` uncal, `+38%` vs `v6h` `pricing_v2`) |
| **Concurrent Decode `T3 n=4` agg.** | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini` | `483.4 tok/s` (`v6g`) / `503.3` (`v6h` uncal) | **`597.5 tok/s`** | **`+23.6%`** vs `v6g` (`+18.7%` vs `v6h` uncal) |
| **Suffix + DFlash2 Codebase Edit** | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `316.9 tok/s` (Suffix OFF) | **`446.0 tok/s`** mean / **`629.7 tok/s`** peak | **`+40.7%`** mean (`6/6` SHA-256 bit-exact) |
| **Suffix + DFlash2 Codebase Edit** | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini` (`d15`) | `288.4 tok/s` (Suffix OFF) | **`394.3 tok/s`** mean / **`553.9 tok/s`** peak | **`+36.7%`** mean (`6/6` SHA-256 bit-exact) |
| **160.6K Cold NVMe KV Restore** (`docker restart`, `POSIX_FADV_DONTNEED`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `11.82 s` cold prefill | **`1.086 s`** TTFT (`0.953 s` eng = **`4.9 GB/s`**) | **`10.89×`** faster than cold prefill (`100%` SHA-256 bit-exact) |
| **Live `auto ↔ max` KV Prefix Invariance (`0079`)** | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini-Derisked` | — | **`99.97%`** live cache hit (4 turns) | `32 ms` TTFT; `396.2` (`n=2`) / `469.7` (`n=4`) warm tok/s |
| **CUDA Graph Stability (`0075`, `WIDE_GRAPH_CAP=48`)** | RTX 5090 + RTX PRO 6000 | `Inkling-2-Mini-Derisked` | `6` crashes (`v6j`) | **`0` `GraphNotPermitted`** | Verified across >10,000 live completions & `n=5` fanouts |
| **Engine Zig Unit Test Suite (`0080`)** | Zig host build | — | — | **`2,875 / 2,875` PASS** | `0` failures, `0` skipped regressions |

---

## 2. Third-Party Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`CORE6` & Full `Suite 12`)

Evaluated using MiaAI-Lab's third-party [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) suite (unmodified tasks and hidden test graders).

- **`CORE6`** = 6 tasks (`38` hidden tests): `be_ledger_api` (10), `be_dag_scheduler` (6), `be_rbac_query` (6), `fe_datagrid` (6), `fe_optimistic_store` (4), `ss_be_cron_parser` (6).
- **Full `Suite 12`** = all 12 tasks (`56` harness-reported hidden tests across agentic backend, agentic frontend, single-shot backend, and single-shot frontend).

> **Hardware & Weights Transparency:** Mia's reference baselines (`Arm A/B/D/E`) ran on **DGX Spark** with base **`Inkling-2-Mini`** weights; our new runs use **1× RTX PRO 6000 (96 GB)** and **1× RTX 5090 (32 GB)** with single-weight **`Inkling-2-Mini-Derisked`**. Both hardware and weight differences contribute to the wall-time and accuracy deltas below and are explicitly labeled in every row.

### `CORE6` Head-to-Head (RTX PRO 6000 & RTX 5090 vs. Mia Baselines & Sonnet 5.5)

| Stack / Arm | Hardware | Weights | Effort | Tasks Passed | Hidden Tests | Wall Time | Speedup vs. Mia `v6h` `medium` (`89.5m`) | Notes / Telemetry |
|---|---|---|---|---:|---:|---:|---:|---|
| *Cloud reference* — Claude Sonnet 5.5 | Cloud | Claude Sonnet 5.5 | `high` | `5 / 6` | `37 / 38 (97.4%)` | `4.4m` (`263s`) | `20.38×` | Fails `fe_optimistic_store` subtest 1 (spec ambiguity) |
| **`v6p` Direct (`-direct`, ZERO proxy)** | **1× RTX PRO 6000 (96 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`5 / 6`** | **`37 / 38 (97.4%)`** | **`16.4m`** (`986s`) | **`5.44×`** (`11.89×` vs `v6h` `xhigh`, `2.07×` vs stock `medium`) | **Ties Sonnet 5.5** (`37/37` unambiguous); `1.00` calls/req; `196,991` comp tok (`-46.7%` vs Arm D) |
| **`v6p + unified_proxy_v6.2`** | **1× RTX PRO 6000 (96 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`5 / 6`** | **`37 / 38 (97.4%)`** | **`22.4m`** (`1342s`) | **`4.00×`** (`8.74×` vs `v6h` `xhigh`, `1.52×` vs stock `medium`) | **Ties Sonnet 5.5**; `0/78` `finish_reason=length`; `93.0%` KV hit; `0` arbiters |
| **`v6p + unified_proxy_v6.2`** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`4 / 6`** | **`36 / 38 (94.7%)`** | **`17.2m`** (`1030s`) | **`5.21×`** (`11.39×` vs `v6h` `xhigh`, `1.99×` vs stock `medium`) | `1.33` calls/req, `81.8%` KV hit, **`0/76` `finish_reason=length`**, `0` arbiters\* |
| **`v6p` Direct (`-direct`, ZERO proxy)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`3 / 6`** | **`30 / 38 (78.9%)`** | **`12.1m`** (`727s`) | **`7.39×`** (`16.14×` vs `v6h` `xhigh`, `2.82×` vs stock `medium`) | `1.00` calls/req; **`100%` (`22/22`) Agentic BE in `8.5m`**† |
| Mia Arm D (`v6h + v5.5`) | DGX Spark | `Inkling-2-Mini` (base) | `medium` | `5 / 6` | `37 / 38 (97.4%)` | `89.5m` (`5368s`) | `1.00×` | `369,766` comp tok |
| Mia Arm E (stock engine) | DGX Spark | `Inkling-2-Mini` (base) | `medium` | `2 / 6` | `29 / 38 (76.3%)` | `34.1m` (`2046s`) | `2.62×` | `119,948` comp tok |
| Mia Arm B (`v6h + v5.5`) | DGX Spark | `Inkling-2-Mini` (base) | `xhigh` | `2 / 6` | `22 / 38 (57.9%)` | `195.4m` (`11726s`) | `0.46×` | `777,599` comp tok |
| Mia Arm A (stock engine) | DGX Spark | `Inkling-2-Mini` (base) | `xhigh` | `0 / 6` | `10 / 34 (29.4%)` | `51.5m` (`3091s`) | `1.74×` | `132,002` comp tok |

- **\*RTX 5090 `v6p + v6.2` (`36/38`):** The only 2 missed subtests across `CORE6` were `fe_optimistic_store` subtest 1 (the same spec-ambiguity assertion failed by Sonnet 5.5 and every Mia arm) and `fe_datagrid` subtest 6 (emitted RFC 4180 CRLF `\r\n` instead of LF `\n`).
- **†RTX 5090 `v6p` Direct (`30/38`):** Passed `22/22` (`100%`) on Agentic Backend (`be_ledger_api` 10/10, `be_dag_scheduler` 6/6, `be_rbac_query` 6/6) in `8.5m` (`508.9s`); `ss_be_cron_parser` finished cleanly (`stop`, `27,899` tok) but generated a slow loop hitting pytest's `60s` timeout (`rc=124`), which `unified_proxy_v6.2` rescued to **`6/6`**.

### Full `Suite 12` Results (`12` Tasks, `56` Hidden Tests)

| Stack | Hardware | Weights | Effort | Tasks Passed | Hidden Tests | Wall Time | Category Breakdown & Telemetry |
|---|---|---|---|---:|---:|---:|---|
| **`v6p + unified_proxy_v6.2`** | **1× RTX PRO 6000 (96 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`10 / 12`** | **`54 / 56 (96.4%)`** | **`48.8m`** (`2929s`) | Agentic BE `3/3 (22/22)`, Agentic FE `2/3 (13/14)`, Single-Shot BE `3/3 (14/14)`, Single-Shot FE `2/3 (5/6)`; **`91.6%` KV hit**, `1.72` avg calls/req, `1/99` `length` (`ss_fe_css_selector`) |
| **`v6p` Direct (`-direct`, ZERO proxy)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`8 / 12`** | **`47 / 56 (83.9%)`** | **`21.4m`** (`1285s`) | Agentic BE `3/3 (22/22)` in `8.5m`, Agentic FE `1/3 (12/14)`, Single-Shot BE `2/3 (8/14)`, Single-Shot FE `2/3 (5/6)`; `1.00` calls/req, `1/79` `length` (`ss_fe_css_selector`) |

#### Per-Task Breakdown (`Suite 12`)

| Task | Category | Tests | 6000 `v6p + v6.2` (`auto`) | 6000 `v6p` Direct (`auto`, CORE6) | 5090 `v6p + v6.2` (`auto`, CORE6) | 5090 `v6p` Direct (`auto`) |
|---|---|---:|---|---|---|---|
| `be_ledger_api` | Agentic BE | 10 | **10/10** (`305s`) | **10/10** (`341s`) | **10/10** (`103s`) | **10/10** (`97s`) |
| `be_dag_scheduler` | Agentic BE | 6 | **6/6** (`380s`) | **6/6** (`167s`) | **6/6** (`236s`) | **6/6** (`344s`) |
| `be_rbac_query` | Agentic BE | 6 | **6/6** (`149s`) | **6/6** (`79s`) | **6/6** (`99s`) | **6/6** (`68s`) |
| `fe_datagrid` | Agentic FE | 6 | **6/6** (`66s`) | **6/6** (`182s`) | 5/6 (`242s`, CRLF) | 5/6 (`81s`, CRLF) |
| `fe_optimistic_store` | Agentic FE | 4 | 3/4 (`83s`) | 3/4 (`109s`) | 3/4 (`26s`) | 3/4 (`37s`) |
| `fe_command_palette` | Agentic FE | 4 | **4/4** (`121s`) | — | — | **4/4** (`66s`) |
| `ss_be_cron_parser` | Single-Shot BE | 6 | **6/6** (`360s`) | **6/6** (`108s`) | **6/6** (`324s`) | 0/6 (`100s`, `rc=124`) |
| `ss_be_lsm_kv` | Single-Shot BE | 4 | **4/4** (`345s`) | — | — | **4/4** (`84s`) |
| `ss_be_rate_limiter` | Single-Shot BE | 4 | **4/4** (`209s`) | — | — | **4/4** (`75s`) |
| `ss_fe_vdom_diff` | Single-Shot FE | 2 | **2/2** (`297s`) | — | — | **2/2** (`103s`) |
| `ss_fe_reactive_signals` | Single-Shot FE | 3 | **3/3** (`315s`) | — | — | **3/3** (`118s`) |
| `ss_fe_css_selector` | Single-Shot FE | 1 | 0/1 (`300s`, `length`) | — | — | 0/1 (`113s`, `length`) |

---

## 3. General Reasoning (`General-72`) & Zero-Leakage Coding (`Disjoint-Val24`)

### General-72 (`eval_general_48` + Unseen `eval_unseen_24` across `alg`, `dbg`, `math`, `logic`, `tool`, `lctx`)

| Stack | Hardware | Weights | Effort | `eval_general_48` | `eval_unseen_24` | Combined `General-72` | Wall Time & Telemetry |
|---|---|---|---|---:|---:|---:|---|
| **`v6p + unified_proxy_v6`** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`46 / 48 (95.8%)`** | **`23 / 24 (95.8%)`** | **`69 / 72 (95.8%)`** | `30.0m` (`1801s`), `0` HTTP errors, `0` unseen truncations, `64.8%` KV cache hit |
| **`v6p` Direct (ZERO proxy)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | `36 / 48 (75.0%)` | `20 / 24 (83.3%)` | `56 / 72 (77.8%)` | `13.9m` (`837s`), `0` HTTP errors, `8/8` `tool` & `lctx`, `4/4` unseen `alg` & `dbg` |

### Zero-Leakage SWE-bench Pro V2 `Disjoint-Val24` (`0%` Overlap with `HARD-51`, 11/11 Repos)

Stock `mini-swe-agent 2.4.6` with **authoritative fresh-sandbox `PatchReplayAgent`** re-grading:

| Split | Hardware | Stack | Effort | Fresh-Sandbox Pass | Shared-Sandbox Pass | Telemetry |
|---|---|---|---|---:|---:|---|
| `w3 + w4` (12 tasks, 10 repos) | 1× RTX 5090 (32 GB) | `v6p` (`Derisked`) + `unified_proxy_v6` | `auto` | **`10 / 12 (83.3%)`** | `10 / 12 (83.3%)` | `251.2 tok/s` med decode, `223 ms` med TTFT, `97.8%` KV hit (`99.88%` req med), `0` errors |
| `w1 + w2` (12 tasks, 11 repos) | 1× RTX PRO 6000 (96 GB) | `v6p` + `unified_proxy_v6` | `auto` | **`11 / 12 (91.7%)`** | `12 / 12 (100.0%)` | `1134.6s` avg wall (`-30.4%` vs `v6o+v5.7`), `0` exceptions (sole fresh miss = container cold-start flake) |
| **Combined `Disjoint-Val24`** | **RTX 5090 + RTX PRO 6000** | **`v6p + unified_proxy_v6`** | **`auto`** | **`21 / 24 (87.5%)`** | **`22 / 24 (91.7%)`** | **`0` exceptions across 24 unseen SWE-bench Pro V2 tasks** |

---

## 4. SWE-bench Pro V2 `HARD-51` (Authoritative Fresh-Sandbox `PatchReplayAgent`)

All `HARD-51` results below use stock `mini-swe-agent 2.4.6` (`step_limit=120`) with **authoritative fresh-sandbox `PatchReplayAgent`** re-grading (zero in-place contamination, zero hidden-test leakage):

| Stack | Hardware | Weights | Effort | Fresh-Sandbox Score | Live Decode / Telemetry |
|---|---|---|---|---:|---|
| Published `v6g` (`+clamp`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `max` | **`37 / 51 (72.55%)`** | `194 tok/s` med decode, `0.250s` med TTFT, `98.81%` KV hit |
| `v6o + verify_proxy_v34` | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `max` | **`36 / 51 (70.59%)`** | **`263.5 tok/s`** med decode (`+35.8%` vs `v6g`; Batch 2 `272.7 tok/s = +40.6%`), **`0.192s`** med TTFT, `97.6%` token-weighted KV hit, `0` `GraphNotPermitted`, `0` errors |
| `v6p` v1 (`unified_proxy_v6`) | 1× RTX 5090 + RTX PRO 6000 | `Inkling-2-Mini-Derisked` | `auto` | **`36 / 51 (70.59%)`** | Ties Sonnet 5.5 `xhigh`; `v6.2` 6-task regression canary recovered `0/6` v1 regressions (`3/3` on 5090 `-31.7%` wall; `-56.5%` wall on long-trajectory compaction fix; `0` arbiters) |
| *Cloud reference (Scale V2)* | Cloud | **Claude Sonnet 5.5** | `xhigh` | **`36 / 51 (70.59%)`** | Official Scale SWE-bench Pro V2 leaderboard (`mini-swe-agent`) |
| Stock TensorFold `v3.5` | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini` (base) | `max` | `34 / 51 (66.67%)` | `3` timeouts, `2` `BadRequestError` |
| **`v6p` Direct (`auto`, ZERO proxy)** | **1× RTX 5090 (26) + 1× RTX PRO 6000 (25)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`35 / 51 (68.63%)`** | **`1.008` calls/req** (`4,943` passthrough, `0` arbiters/compactions), **`51/51` shared=fresh parity**, **`0` infra exceptions**; **`854.3s` med trial wall** (`-36.6%` vs `v6p` v1, `-13.3%` vs `v6o`), **`800.8s` med agent wall** (`-34.2%` vs `v6p` v1, `-17.1%` vs `v6o`). 5090 half: **`20/26 (76.92%)`** (`272.3 tok/s` med decode, `209 ms` TTFT, `98.37%` KV hit, `0` `GraphNotPermitted`); 6000 half: **`15/25 (60.00%)`** (ties `v6o` `15/25`). **`+1`** vs Stock TF `v3.5`, within `1` task of `v6o` / Sonnet 5.5 `xhigh` with ZERO proxy overhead, **`+8`** vs Haiku 5.5 (`27/51`), and **`+2` (`19/24` vs `17/24`, `0` regressions)** ahead of `v6.2` `pass@1` on the 24-task overlap. |

> **Split & variance note:**
> - **Why `20/26 (76.92%)` vs `15/25 (60.00%)`:** The 26/25 split was balanced by repository count rather than prior difficulty, giving the 6000 half `2×` as many historically `0/3` always-fail tasks (`6` vs `3`) and `5` fewer `3/3` always-pass tasks (`12` vs `17`). When the RTX 5090 ran all 51 tasks alone (`v6o`), it scored **`21/26 (80.8%)`** vs **`15/25 (60.0%)`** on those exact same two halves (prior 3-run average: `76.9%` vs `65.3%`; two-sided Fisher's exact `p = 0.237`).
> - **Why `37 → 36 → 35` across the 4 runs is statistically flat:** Across `v6g` (`37/51`), `v6o` (`36/51`), `v6p` v1 (`36/51`), and `v6p` Direct (`35/51`), `27/51` always pass, `8/51` always fail, and `16/51` flip stochastically at `T=1.0` (`43/51 = 84.3%` union; McNemar `p = 1.00` for `v6o`/`v6p` v1 vs `v6g`, `p = 0.727` for Direct vs `v6g`). Zero-proxy Direct trades ~1 `LimitsExceeded` edge task for `-36.6%` median trial wall time (`854s` vs `1,348s`).

---

## 5. Exact Reproduction Commands

### 5.1 Build the `TensorFold v6p` Container Image

```bash
# Verify patch checksums first
(cd patches && sha256sum -c SHA256SUMS.txt)

# Native SM120 build on RTX 5090 / RTX PRO 6000 host -> tensorfold-inkling2:shared-kv-v6p
./scripts/build_v6p.sh

# Or portable x86_64_v3 build + tarball export
./scripts/build_v6p.sh --cpu x86_64_v3 --export-tarball
```

### 5.2 Launch Single-Weight `Inkling-2-Mini-Derisked` Stack

```bash
# RTX 5090 (32 GB): Direct engine on :8899, Unified Proxy v6.2 on :8897
cd rtx5090 && cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, TENSORFOLD_API_KEY
docker compose up -d

# RTX PRO 6000 (96 GB): Direct engine on :8889, Unified Proxy v6.2 on :8888
cd rtx6000 && cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, TENSORFOLD_API_KEY
docker compose up -d
```

### 5.3 Run Offline Python Unit Tests (Zero GPU Required)

```bash
python3 -B -I proxy/test_unified_proxy_v6.py
python3 -B -I proxy/test_verify_proxy_v34.py
python3 -B -I proxy/test_proxies.py
python3 -B -I swebench/test_run_inkling_swebench.py
python3 -B swebench/test_verify_regrade.py
```

### 5.4 Run Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`Suite 12` / `CORE6`)

```bash
# Point OPENAI_API_BASE at your local proxy (:8897 on 5090 or :8888 on 6000)
# Use "Inkling-2-Mini-Derisked-direct" for Direct v6p auto, or "Inkling-2-Mini-Derisked" for v6p + unified_proxy_v6.2
git clone https://github.com/MiaAI-Lab/local-coding-eval.git
cd local-coding-eval

OPENAI_API_KEY="$TENSORFOLD_API_KEY" \
python3 eval.py \
  --base-url http://127.0.0.1:8888/v1 \
  --model Inkling-2-Mini-Derisked-direct \
  --reasoning-effort auto \
  --suite full
```

### 5.5 Run Harbor SWE-bench Pro V2 Fresh-Sandbox Re-Grade

```bash
export OPENAI_API_BASE="http://127.0.0.1:8897/v1"
export OPENAI_API_KEY="$TENSORFOLD_API_KEY"

# 1. Generate patches with stock mini-swe-agent
./swebench/run_inkling_swebench.sh openai/Inkling-2-Mini-Derisked \
  sbp-v6p-run datasets/pilot10 1 docker

# 2. Authoritative fresh-sandbox PatchReplayAgent re-grade (inside SWE-bench_Pro-os checkout)
PYTHONPATH=v2/tooling .venv/bin/harbor run -p datasets/pilot10 -e docker -n 1 \
  -a patch_replay:PatchReplayAgent -m replay \
  --ak source_job=jobs/sbp-v6p-run \
  --job-name sbp-v6p-run-regrade
```

---

## 6. What Was Tested and Explicitly Rejected (Scientific Transparency)

Every candidate optimization was gated on real Blackwell (`sm_120`) wall-clock throughput, `temperature=0.0` SHA-256 bit-exact parity, and zero accuracy regression. The following ideas failed their gates and are **omitted or defaulted OFF**:

| Rejected / Disabled Item | Where | Measured Result | Action Taken |
|---|---|---|---|
| Patch `0064` | Omitted from stack | Superseded / did not meet parity + throughput bar | Permanently excluded from `patches/PATCH_ORDER.txt` |
| `TF_INKLING2_LOOP_V2` (`0066`) | `0066` → defaulted OFF in `0076` | Regressed vs stock loop decode on SM120 | Kept OFF (`0`); patch retained solely as clean apply base for `0077` |
| `TF_INKLING2_MOE_V2` RegRing (`0073`) | `0073` → defaulted OFF in `0076` | Regressed **`-15.1%`** (5090) / **`-16.3%`** (6000) | Kept OFF (`0`); patch retained solely as clean apply base for `0077` (`COMBINE_V2`) |
| `TF_INKLING2_MOE_GLUE_V2` (`0076`) | `0076` → defaulted OFF in `0077` | Added **`+1.6–3.6 ms/step`** overhead | Defaulted OFF (`0`) in `0077` |
| `TF_INKLING2_EXPERTS_SM120` RingWS (`0076`) | `0076` | Trailed stock by **`-1.5%` to `-4.3%`** on both GPUs | Kept OFF (`0`) |
| `TF_INKLING2_LOOP_LIN_V2` / `LOOP_DOWN_V2` (`0077`) | `0077` | Regressed `-0.57%` / `-11.46%` on RTX PRO 6000 (188 SMs) | Kept OFF (`0`) |
| `TF_INKLING2_DRAFT_CONFIDENCE` | Engine env | Setting it disables `vcap` and degrades speculative decode throughput | Must remain **UNSET** |
| Uncached 3-Way LLM Action Arbiter | `unified_proxy_v6.2` | Added latency on 3-way splits without net accuracy gain | Disabled by default (`ALLOW_ARBITER=0`); splits resolve deterministically in `0.00s` |
| Dual-Checkpoint Serving (`Zero-Cool` + `Derisked`) | Production default | Higher ops complexity & VRAM footprint with no net advantage over single-weight `Derisked` + `v6p` | Retired as active default; **single-weight `Inkling-2-Mini-Derisked` ONLY** recommended on both 5090 and 6000 |
