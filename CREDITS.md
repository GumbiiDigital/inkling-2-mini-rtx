# Credits

`inkling-2-mini-rtx` builds on an extraordinary open-source community effort around **Inkling-2-Mini**, **TensorFold**, **DFlash2**, and **Blackwell (`sm_120`)** local inference. Our own engine patches (`0054`–`0061`), OpenAI-compatible proxies, Docker/Compose recipes, benchmark harnesses, and documentation are released under the **Apache License 2.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for full third-party license notices.

## Foundational Authors

- **Ash (Ash Hart)** ([GitHub `@ashhart`](https://github.com/ashhart) · [X `@ashxhart`](https://x.com/ashxhart)) — original creator and author of [**TensorFold**](https://github.com/ashhart/TensorFold) (`tensorfold-native`), the Zig inference engine that powers this entire stack.
- **Mia (`MiaAI-Lab` / Mia's AI Lab)** ([GitHub `MiaAI-Lab`](https://github.com/MiaAI-Lab) · [X `@MiaAI_lab`](https://x.com/MiaAI_lab)) — original author of the [**Inkling-2-Mini RTX PRO 6000**](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold) and [**DGX Spark**](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) TensorFold recipes (`v1`–`v3.5`, patches `0001`–`0050`).
- **Blackfrost-AI** ([GitHub `Blackfrost-AI`](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks) · [X `@Blackfrost_SI`](https://x.com/Blackfrost_SI)) — `Inkling-2-Mini-Derisked` & `Zero-Cool-Mini` checkpoints and independent SWE-bench Pro V2 SGLang replication.
- **Thinking Machines Lab** ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) & **Inco AI** ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)) — base Inkling-2-Mini model and DFlash2 speculative drafter.

---

## Added in `inkling-2-mini-rtx` (`v6h` + Proxies `v5.5` & `v3.3`)

- **TensorFold `v6h` Engine Patch Series (`patches/0054`–`0061`):**
  - `0054` — Shared-KV pool (`TF_INKLING2_SHARED_KV=1`) + per-request `thinking_budget` guard
  - `0055` — Two-stage soft thinking landing (`warn1` / `warn2` / clean `close`) eliminating empty `finish_reason=length` truncations
  - `0056` — Decoupled `32K` `warn1` cap (`TF_INKLING2_THINK_WARN_MAX`), tight KV lease bounds (`answer_max`), and zero-cost native DFlash2 full-vocab `logprobs`
  - `0057` — Paged 2,048-token Global KV cache (96 GB VRAM or 32 GB pinned host spill), P0b grandparent pruning with root protection, and P1 decode-end KV snapshotting (`keepDecoded`)
  - `0058` — Mixed-precision BF16 full-attention KV (`TF_INKLING2_FULL_KV_BF16=1`: 8 full-attention visits in BF16, 40 sliding visits in FP8) fitting cleanly on both 32 GB RTX 5090 and 96 GB RTX PRO 6000
  - `0059` — Async pinned host DMA (`cuMemcpyDtoHAsync` / `cuMemcpyHtoDAsync`) + zero-copy hot-slot VRAM KV cache residency
  - `0060` — 256-entry LRU wide CUDA-graph cache + SM-scaled `zBlocks` global decode split-K (`wave_ctas = max(192, sms * 4)`: 680 CTAs on 170-SM RTX 5090, 752 CTAs on 188-SM RTX PRO 6000)
  - `0061` — SM120 DFlash2 `shared_costs` / `hold_costs` profiles (`TF_INKLING2_COST_PROFILE=sm120`) + custom spec overrides
- **Hardened OpenAI-Compatible Proxies:**
  - `v5.5` (RTX PRO 6000 / 96 GB): Default-on Tool DeepConf with **Quorum-2 early-cancellation**, real-time SSE **Loop-Guard**, prefix-preserving **Context Compaction** (>85% / >262K), transparent `context-clamp`, request canonicalization, clean SSE streaming, `cached_tokens` forwarding, and Python-verified 3-wave DeepConf for non-tool tasks.
  - `v3.3` (RTX 5090 / 32 GB): Uncertainty-gated `N=2` tool escalation, real-time **Loop-Guard**, prefix-preserving **Context Compaction**, transparent `context-clamp`, request canonicalization, and `-verified` Python-verified mode.
- **Turnkey Enthusiast Packaging & Verification:**
  - Docker Compose recipes for 1× RTX 5090 (32 GB) and 1× RTX PRO 6000 (96 GB), portable `x86_64_v3` image build script, reproducible BEFORE/AFTER benchmark suite, and SWE-bench Pro V2 fresh-sandbox verification tooling.

---

## Upstream Foundation — Mia (`MiaAI-Lab`) TensorFold `v3.5` (Patches `0001`–`0050`)

- **Mia ([`MiaAI-Lab`](https://github.com/MiaAI-Lab) · [@MiaAI_lab](https://x.com/MiaAI_lab))**: Original author of the [DGX Spark](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) and [RTX PRO 6000 (`sm_120`)](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold) TensorFold `v3.5` recipes (patches `0001`–`0049` except `0004`), including:
  - NVFP4 / MXFP8 Blackwell tensor-core prefill (`0014`), FP8 KV cache (`0003`), opt-in FP8 attention projections (`0012`), 4,096/8,192-row prompt chunks & wide CUDA-graph cache (`0013`, `0029`)
  - DSpark & DFlash2 CUDA drafters (`0002`, `0018`), full-vocabulary Block Verification (`0033`, `0041`), hot-vocabulary draft head (`0032`), tiled 12-bit `bf16x` LM head (`0042`), Prompt MoE V2/V3 & 3-stage FP8 prompt projections (`0045`–`0049`)
  - Native CUDA multimodal vision encoder (`0016`), structured output / `tool_choice` (`0015`), vLLM-parity `reasoning_effort` & `reasoning` fields (`0010`), and server compatibility fixes (`0017`)
- **[professorpalmer](https://github.com/professorpalmer/kintsugi-method/)**: Patch `0050` (stray tool-call rescue when requests supply no tools), integrated by MiaAI-Lab in `v3.5`.

---

## Models & Speculative Drafter

- **[Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**: Base **Inkling-2-Mini** (`17.6B` total / `5.4B` active looped MoE, 262K context, ModelOpt NVFP4/MXFP8 checkpoint, chat template, and bundled MTP module). Apache-2.0 with the [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/).
- **[Blackfrost-AI / Blackfrost-Research](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks)**:
  - [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) — behaviorally de-risked derivative checkpoint with upstream byte-exact MTP.
  - [`Blackfrost-Research/Zero-Cool-Mini`](https://huggingface.co/Blackfrost-Research/Zero-Cool-Mini) — surgical 312-tensor coding/security/conciseness specialization keeping 932/932 expert, vision & MTP tensors byte-exact; SHA-256 trace-verified benchmark suite at [`Blackfrost-AI/Blackfrost-Benchmarks`](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks).
- **[Inco AI](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)**: **Inkling-2-Mini-DFlash2** block-diffusion speculative drafter (Apache-2.0).
- **[DFlash](https://github.com/z-lab/dflash)** (Jian Chen, Yesheng Liang, Zhijian Liu — z-lab, MIT): Block diffusion for speculative decoding.

---

## Core Engine, Kernels & Ecosystem

- **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart** ([GitHub `ashhart`](https://github.com/ashhart) · [X `@ashxhart`](https://x.com/ashxhart)) and the TensorFold contributors: the Zig inference engine (`tensorfold-native`), lane scheduler, drafter interface, and Inkling 2 family implementation (Apache-2.0; pre-0.6.0 also MIT).
- **Jürgen Schmied** ([jschmied](https://github.com/jschmied)): Inkling 2 Mini CUDA engine ("C4", [#4441](https://github.com/ashhart/TensorFold/pull/4441)), Mini attention shapes (#4364), NVFP4/MXFP8 core experts (#4365), and lead-branch serving fixes (#4640).
- **ajensenwaud** ([ajensenwaud](https://github.com/ajensenwaud)): Inkling 2 reasoning/text/tool-call parser (#4124, patch `0004`), CUDA attention & core kernels (#4125, #4126), and DSpark drafter kernels (#4128).
- **BlivionIaG** ([BlivionIaG](https://github.com/BlivionIaG)), **sethforprivacy** ([sethforprivacy](https://github.com/sethforprivacy)), **gilby** ([gilby](https://github.com/gilby)), and **akol1** ([akol1](https://github.com/akol1)): Reference Metal kernels, DSpark math/taps, prompt-cache/snapshot fixes, and Inkling 2 Mini implementation plan.
- **tonyd2wild** ([Inkling-2-Mini-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark), Apache-2.0): NVFP4 draft-head quantization (`fp4Of`) and landing-table calibration adapted in patch `0018`.
- **plotarmordev** ([plotarmordev](https://github.com/plotarmordev)): Fused prompt loop `gate_prep`, direct consumer-plane attention stores, and 8,192-row prompt chunks (patches `0028`–`0029`).
- **knapcio** ([Inkling-2-Mini-1x-DGX-Spark](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark), MIT): Hot-vocabulary bitmap (`inkling2-mini-hot-r2.json`, FR-Spec / Zhao et al. 2025) and single-GPU speed levers adapted in patches `0031`–`0042`.
- **Andy Shu** ([blaesus](https://github.com/blaesus)): [dsgb10](https://github.com/blaesus/dsgb10) / [pico](https://github.com/Picom-code/pico-dgx-ds4) (MIT) lossless 12-bit `bf16x` tiled weight coding used in patch `0042`.
- **Sun et al.**: *"Block Verification Accelerates Speculative Decoding"* (ICLR 2025), implemented in patches `0033` and `0041`.
- **Basalt** ([jesdga95/basalt](https://github.com/jesdga95/basalt)): Blackwell `sm_120` prefill and chunking inspiration.
- **Tooling & Evaluation Frameworks**: [Zig](https://ziglang.org) (MIT), [xgrammar](https://github.com/mlc-ai/xgrammar) & [dlpack](https://github.com/dmlc/dlpack) (Apache-2.0), NVIDIA CUDA / PyTorch containers, and [Scale AI SWE-bench Pro V2](https://github.com/scaleapi/SWE-bench_Pro-os) (`harbor` + `mini-swe-agent`).
