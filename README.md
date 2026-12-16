# Qwen4-35B-A3B-Uncensored on an 8 GB RTX 4060

![Qwen4-35B-A3B on RTX 4060 8 GB with Strata v0.2.32 and DFlash2](docs/images/overview.svg)

**[Quick start](#quick-start--reproduction)** · **[Benchmarks](#performance-progression)** · **[How it fits in 8 GB](#how-it-fits-in-8-gb-vram)** · **[128K verification](#128k-production-verification-77-gates)** · **[Host profile](configs/strata-profile.host.json)** · **[Raw gate data](benchmarks/gates-strata-0.1.81-128k-live.json)**

Run **Qwen4-35B-A3B-Uncensored** locally with **128K context, reasoning, OpenAI tool calling, and multimodal vision** on an 8 GB laptop GPU using [Strata `v0.2.32` (`0.1.81` CUDA 13 engine + `0.1.82` control)](https://github.com/Niko1221/Strata) and [Omarchy Local AI](https://github.com/omacom/omarchy-local-ai). Using `STRATA_NATIVE_DENSE_ARENA=1` + `STRATA_ROPE_TABLE_SKIP=1`, the GPU reclaims ~575 MiB of fragmented VRAM to cache **`2,207` experts (`21.6%` of all 10,240 experts, up to `90.6%` live hit rate)** while pre-allocating the full 128K KV cache at startup—across a 111.5K-token multi-turn soak, VRAM grew by **0.0 MiB**.

| Milestone | Decode speed | Cold prefill | Peak RAM + VRAM |
|---|---:|---:|---:|
| `llama.cpp` baseline · 32K | `33.17 tok/s` | `559 tok/s` | `28.66 GiB` |
| Strata Phase 2 · 128K (`0.1.77`) | `96.86 tok/s` | `1,879 tok/s` | `22.64 GiB` |
| Strata `v0.2.30` (`0.1.79`) · 128K + Vision (live Docker) | `111.4–119.4 tok/s` | `2,114 tok/s` | `~25.25 GiB` (`17.94 GiB` RAM + `7.31 GiB` VRAM) |
| **Strata `v0.2.32` (`0.1.81`) · 128K + Vision (live Docker)** | **`98.5 c1 / 111.3 2K / 134.7 reason`** | **`2,203 tok/s`** | **`~25.35 GiB`** (`18.04 GiB` RAM + `7.31 GiB` VRAM) |

![Live 128K multi-turn soak animation showing context filling to 111.5K while RTX 4060 VRAM stays flat at 7,489 MiB](docs/images/soak-128k-demo.gif)

<details>
<summary>Table of contents</summary>

- [Performance Progression](#performance-progression)
- [How It Fits in 8 GB VRAM](#how-it-fits-in-8-gb-vram)
  - [Three-Tier Memory Placement](#three-tier-memory-placement)
  - [Inside the 8 GB VRAM Budget](#inside-the-8-gb-vram-budget)
  - [How One Decode Step Flows](#how-one-decode-step-flows)
- [128K Production Verification (7/7 Gates)](#128k-production-verification-77-gates)
- [What Worked — and What Didn't](#what-worked--and-what-didnt)
- [Champion Configuration Reference](#champion-configuration-reference)
- [Quick Start & Reproduction](#quick-start--reproduction)
- [Measured Hardware](#measured-hardware)
- [Repository Layout](#repository-layout)
- [Credits & Acknowledgments](#credits--acknowledgments)
- [License](#license)

</details>

---

## Performance Progression

![Single-user decode speed rose from 33.17 tok/s on llama.cpp to 98.50 c1 / 111.29 sustained / 134.67 reasoning on Strata 0.1.81](docs/images/decode.svg)

Every tuning wave was measured on AC power (`performance` CPU governor) using an interleaved **Control → Candidate → Control** protocol (`scripts/bench.py` + `scripts/queue.sh`) across **200+ runs**, with token counts taken strictly from server `usage` stats (`stream_options: {"include_usage": true}`). See [`benchmarks/EXPERIMENT_LOG.md`](benchmarks/EXPERIMENT_LOG.md) for the complete log.

| Configuration | Engine | Quant | Context | Decode | Reasoning / Sustained | Cold Prefill | TTFT | Peak Mem (RAM + VRAM) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`-fit on`) | `llama.cpp` `b13146` | `AD-IQ4_XS` | 32K | `33.17 tok/s` | ~33 tok/s | `485 / 559 tok/s` | `261 ms` | `28.66 GiB` |
| Best `llama.cpp` (`e09-vram5-ub512`, MTP `n_max=1`) | `llama.cpp` `b13146` | `AD-IQ4_XS` | 32K | `40.39 tok/s` | `44.0 tok/s` | `464 / 526 tok/s` | `255 ms` | `30.88 GiB` |
| Phase 1 Champion (`s08-minp05`, MTP `spec 4`) | Strata `0.1.77` | `AD-IQ4_XS` | 32K | `75.72 tok/s` | `88.0 tok/s` | `1,654 / 2,042 tok/s` | `240 ms` | `26.88 GiB` |
| Phase 1 Production 64K (`s11-ctx64k`) | Strata `0.1.77` | `AD-IQ4_XS` | 64K | `72.06 tok/s` | `80.9 tok/s` | `1,619 / 2,030 tok/s` | `252 ms` | `26.88 GiB` |
| Phase 2 Champion (`e02-conv-cache-spread`, DFlash2) | Strata `0.1.77` | `IQ3_S-RCO` | **128K static** | `96.86 tok/s` | `129.0 tok/s` | `1,529 / 1,879 tok/s` | `181 ms` | `22.64 GiB` |
| Phase 3 Live Docker (`live-docker-p3`)\* | Strata `0.1.77` | `IQ3_S-RCO` | **128K static** | `81.77 tok/s` | `97.5–111.6 tok/s` | `1,683 / 2,085 tok/s` | `238 ms` | `~24.8 GiB` |
| Phase 3 Production (`v0.2.30`, Live Docker + Vision)† | Strata `0.1.79` | `IQ3_S-RCO` | **128K static** | `111.35 tok/s` (2K) | `119.4–127.7 tok/s` | `2,050 / 2,114 tok/s` | `176 ms` (warm 111.5K) | `~25.25 GiB` (`17.94 GiB` RSS) |
| **Current Production (`v0.2.32`, Live Docker + Vision)**‡ | **Strata `0.1.81`** | **`IQ3_S-RCO`** | **128K static** | **`98.50 c1 / 102.7 2K`** | **`111.3–134.7 tok/s`** | **`1,999 / 2,203 tok/s`** | **`205 ms`** (warm 111.5K) | **`~25.35 GiB`** (`18.04 GiB` RSS) |

\* *Phase 3 `live-docker-p3` (`bench.py`, thinking OFF) was measured on an active desktop session (`81.77 tok/s` c1 median, `1,683 / 1,837 tok/s` 4K/16K prefill).*  
† *Strata `v0.2.30` (`0.1.79`) live Docker 7/7 gate run ([`gates-strata-0.1.79-128k-live.json`](benchmarks/gates-strata-0.1.79-128k-live.json)): `111.35 tok/s` sustained 2K decode (OFF), `119.36 tok/s` (ON), `127.67 tok/s` reasoning gate, `2,113.6 tok/s` 57K prefill, `2,050.4 tok/s` 111.5K prefill, `1,825` GPU expert slots.*  
‡ *Strata `v0.2.32` (`0.1.82` control + `0.1.81` CUDA 13 unified engine) live Docker (`live-docker-0181` + [`gates-strata-0.1.81-128k-live.json`](benchmarks/gates-strata-0.1.81-128k-live.json), with Superwhisper holding 871 MiB VRAM): **`98.50 tok/s`** `bench.py` c1 median (**+20.5%** vs `live-docker-p3`, code peak **`123.54 tok/s`**), **`1,999.3 / 2,202.8 tok/s`** 4K/16K prefill, **`2,197.4 tok/s`** 57K cold prefill, **`2,078.4 tok/s`** 111.5K cold prefill, **`134.67 tok/s`** reasoning gate, **`2,207` GPU expert slots** (`86.7–90.6%` hit rate), **`0.0 MiB` VRAM growth**. In apples-to-apples 3×3 interleaved host H2H (Wave R), `0.1.81` beat `0.1.79` on every run (`+3.3%` median / `+7.3%` peak decode, `-8.7%` TTFT, `+3.5%` pp4k, `-8.3%` startup, `+465` GPU expert slots).*

---

## How It Fits in 8 GB VRAM

`Qwen4-35B-A3B` (`qwen4exp`) is a 40-layer hybrid Mixture-of-Experts model (**30 GDN linear-attention layers + 10 full-attention layers**, **256 routed experts with top-8 active = 3.125%**), paired with an **11.5 GB Per-Layer Embedding (PLE) n-gram table** and a **BF16 vision projector**.

Instead of squeezing everything into VRAM—or offloading everything slowly to RAM—Strata splits the model across **three memory tiers** according to access frequency:

### Three-Tier Memory Placement

![Where the model lives across RTX 4060 VRAM, 32 GB DDR5 RAM, and NVMe SSD](docs/images/placement.svg)

### Inside the 8 GB VRAM Budget

Switching from `AD-IQ4_XS` (21.7 GB trunk) to **`IQ3_S-RCO`** (16.1 GB trunk), replacing the MTP drafter (`702 MiB` VRAM) with **DFlash2 `selq4`** (`357 MiB` VRAM), and enabling **`STRATA_NATIVE_DENSE_ARENA=1` + `STRATA_ROPE_TABLE_SKIP=1`** in Strata `v0.2.32` (reclaiming `~575 MiB` of 2 MiB cuAlloc fragmentation + RoPE table) unlocked a **3.31× larger GPU expert cache** (`666 → 1,825 → 2,207` slots = **21.6% of all 10,240 experts resident in 8 GB VRAM**), driving live GPU expert hit rates to **86.7–90.6%**.

![Exact RTX 4060 8 GB VRAM budget showing 1.27 GiB dense arena slab, 0.39 GiB LM head, 0.75 GiB static 128K KV, 0.35 GiB DFlash2, 2.63 GiB expert cache (2,207 slots), CUDA graphs, and 370 MiB free](docs/images/vram-budget.svg)

### How One Decode Step Flows

![How one decode step flows across DFlash2 drafting, GPU expert cache hits, Ryzen 7 AVX-512 cache misses, NVMe Direct I/O PLE streaming, and CPU-only vision](docs/images/inference-flow.svg)

<details>
<summary>Full tier-by-tier memory inventory table</summary>

| Tier | Component | Size | Quant / Format | Role |
|---|---|---:|---|---|
| **RTX 4060 VRAM** (`7,489 MiB` used, `370 MiB` free) | Dense per-layer weights (`STRATA_NATIVE_DENSE_ARENA=1` contiguous slab) | `1.27 GiB` | Q4_K / Q5_K / Q6_K / Q8_0 / BF16 | 100% GPU resident (490 matrices, `-543 MiB` cuAlloc waste) |
| **RTX 4060 VRAM** | LM head (`output.weight`) | `0.39 GiB` | `Q6_K` | 100% GPU resident |
| **RTX 4060 VRAM** | **Static 128K KV cache** (10 full-attn layers, Hadamard-rotated) | `~0.75 GiB` | `q4_0` | Pre-allocated at startup → **0.0 MiB growth, impossible to OOM mid-turn** |
| **RTX 4060 VRAM** | **DFlash2 `selq4`** parallel block-diffusion drafter + EN draft vocab | `0.35 GiB` | `Q4_0` + `Q4_0` selector codebooks | Drafts up to 5 tokens in 1 pass (`~1.66 ms/window`, `STRATA_DF2_KV_FUSE=1`) |
| **RTX 4060 VRAM** | **Adaptive GPU Expert Cache (`2,207` slots)** | `2.63 GiB` | `IQ3_S` / `IQ3_XXS` / `IQ2` | Static hot experts (`expert-profile-40x256.bin`) + dynamic `ADAPT_FETCH=2` → **86.7–90.6% hit rate** |
| **RTX 4060 VRAM** | CUDA graphs (8 graphs: `T=1..7, 16`) + scratchpad | `~1.92 GiB` | Runtime | Eliminates kernel launch overhead |
| **Host DDR5 RAM** (`18.04 GiB` container RSS) | Routed experts (~78% remainder) + `token_embd.weight` + prompt/conv caches + CPU vision | `~14–18 GiB` | Pinned host RAM + mmap | 8-core AVX-512 Zen 4 pool computes GPU-cache misses in parallel; `strata-vision` runs BF16 vision at **0 MiB VRAM** |
| **NVMe SSD** | PLE n-gram table (`ple-IQ4_NL.gguf`) | `10.73 GiB` | `IQ4_NL` | Streamed on demand via direct NVMe I/O (not held in RAM) |

</details>

---

## 128K Production Verification (7/7 Gates)

![128K production verification scorecard showing all 7 gates passing and 309x faster warm multi-turn TTFT](docs/images/gates-128k.svg)

Verified live on `local/strata-q4-lite:0.1.81-localai` (`v0.2.32`) using [`scripts/run_gates_128k.py`](scripts/run_gates_128k.py). Raw JSON outputs: [`benchmarks/gates-strata-0.1.81-128k-live.json`](benchmarks/gates-strata-0.1.81-128k-live.json) (previous `0.1.79` baseline in [`benchmarks/gates-strata-0.1.79-128k-live.json`](benchmarks/gates-strata-0.1.79-128k-live.json)).

| Gate | Test | Result | Key Metrics (`Strata 0.1.81 / v0.2.32`) |
|---|---|---:|---|
| **Gate 1** | Model load & `/v1/models` | **PASS** | **`2,207` GPU expert slots** (`21.6%` of 10,240), `370 MiB` free VRAM (`7,489 MiB` used) |
| **Gate 2** | Basic chat (`T=0.0`, thinking OFF) | **PASS** | `0.282–0.350 s` TTFT, exact stop |
| **Gate 3** | Reasoning (`enable_thinking: true`) | **PASS** | **`134.67 tok/s`** decode (+5.5% vs `0.1.79`), valid reasoning trace + exact answer (`410`) |
| **Gate 4** | OpenAI tool-call round-trip | **PASS** | Exact tool schema call + `XK94-BOMBAY-77` round-trip echo |
| **Gate 5a** | 57K context needle retrieval (`56,944` tokens) | **PASS** | **3/3 exact needles**, **`2,197.4 tok/s`** cold prefill (`25.91 s`), **`104.07 tok/s`** decode |
| **Gate 5b** | **111.5K multi-turn soak** (`111,408 → 111,521` tokens, 3 turns) | **PASS** | **3/3 exact needles**, **`2,078.4 tok/s`** cold prefill (`53.60 s`), **`0.205 s` warm Turn-2 TTFT** (`261×` faster), **`0.0 MiB` VRAM growth** |
| **Gate 6** | Sustained 2,048-token decode | **PASS** | Thinking OFF: **`102.69 tok/s`** · Thinking ON: **`111.29 tok/s`** (**`86.7–88.9%`** GPU expert hit rate) |
| **Gate 7** | Multimodal vision (`mmproj-BF16` on CPU) | **PASS** | Exact image description (`"A blue square sits in the center of a red background."`) in **`0.60 s`**, `0 MiB` VRAM |

---

## What Worked — and What Didn't

> [!TIP]
> **The 4 biggest levers that delivered 3.4×–3.6× over `llama.cpp`:**
> 1. **Strata engine** (`38.6 → 64.0 tok/s` decode, `3.4×` prefill, `-2.9 GiB` RAM) with NVMe direct PLE streaming.
> 2. **`IQ3_S-RCO` + DFlash2 `selq4` + static 128K `q4_0` KV** (`72 → 96.9+ tok/s`, `-4.7 GiB` RAM, zero mid-turn OOM).
> 3. **English draft sub-vocab** (`--mtp-draft-vocab draft_vocab_en.bin`, `+11.5%` lossless speedup — full 248K verification remains mathematically exact).
> 4. **Fine-grained Phase 3 wins:** `--prefill 4096` (`+10–11%` prefill), `--vram-reserve-mib 256` (`+205` GPU expert slots), `--lookup-max-t 16` (`-14.9%` short prompt latency), `STRATA_PF_FUSE_INJECT=1`, and `STRATA_CPU_IQ_ALL_EXACT1=1`.

> [!WARNING]
> **Dead ends we already tested so you don't waste time:**
> - **16 threads (`-t 16`) on 8C Zen 4:** `-22%` DDR5 bandwidth and `-39%` verify speed from SMT contention—always match physical cores (`8`).
> - **`--kv-grow` + `--kv int8` at 128K on 8 GB VRAM:** OOM-crashes mid-turn once the expert cache hits its borrow floor. Static `--kv q4_0` solves this permanently.
> - **`--kv-resident 20480` at 128K:** `-62%` prefill regression (`2,014 → 750 tok/s`) by forcing the streaming prefill path.
> - **`--short-read 0`:** `+75%` worse short TTFT (`223 → 383 ms`) due to batched prefill setup overhead.
> - **`STRATA_ARENA_THP=1`:** 4× startup compaction stall (`14 s → 56 s`).
> - **`EXL3 / ExLlamaV3`:** Unsupported in Strata (`Niko1221/Strata#556`) and ~15–34 tok/s under heavy CPU MoE offload on 8 GB VRAM.

---

## Champion Configuration Reference

Canonical configs live in [`configs/strata-profile.host.json`](configs/strata-profile.host.json), [`configs/strata-profile.container.json`](configs/strata-profile.container.json), and [`configs/omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json).

<details>
<summary>Engine flags (A/B verified rationale for every flag)</summary>

| Flag | Value | Why It Won (A/B Verified) |
|---|---|---|
| `--native` / `--native-dense-gguf` | `trunk40-IQ3_S-RCO.gguf` | 40-layer trunk split from `aimlapi/Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf`. Cuts trunk `21.7 → 16.1 GB` and average expert size `1.82 → 1.28 MB`, more than doubling GPU expert cache coverage. |
| `--ple-gguf` | `ple-IQ4_NL.gguf` | Standalone `per_layer_token_embd.weight` extracted with [`scripts/extract_ple_gguf.py`](scripts/extract_ple_gguf.py) (`11.5 GB IQ4_NL` vs `15.4 GB Q5_1`), streamed lazily from NVMe. |
| `--expert-profile` | `expert-profile-40x256.bin` | Pre-seeds the hottest experts per layer into the VRAM cache at startup. |
| `--expert-cache` | `auto` | Sizes the VRAM expert cache automatically after dense weights, static KV, and drafter allocation (`1,825` slots). |
| `--vram-reserve-mib` | `256` | Lowered from default `512` (safe because KV is static, not growing). Expanded GPU expert cache `1,620 → 1,825+` slots while keeping `373 MiB` free VRAM after all 8 CUDA graphs. Won on all 4 metrics in Wave G. |
| `--kv` / `--max-context` | `q4_0` / `131072` | **No `--kv-grow`.** Static Hadamard-rotated 4-bit KV pre-allocates the full 128K context (`~0.75 GiB`) at startup, eliminating mid-turn OOMs while keeping 3/3 exact needle retrieval at 111.5K tokens. Beats static `int8` by `+8.7%` decode (`d03`). |
| `--prefill` | `4096` | Doubles chunk size from `2048` → `+10–11%` cold prefill throughput (up to `2,114 tok/s`) and `-38 ms` short TTFT (`d01`). (`6144` gets clamped back to `3072` on 8 GB VRAM.) |
| `--draft` / `--draft-model` | `dflash2` / `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` | RadixArk's DFlash2 parallel block-diffusion drafter with `Q4_0`-quantized selector codebooks (`357 MiB` VRAM vs MTP's `702 MiB`). Beat MTP by `+5–20 tok/s` and freed `+307 MiB` VRAM for expert slots. |
| `--draft-tap` / `--draft-fallback` | `block-input` / `none` | Matches RadixArk/SGLang DFlash2 tap convention; disables fallback to keep VRAM predictable. |
| `--mtp-draft-vocab` | `draft_vocab_en.bin` | Prunes the draft LM head to the 40,525-token English/code sub-vocabulary (`+11.5%` lossless decode speedup in `s04`). |
| `--spec` / `--draft-conf` | `5` / `0.5` | Optimal speculative window & confidence threshold across Waves B, D, and H (beat `0.35`, `0.70`, `0.80`, and `--spec 6`). |
| `--lookup-max-t` | `16` | Expands short-read CUDA graph width from 7 → 16 tokens. Cut short-prompt TTFT by `-6.9%` (30-tok) and `-14.9%` (45-tok prompts) in Waves I–J. |
| `--prompt-cache` / `--prompt-cache-spread` | `4` / enabled | Keeps 4 prefix slots in host RAM, spread across requests. |
| `--conversation-cache-slots` / `--conversation-cache-min-tokens` / `--conversation-cache-mib` | `2` / `4096` / `1536` | Preserves multi-turn KV/GDN state in host RAM for conversations ≥4K tokens. Cut warm 111.5K Turn-2 TTFT to **`0.176 s`**. |
| `--vision` | enabled (container) | Runs `mmproj-Qwen4-35B-A3B-BF16.gguf` on CPU (`threads: 8, gpu: false`) via `strata-vision` so vision uses **0 MiB VRAM**. |

</details>

<details>
<summary>Environment variables (A/B verified)</summary>

| Variable | Value | Effect (A/B Verified) |
|---|---|---|
| `STRATA_SM89_PERF` | `1` | Enables Ada Lovelace (`sm_89`) performance path (`STRATA_PF_HC_REGION on`). Accepted in Wave A (`a02`). |
| `STRATA_ENGINE_NICE` | `0` | Prevents the engine from lowering its own scheduling priority on Linux desktop hosts. |
| `STRATA_PREFILL_CPU_SHARE` | `auto` | Restores hybrid CPU+GPU prefill sharing without triggering low-RAM chunk clamping (`2.5×` prefill recovery in Wave B). |
| `STRATA_PF_FUSE_INJECT` | `1` | Fuses prefill hot-cache injection; beat both controls across **all four** metrics with 0 MiB extra memory (`i03`). |
| `STRATA_CPU_IQ_ALL_EXACT1` | `1` | Uses exact-1-token CPU IQ dequantization path on AVX-512; beat both controls on `c1`, `pp4k`, and `pp16k` with 0 MiB extra memory (`k02`). |
| `STRATA_NATIVE_DENSE_ARENA` | `1` | **Phase 4 (`0.1.81`) breakthrough:** Packs all 490 dense projection matrices into 1 contiguous `1,303.7 MiB` VRAM slab (`-543 MiB` cuAlloc granule waste → `+444` GPU expert slots, 100% lossless, Wave M). |
| `STRATA_ROPE_TABLE_SKIP` | `1` | Omits the `32 MiB` RoPE lookup table (on-the-fly RoPE, `+26` more GPU expert slots → `2,207+` total; beat controls in Waves M & N; verified 3/3 exact needles at 57K & 111.5K). |
| `STRATA_HC_SOA128` | `1` | Repacks 160 HC `Q8_0` matrices in-place to SoA128 (`+0.0 MiB` VRAM); beat controls in Waves O & P. |
| `STRATA_PF_R16` | `1` | Zero-VRAM scaled FP16 prefill residual from layer 1; `+2.5%` pp4k and `+3.7%` pp16k (`p03`). |
| `STRATA_DF2_KV_FUSE` | `1` | Fused DFlash2 KV kernel; beat both controls in Wave Q (`q01`). |
| `STRATA_QSA_SPLIT_FUSE_Q8` | `1` | Fused Q8 QSA split-attention kernel; 4/4 sweep over controls in Wave Q (`q02`). |
| `STRATA_ROUTER_FUSED` | `1` | Fused MoE router kernel; 3/3 sweep over controls in Wave Q (`q03`). |
| `STRATA_METRICS_FORMAT` | `prometheus` | Added by [`docker/strata-local-ai/patch_strata.py`](docker/strata-local-ai/patch_strata.py) so Omarchy Local AI scrapes vLLM-compatible Prometheus metrics while Strata's browser Monitor tab still gets JSON. |

</details>

---

## Quick Start & Reproduction

![4-step quick start pipeline: download upstream assets, prepare trunk/PLE/DFlash2 shards, launch host or Docker Local AI, and verify 7/7 128K gates](docs/images/setup-pipeline.svg)

### 1. Acquire Upstream Components

1. **Install Strata** (`v0.2.32`: `strata-control 0.1.82` + `strata-q4-lite 0.1.81` CUDA 13 unified engine, which bundles `strata-vision`):
   - Download from [Niko1221/Strata Releases](https://github.com/Niko1221/Strata/releases).
2. **Download the model weights:**
   - **Quantized GGUF:** `Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf` from [`aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF`](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF).
   - **DFlash2 drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), converted with Strata's `tools/dflash2_pack.py --q4_0-selector` to `qwen4-35b-a3b-dflash2.q4_0-selq4.pack`.
   - **Vision projector:** `mmproj-BF16.gguf` from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (renamed to `mmproj-Qwen4-35B-A3B-BF16.gguf`).

### 2. Prepare the Trunk, Pack, and Standalone PLE Shard

- Split the 40-layer trunk (`trunk40-IQ3_S-RCO.gguf`) and build `pack/` using Strata's `tools/qwen4_split_gguf.py` and `tools/iq_pack.py`.
- Extract the standalone PLE n-gram table (`ple-IQ4_NL.gguf`) using [`scripts/extract_ple_gguf.py`](scripts/extract_ple_gguf.py):
  ```bash
  STRATA_CONTROL=/path/to/strata-control \
    python3 scripts/extract_ple_gguf.py \
      --gguf /path/to/Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf \
      --out /path/to/model/ple-IQ4_NL.gguf
  ```

### 3. Launch (Host or Docker / Omarchy Local AI)

**Option A — Standalone on host** (after replacing `/path/to/...` placeholders in [`configs/strata-profile.host.json`](configs/strata-profile.host.json), or via [`systemd/strata-qwen4.service`](systemd/strata-qwen4.service)):

```bash
STRATA_SM89_PERF=1 \
STRATA_ENGINE_NICE=0 \
STRATA_PREFILL_CPU_SHARE=auto \
STRATA_PF_FUSE_INJECT=1 \
STRATA_CPU_IQ_ALL_EXACT1=1 \
STRATA_NATIVE_DENSE_ARENA=1 \
STRATA_ROPE_TABLE_SKIP=1 \
STRATA_HC_SOA128=1 \
STRATA_PF_R16=1 \
STRATA_DF2_KV_FUSE=1 \
STRATA_QSA_SPLIT_FUSE_Q8=1 \
STRATA_ROUTER_FUSED=1 \
  /path/to/strata-control/bin/strata serve \
    --config configs/strata-profile.host.json \
    --host 127.0.0.1 \
    --port 11435 \
    --offline
```

**Option B — Docker / Omarchy Local AI** (place `strata-control` and `strata-q4-lite` engine directories into `docker/strata-base/control/` and `engine/`, and `strata-vision` in `docker/strata-local-ai/`):

```bash
docker build -t local/strata-q4-lite:0.1.81 docker/strata-base/
docker build -t local/strata-q4-lite:0.1.81-localai docker/strata-local-ai/
```

`patch_strata.py` patches Strata's control server to expose vLLM-compatible Prometheus metrics (`process_start_time_seconds`, monotonic in-flight `vllm:generation_tokens_total`, prefill token/time counters), fast `<1 ms` `/v1/messages` probe validation, and uvicorn-style access logs for Local AI's API source tracker. Merge [`configs/omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json) into `~/.local-ai/recipes.json` (adjusting `weights[0].path`) and start it from Omarchy Local AI.

### 4. Verify with the 128K Acceptance Gates

```bash
python3 scripts/run_gates_128k.py http://127.0.0.1:18701 qwen4-35b-a3b-uncensored ./gates-result.json
```

---

## Measured Hardware

Measured directly via microbenchmarks (not spec sheets — see [`benchmarks/THEORY.md`](benchmarks/THEORY.md)):

| Component | Hardware | Measured Performance |
|---|---|---|
| **Laptop / OS** | ASUS TUF Gaming A15 (`FA507UV`), Arch Linux ([Omarchy](https://github.com/omacom/omarchy)) | AC power, `performance` governor |
| **CPU** | AMD Ryzen 7 8845HS (8C / 16T Zen 4, AVX-512 + VNNI + BF16) | Peak DDR5 read at **8 threads: `52.33 GB/s`** (16T SMT drops `-21.6%` to `41.00 GB/s`) |
| **RAM** | 32 GB DDR5 (`30.63 GiB` usable) | `17.94 GiB` container RSS under load (`~6 GiB` free host RAM) |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`AD107M`, `sm_89`, 8,188 MiB VRAM, 140 W TGP) | **`234.40 GB/s`** D2D VRAM bandwidth · **`32.32 TFLOPS`** FP16 Tensor Core GEMM · **`12.23 / 12.30 GB/s`** PCIe Gen4 H2D/D2H |
| **Driver / CUDA** | NVIDIA `620.85.02`, CUDA `13.5` UMD | CUDA 13 unified engine build of Strata (`0.1.81` / `v0.2.32`) |
| **NVMe SSD** | Micron 2400 1 TB PCIe Gen4 NVMe | `~3.05 GB/s` sequential read · Direct I/O (`--ple-io direct`) ~61K PLE rows/s |

---

## Repository Layout

```text
.
├── README.md                              # Visual overview, results, architecture, quick start & credits
├── LICENSE                                # MIT License
├── configs/
│   ├── strata-profile.host.json           # Standalone host Strata profile
│   ├── strata-profile.container.json      # Containerized Strata profile (with BF16 CPU vision)
│   ├── omarchy-local-ai-recipe.json       # Omarchy Local AI recipe entry (Strata 0.1.81 + 128K + Vision)
│   ├── benchmark-config.json              # bench.py harness config for best-strata-128k-p3
│   └── ceiling.json                       # Measured hardware roofline input for ceiling.py
├── docs/images/
│   ├── overview.svg                       # Hero banner with KPI cards & 3-tier isometric stack
│   ├── soak-128k-demo.gif                 # Animated 111.5K multi-turn soak & flat-VRAM telemetry
│   ├── decode.svg                         # Decode speed progression chart (llama.cpp → Strata 0.1.79)
│   ├── placement.svg                      # Three-tier memory placement (GPU / DDR5 / NVMe)
│   ├── vram-budget.svg                    # 8 GB RTX 4060 VRAM allocation breakdown
│   ├── inference-flow.svg                 # Hybrid DFlash2 + GPU/CPU MoE + NVMe PLE + Vision flow
│   ├── gates-128k.svg                     # 7/7 live verification scorecard & 309× warm cache speedup
│   └── setup-pipeline.svg                 # 4-step reproduction pipeline diagram
├── docker/
│   ├── strata-base/
│   │   ├── Dockerfile                     # Base Strata container (Node 26 / Debian Trixie slim)
│   │   └── entrypoint.sh                  # Container entrypoint
│   └── strata-local-ai/
│       ├── Dockerfile                     # Local AI compatibility image (vision + Prometheus patch)
│       └── patch_strata.py                # Prometheus metrics, /v1/messages guard & access-log patch
├── scripts/
│   ├── extract_ple_gguf.py                # Standalone PLE shard extractor
│   ├── run_gates_128k.py                  # 128K multi-turn soak, tools, reasoning & speed gates
│   ├── bench.py                           # Engine-agnostic hill-climb harness (Sybil Solutions)
│   ├── ceiling.py                         # Theoretical roofline calculator (Sybil Solutions)
│   ├── queue.sh                           # Interleaved A/B experiment queue runner
│   ├── srv.sh                             # Clean process-tree start/stop helper
│   └── mem_tree.sh                        # Combined Host VmRSS + NVIDIA GPU VRAM probe
├── benchmarks/
│   ├── THEORY.md                          # Measured hardware inventory & theoretical ceilings
│   ├── EXPERIMENT_LOG.md                  # Complete optimization log (Waves 1–7, S1–S4, A–L, 0.1.79)
│   ├── gates-phase2-128k.json             # Phase 2 128K verification results
│   ├── gates-phase3-128k-live.json        # Phase 3 (Strata 0.1.77) live Docker 7/7 gate results
│   ├── gates-strata-0.1.79-128k-live.json # Strata v0.2.30 (0.1.79) live Docker 7/7 gate results
│   └── gates-strata-0.1.81-128k-live.json # Strata v0.2.32 (0.1.81) live Docker 7/7 gate results
└── systemd/
    └── strata-qwen4.service               # Example systemd user unit
```

---

## Credits & Acknowledgments

This setup is only possible because of an extraordinary stack of open-source engineering, model releases, quantization work, and academic research. Full credit goes to the creators and researchers below:

### Inference Engine & Desktop Platform
- **[Strata](https://github.com/Niko1221/Strata) by Niko Veit (`Niko1221`)** — The engine that made running a 35B MoE model at ~111–119 tok/s and 128K context on an 8 GB laptop GPU possible, including the adaptive GPU expert cache (`ADAPT_FETCH=2`), NVMe direct PLE streaming, `sm_89` kernels, rotated `q4_0` KV cache, DFlash2 CUDA kernels, and `strata-vision`.
- **[Omarchy](https://github.com/omacom/omarchy) & [Omarchy Local AI](https://github.com/omacom/omarchy-local-ai)** (`omacom` and **`0xSero` / `sero.local-ai`**, [`0xSero/local-ai-registry`](https://huggingface.co/datasets/0xSero/local-ai-registry)) — Desktop environment, rootless local model container orchestration, recipe system, telemetry dashboard, and coding-agent integration.
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** by **Georgi Gerganov & contributors** — The GGUF format, `IQ3_S` / `IQ4_NL` / `Q4_0` quantization schemes, and the `llama.cpp` baseline engine used in Phase 1.

### Model Weights, Quantization, Drafter & Vision
- **Qwen Team (Alibaba)** — Base **Qwen4-35B-A3B** (`qwen4exp`) hybrid GDN + MoE + PLE architecture and open weights.
- **[AtomicChat](https://huggingface.co/AtomicChat)** — Uncensored / abliterated v1.8 weights (`Qwen4-35B-A3B-Uncensored`) and initial `AD-IQ4_XS` GGUF baseline.
- **[AI/ML API (`aimlapi`)](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF)** — Publishing the `Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf` quantized checkpoint used in the champion configuration.
- **[ISTA-DASLab (IST Austria)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)** — **Michael Helcig & Dan Alistarh** for **GSQ + RCO** mixed-precision bit allocation ([*Model Compression with Exact Budget Constraints via Riemannian Manifolds*, arXiv:2605.00649](https://arxiv.org/abs/2605.00649)).
- **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — Training and releasing the open-source `Qwen4-35B-A3B-Dflash2` (Apache-2.0) speculative drafter checkpoint.
- **[Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** — Providing the `mmproj-BF16.gguf` vision projector and Qwen4 GGUF shard conventions.

### Academic Research Foundations
- **DFlash** — **Jian Chen, Yesheng Liang, and Zhijian Liu** (UC San Diego), [*DFlash: Block Diffusion for Flash Speculative Decoding* (arXiv:2602.06036)](https://arxiv.org/abs/2602.06036).
- **RCO** — **Michael Helcig and Dan Alistarh** (ISTA-DASLab), [*Model Compression with Exact Budget Constraints via Riemannian Manifolds* (arXiv:2605.00649)](https://arxiv.org/abs/2605.00649).
- **QuaRot** — **Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman**, [*QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (arXiv:2404.00456)](https://arxiv.org/abs/2404.00456).
- **TurboQuant** — **Amir Zandieh, Majid Daliri, Majid Hadian, and Vahab Mirrokni**, [*TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate* (arXiv:2504.19874)](https://arxiv.org/abs/2504.19874).

### Benchmarking & Optimization Methodology
- **[Sybil Solutions (`sybil-solutions/inference-optimisation-skill`)](https://github.com/sybil-solutions/inference-optimisation-skill)** — The MIT-licensed hill-climbing framework, roofline calculator (`scripts/ceiling.py`), OpenAI-compatible benchmark harness (`scripts/bench.py`), interleaved Control-Candidate-Control `queue.sh` discipline, and acceptance gate methodology.

---

## License

Configuration files, patches, and documentation in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)).

- `scripts/bench.py`, `scripts/ceiling.py`, and `scripts/queue.sh` are adapted from [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT License, © 2026 Sybil Solutions contributors).
- Model weights, drafter checkpoints, and Strata binaries are **not** included in this repository and remain subject to their respective upstream licenses.
