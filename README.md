# Qwen4-35B-A3B-Uncensored on an 8 GB RTX 4060

![Strata and DFlash2 on an RTX 4060 laptop with 32 GB DDR5 and 128K context](docs/images/overview.svg)

**[Quick start](#quick-start--reproduction)** · [Benchmark results](#headline-results) · [Memory placement](#architecture--memory-placement) · [Host profile](configs/strata-profile.host.json) · [Verification data](benchmarks/gates-strata-0.1.79-128k-live.json)

Run **Qwen4-35B-A3B-Uncensored** locally with vision, reasoning and tool calling using [Strata](https://github.com/Niko1221/Strata) and [Omarchy Local AI](https://github.com/omacom/omarchy-local-ai). The GPU reserves the full 128K KV cache at startup. In the verification run, VRAM usage grew by **0.0 MiB** as the context filled.

| Configuration | Single-user decode | Peak RAM + VRAM |
|---|---:|---:|
| llama.cpp baseline · 32K | 33.17 tok/s | 28.66 GiB |
| Strata Phase 2 · 128K | **96.86 tok/s** | 22.64 GiB |
| Strata Phase 3 · 128K with vision (`0.1.77`/`0.1.78`, active desktop) | **85.6–97.5 tok/s** | ~22.9–24.8 GiB |
| **Strata `v0.2.30` (`0.1.79`) · 128K with vision (live Docker)** | **111.4–119.4 tok/s** | ~25.25 GiB (`17.94 GiB` RAM + `7.31 GiB` VRAM) |

The latest Strata `0.1.79` (`v0.2.30`) verification run reached **2,113.6 tok/s** on 57K cold prefill (**2,050.4 tok/s** at 111.5K), **111.35 / 119.36 tok/s** sustained 2,048-token decode (thinking OFF / ON), and **176 ms** warm multi-turn TTFT at 111.5K context. See the [experiment log](benchmarks/EXPERIMENT_LOG.md) for the tuning history across 166 runs.

<details>
<summary>Full table of contents</summary>

- [Headline Results](#headline-results)
- [Measured Hardware](#measured-hardware)
- [Architecture & Memory Placement](#architecture--memory-placement)
- [Champion Configuration Explained](#champion-configuration-explained)
  - [Engine Flags](#engine-flags)
  - [Environment Variables](#environment-variables)
  - [Vision Pipeline](#vision-pipeline)
- [128K Production Verification (7/7 Gates)](#128k-production-verification-77-gates)
- [Optimization Journey Summary](#optimization-journey-summary)
- [Quick Start & Reproduction](#quick-start--reproduction)
- [Repository Layout](#repository-layout)
- [Credits & Acknowledgments](#credits--acknowledgments)
- [License](#license)

</details>

## Headline Results

![Median decode rose from 33.17 to 96.86 tokens per second across four configurations.](docs/images/decode.svg)

All hill-climb benchmarks were run on AC power (`performance` CPU governor) using an interleaved **Control → Candidate → Control** protocol (`scripts/bench.py` + `scripts/queue.sh`) with token counts taken strictly from server `usage` stats (`stream_options: {"include_usage": true}`).

| Milestone / Configuration | Engine | Quant | Context | `c1` Decode (median) | Code / Sustained Decode | Cold Prefill (4K / 16K) | Short TTFT | Peak Mem (RSS + VRAM) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`-fit on`) | `llama.cpp` `b13146` | `AD-IQ4_XS` | 32K | `33.17 tok/s` | ~33 tok/s | `485 / 559 tok/s` | `261 ms` | `28.66 GiB` |
| Best `llama.cpp` (`e09-vram5-ub512`, MTP `n_max=1`) | `llama.cpp` `b13146` | `AD-IQ4_XS` | 32K | `40.39 tok/s` | `44.0 tok/s` | `464 / 526 tok/s` | `255 ms` | `30.88 GiB` |
| Phase 1 Champion (`s08-minp05`, MTP `spec 4`) | Strata `0.1.77` | `AD-IQ4_XS` | 32K | `75.72 tok/s` | `88.0 tok/s` | `1,654 / 2,042 tok/s` | `240 ms` | `26.88 GiB` |
| Phase 1 Production 64K (`s11-ctx64k`) | Strata `0.1.77` | `AD-IQ4_XS` | 64K | `72.06 tok/s` | `80.9 tok/s` | `1,619 / 2,030 tok/s` | `252 ms` | `26.88 GiB` |
| Phase 2 Champion (`e02-conv-cache-spread`, DFlash2) | Strata `0.1.77` | `IQ3_S-RCO` | **128K static** | **`96.86 tok/s`** | **`129.0 tok/s`** | `1,529 / 1,879 tok/s` | `181 ms` | **`22.64 GiB`** |
| Phase 3 Champion (Live Production, Vision + 128K) | Strata `0.1.77` / `0.1.78` | `IQ3_S-RCO` | 128K static | `85.6–97.5 tok/s`\* | `102.9–111.6 tok/s` | `1,683 / 2,085 tok/s` | `208 ms` (`-14.9%` on 45-tok reads) | `~22.9–24.8 GiB` |
| **Current Production (`v0.2.30`, Vision + 128K)** | **Strata `0.1.79`** | **`IQ3_S-RCO`** | **128K static** | **`111.4 tok/s`**† | **`119.4–127.7 tok/s`** | **`2,050 / 2,114 tok/s`** (111K / 57K) | **`176 ms`** (warm 111.5K T2) | **`~25.25 GiB`** (`17.94 GiB` container RSS) |

\* *Phase 3 head-to-head runs were measured with an active desktop session (`firefox` + `Hyprland`) competing for CPU cores (`84.5 → 87.0 tok/s` mean on identical 6-prompt panel, `-14.9%` on 45-token prompt read latency, and `3.77×` faster warm 111.5K multi-turn TTFT: `0.833 s → 0.221 s`). On an idle host, decode reaches ~97–110 tok/s.*
† *Strata `v0.2.30` (`0.1.79` control + `0.1.79` CUDA 13 engine) live Docker 7/7 gate run (`benchmarks/gates-strata-0.1.79-128k-live.json`): `111.35 tok/s` sustained 2,048-token decode (thinking OFF), `119.36 tok/s` (thinking ON), `127.67 tok/s` reasoning gate, `2,113.6 tok/s` 57K prefill, `2,050.4 tok/s` 111.5K prefill, `0.0 MiB` VRAM growth.*

---

## Measured Hardware

Measured directly via microbenchmarks (not spec sheets — see [`benchmarks/THEORY.md`](benchmarks/THEORY.md)):

| Component | Hardware | Measured Performance |
|---|---|---|
| **Laptop / OS** | ASUS TUF Gaming A15 (`FA507UV`), Arch Linux ([Omarchy](https://github.com/omacom/omarchy)) | AC power, `performance` governor |
| **CPU** | AMD Ryzen 7 8845HS (8C / 16T Zen 4, AVX-512 + VNNI + BF16) | Peak DDR5 read at **8 threads: `52.33 GB/s`** (16T SMT drops `-21.6%` to `41.00 GB/s`) |
| **RAM** | 32 GB DDR5 (`30.63 GiB` usable) | `~18.1 GiB` container RSS under load (`~6 GiB` free host RAM) |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`AD107M`, `sm_89`, 8,188 MiB VRAM, 140 W TGP) | **`234.40 GB/s`** D2D VRAM bandwidth · **`32.32 TFLOPS`** FP16 Tensor Core GEMM · **`12.23 / 12.30 GB/s`** PCIe Gen4 H2D/D2H |
| **Driver / CUDA** | NVIDIA `620.85.02`, CUDA `13.5` UMD | CUDA 13 engine build of Strata |
| **NVMe SSD** | Micron 2400 1 TB PCIe Gen4 NVMe | `~3.05 GB/s` sequential read · Direct I/O (`--ple-io direct`) ~61K PLE rows/s |

---

## Architecture & Memory Placement

![The GPU holds hot experts and the static KV cache. The CPU handles cache misses and vision. NVMe supplies embedding rows on demand.](docs/images/placement.svg)

`Qwen4-35B-A3B` (`qwen4exp`) is a 40-layer hybrid Mixture-of-Experts model: **30 GDN (linear attention) layers + 10 full-attention layers**, **256 routed experts (top-8 active = 3.125%)**, a **11.5 GB Per-Layer Embedding (PLE) n-gram table**, and a **BF16 vision projector**.

Moving from `AD-IQ4_XS` (21.7 GB trunk) to **`IQ3_S-RCO`** (16.1 GB trunk, mixed-bit Riemannian Constrained Optimization layout) and replacing the MTP drafter (`702 MiB` VRAM) with **DFlash2 `selq4`** (`357 MiB` VRAM) unlocked a **2.75× larger GPU expert cache** (`666 → 1,828` slots = **17.9% of all 10,240 experts resident in VRAM**), pushing runtime GPU expert hit rates to **76.5–86.2%**.

| Tier | Component | Size | Quant / Format | Role |
|---|---|---:|---|---|
| **RTX 4060 VRAM** (`~7.49 GiB` used, `373–396 MiB` free) | Dense per-layer weights (attn, GDN, shared exp, routers, PLE proj) | `1.46 GiB` | Q4_K / Q5_K / Q6_K / Q8_0 / BF16 | 100% GPU resident |
| **RTX 4060 VRAM** | LM head (`output.weight`) | `0.39 GiB` | `Q6_K` | 100% GPU resident |
| **RTX 4060 VRAM** | **Static 128K KV cache** (10 full-attn layers, Hadamard-rotated) | `~0.75 GiB` | `q4_0` | Pre-allocated at startup → **0.0 MiB growth, impossible to OOM mid-turn** |
| **RTX 4060 VRAM** | **DFlash2 `selq4`** parallel block-diffusion drafter + EN draft vocab | `0.35 GiB` | `Q4_0` + `Q4_0` selector codebooks | Drafts up to 5 tokens in 1 pass (`~1.66 ms/window`) |
| **RTX 4060 VRAM** | **Adaptive GPU Expert Cache (`1,828` slots)** | `~2.3 GiB` | `IQ3_S` / `IQ3_XXS` / `IQ2` | Static hot experts (`expert-profile-40x256.bin`) + dynamic `ADAPT_FETCH=2` → **76–86% hit rate** |
| **RTX 4060 VRAM** | CUDA graphs (8 graphs: `T=1..7, 16`) + scratchpad | `~2.2 GiB` | Runtime | Eliminates kernel launch overhead |
| **Host DDR5 RAM** (`~18.1 GiB` container RSS) | Routed experts (remaining ~82%) + `token_embd.weight` (BF16 lookup) + prompt/conv caches + CPU vision | `~14–18 GiB` | Pinned host RAM + mmap | AVX-512 Zen 4 CPU pool computes GPU-cache misses in parallel |
| **NVMe SSD** | PLE n-gram table (`ple-IQ4_NL.gguf`) | `10.73 GiB` | `IQ4_NL` | Streamed on demand via direct NVMe I/O (not held in RAM) |

---

## Champion Configuration Explained

Canonical configs live in [`configs/strata-profile.host.json`](configs/strata-profile.host.json), [`configs/strata-profile.container.json`](configs/strata-profile.container.json), and [`configs/omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json).

### Engine Flags

| Flag | Value | Why It Won (A/B Verified) |
|---|---|---|
| `--native` / `--native-dense-gguf` | `trunk40-IQ3_S-RCO.gguf` | 40-layer trunk split from `aimlapi/Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf`. Cuts trunk `21.7 → 16.1 GB` and average expert size `1.82 → 1.28 MB`, more than doubling GPU expert cache coverage. |
| `--ple-gguf` | `ple-IQ4_NL.gguf` | Standalone `per_layer_token_embd.weight` extracted with [`scripts/extract_ple_gguf.py`](scripts/extract_ple_gguf.py) (`11.5 GB IQ4_NL` vs `15.4 GB Q5_1`), streamed lazily from NVMe. |
| `--expert-profile` | `expert-profile-40x256.bin` | Pre-seeds the hottest experts per layer into the VRAM cache at startup. |
| `--expert-cache` | `auto` | Sizes the VRAM expert cache automatically after dense weights, static KV, and drafter allocation (`1,828` slots). |
| `--vram-reserve-mib` | `256` | Lowered from default `512` (safe because KV is static, not growing). Expanded GPU expert cache `1,620 → 1,828` slots (`+12.8%`), lifting hit rate from `74–84%` to `76.5–86.2%` while keeping `373–396 MiB` free VRAM after all 8 CUDA graphs. Won on all 4 metrics in Wave G. |
| `--kv` / `--max-context` | `q4_0` / `131072` | **No `--kv-grow`.** Static Hadamard-rotated 4-bit KV pre-allocates the full 128K context (`~0.75 GiB`) at startup, completely eliminating `the K/V cannot grow: no VRAM is left` OOM crashes while keeping 3/3 exact needle retrieval at 111.5K tokens. Beats static `int8` by `+8.7%` decode (`d03`). |
| `--prefill` | `4096` | Doubles chunk size from `2048` → `+10–11%` cold prefill throughput (`1,540 / 1,879 tok/s`, up to `2,085 tok/s` at 57K) and `-38 ms` short TTFT (`d01`). (`6144` gets clamped back to `3072` on 8 GB VRAM.) |
| `--draft` / `--draft-model` | `dflash2` / `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` | RadixArk's DFlash2 parallel block-diffusion drafter with `Q4_0`-quantized selector codebooks (`357 MiB` VRAM vs MTP's `702 MiB`). Beat MTP by `+5–20 tok/s` (especially on code) and freed `+307 MiB` VRAM for expert slots. |
| `--draft-tap` / `--draft-fallback` | `block-input` / `none` | Matches RadixArk/SGLang DFlash2 tap convention; disables fallback to keep VRAM predictable. |
| `--mtp-draft-vocab` | `draft_vocab_en.bin` | Prunes the draft LM head to the 40,525-token English/code sub-vocabulary (`+11.5%` lossless decode speedup in `s04` — verification against the full 248K target vocab remains mathematically exact). |
| `--spec` / `--draft-conf` | `5` / `0.5` | Optimal speculative window & confidence threshold across Waves B, D, and H (beat `0.35`, `0.70`, `0.80`, and `--spec 6`). |
| `--lookup-max-t` | `16` | Expands short-read CUDA graph width from 7 → 16 tokens. Cut short-prompt TTFT by **`-6.9%`** (30-tok) and **`-14.9%`** (`388.5 → 330.5 ms` on 45-tok prompts) in Waves I–J. |
| `--prompt-cache` / `--prompt-cache-spread` | `4` / enabled | Keeps 4 prefix slots in host RAM, spread across requests. |
| `--conversation-cache-slots` / `--conversation-cache-min-tokens` / `--conversation-cache-mib` | `2` / `4096` / `1536` | Preserves multi-turn KV/GDN state in host RAM for conversations ≥4K tokens. Cut warm 111.5K Turn-2 TTFT to **`0.221 s`** (`e02`). |
| `--vision` | enabled (container) | Runs `mmproj-Qwen4-35B-A3B-BF16.gguf` on CPU (`threads: 8, gpu: false`) via `strata-vision` so vision uses **0 MiB VRAM**. |

### Environment Variables

| Variable | Value | Effect (A/B Verified) |
|---|---|---|
| `STRATA_SM89_PERF` | `1` | Enables Ada Lovelace (`sm_89`) performance path (`STRATA_PF_HC_REGION on`). Accepted in Wave A (`a02`). |
| `STRATA_ENGINE_NICE` | `0` | Prevents the engine from lowering its own scheduling priority on Linux desktop hosts. |
| `STRATA_PREFILL_CPU_SHARE` | `auto` | Restores hybrid CPU+GPU prefill sharing without triggering low-RAM chunk clamping (`2.5×` prefill recovery in Wave B). |
| `STRATA_PF_FUSE_INJECT` | `1` | Fuses prefill hot-cache injection; beat both controls across **all four** metrics (`c1`, `pp4k`, `pp16k`, `ttft`) with 0 MiB extra memory (`i03`). |
| `STRATA_CPU_IQ_ALL_EXACT1` | `1` | Uses exact-1-token CPU IQ dequantization path on AVX-512; beat both controls on `c1`, `pp4k`, and `pp16k` with 0 MiB extra memory (`k02`). |
| `STRATA_METRICS_FORMAT` | `prometheus` | Added by [`docker/strata-local-ai/patch_strata.py`](docker/strata-local-ai/patch_strata.py) so Omarchy Local AI scrapes vLLM-compatible Prometheus metrics while Strata's browser Monitor tab still gets JSON. |

### Vision Pipeline

Vision is offloaded entirely to the 8-core Zen 4 CPU (`"gpu": false, "threads": 8, "max_tokens": 1024`) using `strata-vision` and Unsloth's `mmproj-BF16.gguf` (`902 MB`), preserving 100% of VRAM for text generation, the 128K KV cache, and the GPU expert cache.

---

## 128K Production Verification (7/7 Gates)

Verified on the live `local/strata-q4-lite:0.1.79-localai` (`v0.2.30`) Docker container using [`scripts/run_gates_128k.py`](scripts/run_gates_128k.py) — full raw output in [`benchmarks/gates-strata-0.1.79-128k-live.json`](benchmarks/gates-strata-0.1.79-128k-live.json) (previous `0.1.77` baseline preserved in [`benchmarks/gates-phase3-128k-live.json`](benchmarks/gates-phase3-128k-live.json)):

| Gate | Test | Result | Key Metrics (`Strata 0.1.79 / v0.2.30`) |
|---|---|---:|---|
| **Gate 1** | Model load & `/v1/models` | **PASS** | `1,825` GPU expert slots, `373 MiB` free VRAM (`7,485 MiB` used) |
| **Gate 2** | Basic chat (`T=0.0`, thinking OFF) | **PASS** | `0.302 s` TTFT, exact stop |
| **Gate 3** | Reasoning (`enable_thinking: true`) | **PASS** | **`127.67 tok/s`** decode, valid reasoning trace + exact answer (`410`) |
| **Gate 4** | OpenAI tool-call round-trip | **PASS** | Exact tool schema call + `XK94-BOMBAY-77` round-trip echo |
| **Gate 5a** | 57K context needle retrieval (`56,944` tokens) | **PASS** | **3/3 exact needles**, **`2,113.6 tok/s`** cold prefill (`26.94 s`), **`99.90 tok/s`** decode, `373 MiB` free VRAM |
| **Gate 5b** | **111.5K multi-turn soak** (`111,408 → 111,525` tokens, 3 turns) | **PASS** | **3/3 exact needles**, **`2,050.4 tok/s`** cold prefill (`54.34 s`), **`0.176 s` warm Turn-2 TTFT**, **`90.74 tok/s`** Turn-3 decode, **`373 MiB` free VRAM (0.0 MiB growth, zero OOM)** |
| **Gate 6** | Sustained 2,048-token decode | **PASS** | Thinking OFF: **`111.35 tok/s`** · Thinking ON: **`119.36 tok/s`** (`81.7%` GPU expert hit rate) |
| **Gate 7** | Multimodal vision (`mmproj-BF16` on CPU) | **PASS** | Exact image description (`"A blue square sits centered on a red background."`) |

---

## Optimization Journey Summary

Full chronological numbers for every wave and rejected experiment are in [`benchmarks/EXPERIMENT_LOG.md`](benchmarks/EXPERIMENT_LOG.md) and [`benchmarks/THEORY.md`](benchmarks/THEORY.md). Highlights of what worked — and what **did not**:

- **Biggest wins:**
  1. Switching from `llama.cpp` to **Strata** (`38.6 → 64.0 tok/s` decode, `3.4×` prefill, `-2.9 GiB` RAM).
  2. English draft sub-vocab (`--mtp-draft-vocab draft_vocab_en.bin`, `+11.5%` lossless).
  3. Switching from `AD-IQ4_XS` + MTP to **`IQ3_S-RCO` + DFlash2 `selq4`** + static 128K `q4_0` KV (`72 → 96.9 tok/s`, `-4.7 GiB` RAM, zero mid-turn OOM).
  4. **`--prefill 4096`** (`+10–11%` prefill), **`--vram-reserve-mib 256`** (`1,620 → 1,828` GPU expert slots), **`--lookup-max-t 16`** (`-14.9%` short prompt read latency), **`STRATA_PF_FUSE_INJECT=1`**, and **`STRATA_CPU_IQ_ALL_EXACT1=1`**.
- **Notable rejected levers (saved here so you don't waste time re-testing):**
  - `-t 16` / `-tb 16` on 8C Zen 4: `-22%` DDR5 bandwidth and `-39%` `llama.cpp` MTP verify speed due to SMT contention (always match physical cores: `8`).
  - `--kv-grow` + `--kv int8` at 128K on 8 GB VRAM: crashes mid-turn once expert cache hits its borrow floor. Static `--kv q4_0` solves this permanently.
  - `--kv-resident 20480` at 128K: `-62%` prefill regression (`2,014 → 750 tok/s`) by forcing the streaming prefill path.
  - `--short-read 0`: `+75%` worse short TTFT (`223 → 383 ms`) due to batched prefill setup floor.
  - `STRATA_ARENA_THP=1`: 4× startup compaction stall (`14 s → 56 s`).
  - `EXL3 / ExLlamaV3`: unsupported in Strata (`Niko1221/Strata#556`) and significantly slower (~15–34 tok/s) under heavy CPU MoE offload on 8 GB VRAM.

---

## Quick Start & Reproduction

### 1. Acquire Upstream Components

1. **Install Strata** (`v0.2.30`: `strata-control 0.1.79` + `strata-q4-lite 0.1.79` CUDA 13 engine, which includes `strata-vision`):
   - Download from [Niko1221/Strata Releases](https://github.com/Niko1221/Strata/releases).
2. **Download the model weights:**
   - **Quantized GGUF:** `Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf` from [`aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF`](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF) (uncensored v1.8 by AtomicChat, GSQ-RCO layout from ISTA-DASLab).
   - **DFlash2 drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), converted with Strata's `tools/dflash2_pack.py --q4_0-selector` to `qwen4-35b-a3b-dflash2.q4_0-selq4.pack`.
   - **Vision projector:** `mmproj-BF16.gguf` from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (renamed to `mmproj-Qwen4-35B-A3B-BF16.gguf`).
3. **Prepare the 40-layer trunk, pack, and standalone PLE shard:**
   - Split the 40-layer trunk (`trunk40-IQ3_S-RCO.gguf`) and build the dense pack (`pack/`) using Strata's `tools/qwen4_split_gguf.py` and `tools/iq_pack.py`.
   - Extract the standalone PLE n-gram table (`ple-IQ4_NL.gguf`) from the combined GGUF using [`scripts/extract_ple_gguf.py`](scripts/extract_ple_gguf.py):
     ```bash
     STRATA_CONTROL=/path/to/strata-control \
       python3 scripts/extract_ple_gguf.py \
         --gguf /path/to/Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf \
         --out /path/to/model/ple-IQ4_NL.gguf
     ```

### 2. Run Standalone (Host)

Update the `/path/to/...` placeholders in [`configs/strata-profile.host.json`](configs/strata-profile.host.json), then launch:

```bash
STRATA_SM89_PERF=1 \
STRATA_ENGINE_NICE=0 \
STRATA_PREFILL_CPU_SHARE=auto \
STRATA_PF_FUSE_INJECT=1 \
STRATA_CPU_IQ_ALL_EXACT1=1 \
  /path/to/strata-control/bin/strata serve \
    --config configs/strata-profile.host.json \
    --host 127.0.0.1 \
    --port 11435 \
    --offline
```

A sanitized systemd user unit is also provided in [`systemd/strata-qwen4.service`](systemd/strata-qwen4.service).

### 3. Run in Docker / Omarchy Local AI

1. Build the base Strata container from [`docker/strata-base/`](docker/strata-base/) (placing your downloaded `strata-control` and `strata-q4-lite` engine directories in `control/` and `engine/`):
   ```bash
   docker build -t local/strata-q4-lite:0.1.79 docker/strata-base/
   ```
2. Build the Omarchy Local AI compatibility layer from [`docker/strata-local-ai/`](docker/strata-local-ai/) (placing `strata-vision` from the Strata release alongside the Dockerfile):
   ```bash
   docker build -t local/strata-q4-lite:0.1.79-localai docker/strata-local-ai/
   ```
   `patch_strata.py` patches Strata's control server to expose vLLM-compatible Prometheus metrics (`process_start_time_seconds`, monotonic in-flight `vllm:generation_tokens_total`, prefill token/time counters), fast `<1 ms` `/v1/messages` probe validation, and uvicorn-style access logs for Local AI's API source tracker.
3. Merge [`configs/omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json) into `~/.local-ai/recipes.json` (adjusting `weights[0].path` to your model directory) and start it from Omarchy Local AI.

### 4. Verify with the 128K Acceptance Gates

```bash
python3 scripts/run_gates_128k.py http://127.0.0.1:18701 qwen4-35b-a3b-uncensored ./gates-result.json
```

---

## Repository Layout

```text
.
├── README.md                          # Overview, results, flag rationale, reproduction & credits
├── LICENSE                            # MIT License
├── configs/
│   ├── strata-profile.host.json       # Standalone host Strata profile (Phase 3 champion)
│   ├── strata-profile.container.json  # Containerized Strata profile (with BF16 CPU vision)
│   ├── omarchy-local-ai-recipe.json   # Omarchy Local AI recipe entry (128K + Vision + Prometheus)
│   ├── benchmark-config.json          # bench.py harness config for best-strata-128k-p3
│   └── ceiling.json                   # Measured hardware roofline input for ceiling.py
├── docs/images/                      # README illustrations and benchmark chart
├── docker/
│   ├── strata-base/
│   │   ├── Dockerfile                 # Base Strata container (Node 26 / Debian Trixie slim)
│   │   └── entrypoint.sh              # Container entrypoint
│   └── strata-local-ai/
│       ├── Dockerfile                 # Local AI compatibility image (vision + Prometheus patch)
│       └── patch_strata.py            # Prometheus metrics, /v1/messages guard & access-log patch
├── scripts/
│   ├── extract_ple_gguf.py            # Standalone PLE shard extractor
│   ├── run_gates_128k.py              # 128K multi-turn soak, tools, reasoning & speed gates
│   ├── bench.py                       # Engine-agnostic hill-climb harness (Sybil Solutions)
│   ├── ceiling.py                     # Theoretical roofline calculator (Sybil Solutions)
│   ├── queue.sh                       # Interleaved A/B experiment queue runner
│   ├── srv.sh                         # Clean process-tree start/stop helper
│   └── mem_tree.sh                    # Combined Host VmRSS + NVIDIA GPU VRAM probe
├── benchmarks/
│   ├── THEORY.md                      # Measured hardware inventory & theoretical ceilings
│   ├── EXPERIMENT_LOG.md              # Complete 3-phase optimization log (Waves 1–7, S1–S4, A–L)
│   ├── gates-phase2-128k.json         # Phase 2 128K verification results
│   ├── gates-phase3-128k-live.json    # Phase 3 (Strata 0.1.77) live Docker 7/7 gate results
│   └── gates-strata-0.1.79-128k-live.json # Strata v0.2.30 (0.1.79) live Docker 7/7 gate results
└── systemd/
    └── strata-qwen4.service           # Example systemd user unit
```

---

## Credits & Acknowledgments

This setup is only possible because of an extraordinary stack of open-source engineering, model releases, quantization work, and academic research. Full credit goes to the creators and researchers below:

### Inference Engine & Desktop Platform
- **[Strata](https://github.com/Niko1221/Strata) by Niko Veit (`Niko1221`)** — The engine that made running a 35B MoE model at ~100 tok/s and 128K context on an 8 GB laptop GPU possible, including the adaptive GPU expert cache (`ADAPT_FETCH=2`), NVMe direct PLE streaming, `sm_89` kernels, rotated `q4_0` KV cache, DFlash2 CUDA kernels, and `strata-vision`.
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
