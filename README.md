# Qwen4-35B-A3B-Uncensored on an 8 GB RTX 4060

![Qwen4-35B-A3B on RTX 4060 8 GB with Strata v0.2.32 and DFlash2](docs/images/overview.svg)

**[Quick start](#quick-start)** · **[Benchmarks](#benchmarks)** · **[8 GB VRAM layout](#how-it-fits-in-8-gb-vram)** · **[128K verification](#128k-verification-77-gates)** · **[Configs](configs/)** · **[Raw gate data](benchmarks/gates-strata-0.1.81-128k-live.json)**

Run **Qwen4-35B-A3B-Uncensored** locally on an **8 GB laptop GPU** with **128K context, reasoning, OpenAI tool calling, and CPU vision** using [Strata `v0.2.32`](https://github.com/Niko1221/Strata) (`0.1.81` CUDA 13 engine + `0.1.82` control) and [Omarchy Local AI](https://github.com/omacom/omarchy-local-ai).

- **Speed:** `98.5 tok/s` live Docker c1 median · `111.3 tok/s` sustained 2K · `134.7 tok/s` reasoning · `2,203 tok/s` cold prefill
- **VRAM cache:** `2,207` GPU expert slots (**21.6%** of all 10,240 experts) → **86.7–90.6%** live GPU hit rate
- **Zero-OOM 128K:** Full 128K `q4_0` KV pre-allocated at startup → **0.0 MiB** VRAM growth across a 111.5K soak

| Milestone | Decode | Cold Prefill | Peak Memory |
|---|---:|---:|---:|
| `llama.cpp` baseline · 32K | `33.2 tok/s` | `559 tok/s` | `28.7 GiB` |
| Strata `0.1.77` · Phase 2 · 128K | `96.9 tok/s` | `1,879 tok/s` | `22.6 GiB` |
| Strata `0.1.79` (`v0.2.30`) · Live Docker | `111.4–119.4 tok/s` | `2,114 tok/s` | `25.3 GiB` |
| **Strata `0.1.81` (`v0.2.32`) · Live Docker** | **`98.5 c1` / `134.7 reason`** | **`2,203 tok/s`** | **`25.4 GiB`** |

![Live 128K multi-turn soak animation showing context filling to 111.5K while RTX 4060 VRAM stays flat at 7,489 MiB](docs/images/soak-128k-demo.gif)

<details>
<summary>Table of contents</summary>

- [Benchmarks](#benchmarks)
- [How It Fits in 8 GB VRAM](#how-it-fits-in-8-gb-vram)
- [128K Verification (7/7 Gates)](#128k-verification-77-gates)
- [What Worked — and What Didn't](#what-worked--and-what-didnt)
- [Configuration Reference](#configuration-reference)
- [Quick Start](#quick-start)
- [Measured Hardware](#measured-hardware)
- [Repository Layout](#repository-layout)
- [Credits & License](#credits--license)

</details>

---

## Benchmarks

![Single-user decode speed progression from llama.cpp to Strata 0.1.81](docs/images/decode.svg)

All runs used AC power (`performance` governor) and interleaved **Control → Candidate → Control** waves across **200+ runs** ([full experiment log](benchmarks/EXPERIMENT_LOG.md)).

### Live Production & Milestone Progression

| Configuration | Engine | Context | Decode | Cold Prefill | Memory |
|---|---|---:|---:|---:|---:|
| Baseline (`-fit on`, `AD-IQ4_XS`) | `llama.cpp` | 32K | `33.2 tok/s` | `559 tok/s` | `28.7 GiB` |
| Tuned (`MTP n_max=1`, `AD-IQ4_XS`) | `llama.cpp` | 32K | `40.4 tok/s` | `526 tok/s` | `30.9 GiB` |
| Phase 1 (`MTP spec 4`, `AD-IQ4_XS`) | Strata `0.1.77` | 32K | `75.7 tok/s` | `2,042 tok/s` | `26.9 GiB` |
| Phase 2 (`DFlash2`, `IQ3_S-RCO`) | Strata `0.1.77` | **128K** | `96.9 tok/s` | `1,879 tok/s` | `22.6 GiB` |
| Phase 3 Live Docker (`live-docker-p3`) | Strata `0.1.77` | **128K** | `81.8 tok/s` | `1,837 tok/s` | `24.8 GiB` |
| `v0.2.30` Live Docker (2K gate) | Strata `0.1.79` | **128K** | `111.4 / 119.4` | `2,114 tok/s` | `25.3 GiB` |
| **`v0.2.32` Live Docker (`live-docker-0181`)** | **Strata `0.1.81`** | **128K** | **`98.5 c1` / `134.7 reason`** | **`2,203 tok/s`** | **`25.4 GiB`** |

### Apples-to-Apples `0.1.79` vs `0.1.81` (`v0.2.32`)

| Comparison | Metric | `0.1.79` (`v0.2.30`) | **`0.1.81` (`v0.2.32`)** | Delta |
|---|---|---:|---:|---:|
| **Host 3×3 H2H** (Wave R, 15s cooldown) | c1 Decode (median / peak) | `81.63 / 81.92 tok/s` | **`84.34 / 87.91 tok/s`** | **+3.3% / +7.3%** |
| **Host 3×3 H2H** | Short TTFT / Startup | `218.1 ms` / `12.0 s` | **`199.2 ms` / `11.0 s`** | **-8.7% / -8.3%** |
| **Host 3×3 H2H** | GPU Expert Cache Slots | `1,744` (`86.9%` max hit) | **`2,209` (`90.6%` max hit)** | **+465 (+26.7%)** |
| **Live Docker `bench.py`** | c1 Decode (`live-docker`) | `81.77 tok/s` (`0.1.77`) | **`98.50 tok/s`** (code `123.5`) | **+20.5%** |
| **Live Docker `bench.py`** | 4K / 16K Cold Prefill | `1,683 / 1,837 tok/s` | **`1,999 / 2,203 tok/s`** | **+18.8% / +19.9%** |
| **Live Docker Gates** | 57K / 111.5K Cold Prefill | `2,114 / 2,050 tok/s` | **`2,197 / 2,078 tok/s`** | **+4.0% / +1.4%** |

<details>
<summary>Measurement notes & harness details</summary>

- **Harnesses are kept separate:** `bench.py` reports 6-prompt medians (thinking OFF, `T=0.6`, 512 tokens/prompt); `run_gates_128k.py` reports sustained 2,048-token decode, reasoning (thinking ON), and 57K/111.5K cold prefill (`prompt_tokens ÷ TTFT`).
- **Real desktop conditions:** Live `v0.2.32` tests ran alongside Superwhisper (`871 MiB` VRAM used). On a clean GPU without Superwhisper, `0.1.81` gains ~700 additional GPU expert slots on top of `2,207`.
- **Gate 6 thermal note:** Sustained 2K decode (`102.7 OFF / 111.3 ON`, `86.7–88.9%` GPU hit) runs immediately after the 82.6°C 111.5K soak.

</details>

---

## How It Fits in 8 GB VRAM

`Qwen4-35B-A3B` is a 40-layer hybrid MoE (**30 GDN + 10 full-attention layers**, **256 experts, top-8 active**) with an **11.5 GB PLE table**. Strata splits it across three tiers by access frequency:

![Where the model lives across RTX 4060 VRAM, 32 GB DDR5 RAM, and NVMe SSD](docs/images/placement.svg)

### Inside the 8 GB VRAM Budget

`IQ3_S-RCO` + DFlash2 `selq4` + `STRATA_NATIVE_DENSE_ARENA=1` + `STRATA_ROPE_TABLE_SKIP=1` reclaim ~575 MiB of VRAM waste, expanding the GPU expert cache **3.3×** (`666 → 2,207` slots = **21.6%** of all experts).

![RTX 4060 8 GB VRAM budget showing 1.27 GiB dense arena slab, 2.63 GiB expert cache, static 128K KV, and 370 MiB free](docs/images/vram-budget.svg)

### Decode Step Flow

![How one decode step flows across DFlash2 drafting, GPU expert cache hits, Ryzen 7 AVX-512 misses, NVMe PLE streaming, and CPU vision](docs/images/inference-flow.svg)

<details>
<summary>Full tier-by-tier memory inventory</summary>

| Tier | Component | Size | Format | Role |
|---|---|---:|---|---|
| **RTX 4060 VRAM** (`7,489 MiB` used, `370 MiB` free) | Dense weights (`STRATA_NATIVE_DENSE_ARENA=1`) | `1.27 GiB` | Q4_K–BF16 | 490 matrices in 1 contiguous slab (`-543 MiB` waste) |
| **RTX 4060 VRAM** | LM head (`output.weight`) | `0.39 GiB` | `Q6_K` | 100% GPU resident |
| **RTX 4060 VRAM** | Static 128K KV cache (10 layers) | `0.75 GiB` | `q4_0` | Pre-allocated at startup (**0.0 MiB** growth) |
| **RTX 4060 VRAM** | DFlash2 `selq4` + EN draft vocab | `0.35 GiB` | `Q4_0` | Drafts up to 5 tokens/pass (`STRATA_DF2_KV_FUSE=1`) |
| **RTX 4060 VRAM** | Adaptive GPU Expert Cache (`2,207` slots) | `2.63 GiB` | `IQ3_S` / `IQ2` | `ADAPT_FETCH=2` → **86.7–90.6%** hit rate |
| **RTX 4060 VRAM** | CUDA graphs (`T=1..7, 16`) + scratch | `~1.92 GiB` | Runtime | Eliminates kernel launch overhead |
| **DDR5 RAM** (`18.04 GiB` RSS) | Remaining experts (~78%) + caches + vision | `~14–18 GiB` | Pinned / mmap | 8C Zen 4 AVX-512 misses + CPU vision (`0 MiB` VRAM) |
| **NVMe SSD** | PLE n-gram table (`ple-IQ4_NL.gguf`) | `10.73 GiB` | `IQ4_NL` | Streamed on demand via Direct I/O |

</details>

---

## 128K Verification (7/7 Gates)

![128K production verification scorecard showing all 7 gates passing and 261x faster warm multi-turn TTFT](docs/images/gates-128k.svg)

Verified live on `local/strata-q4-lite:0.1.81-localai` ([raw JSON](benchmarks/gates-strata-0.1.81-128k-live.json)).

| Gate | Test | Status | Key Result (`Strata 0.1.81 / v0.2.32`) |
|---|---|---:|---|
| **1** | Model load & `/v1/models` | **PASS** | **`2,207` GPU expert slots** (`21.6%`), `370 MiB` free VRAM |
| **2** | Basic chat (`T=0.0`) | **PASS** | `0.282–0.350 s` TTFT, exact stop |
| **3** | Reasoning (Thinking ON) | **PASS** | **`134.67 tok/s`**, valid trace + exact answer (`410`) |
| **4** | OpenAI tool round-trip | **PASS** | Exact tool schema + `XK94-BOMBAY-77` echo |
| **5a** | 57K needle (`56,944` tok) | **PASS** | **3/3 exact**, **`2,197.4 tok/s`** prefill, **`104.07 tok/s`** decode |
| **5b** | 111.5K multi-turn soak | **PASS** | **3/3 exact**, **`2,078.4 tok/s`** prefill, **`0.205 s` T2 TTFT** (`261×`), **`0.0 MiB` growth** |
| **6** | Sustained 2,048-tok decode | **PASS** | `102.69 tok/s` (OFF) · `111.29 tok/s` (ON) · **`86.7–88.9%`** GPU hit |
| **7** | CPU Vision (`mmproj-BF16`) | **PASS** | Exact caption in **`0.60 s`**, **`0 MiB` VRAM** |

---

## What Worked — and What Didn't

> [!TIP]
> **Top wins (up to 4× over `llama.cpp`):**
> - **Strata + NVMe direct PLE:** `38.6 → 64.0 tok/s`, `3.4×` prefill, `-2.9 GiB` RAM.
> - **`IQ3_S-RCO` + DFlash2 `selq4` + static 128K `q4_0` KV:** `72 → 96.9+ tok/s`, zero mid-turn OOM.
> - **English draft sub-vocab (`draft_vocab_en.bin`):** `+11.5%` lossless decode speedup.
> - **Phase 4 (`v0.2.32`) Dense Arena + RoPE Skip:** Reclaimed `~575 MiB` VRAM → **`+465` GPU expert slots** (`1,744 → 2,209`), lifting hit rates past **90%**.
> - **Phase 4 (`v0.2.32`) kernel fuses:** `STRATA_HC_SOA128=1`, `STRATA_PF_R16=1`, `STRATA_DF2_KV_FUSE=1`, `STRATA_QSA_SPLIT_FUSE_Q8=1`, `STRATA_ROUTER_FUSED=1`.

> [!WARNING]
> **Tested dead ends (skip these):**
> - **`-t 16` on 8C Zen 4:** `-22%` DDR5 bandwidth and `-39%` verify speed from SMT contention (use `8`).
> - **`--kv-grow` + `--kv int8` at 128K:** Mid-turn OOM on 8 GB VRAM (use static `--kv q4_0`).
> - **`--kv-resident 20480`:** `-62%` prefill drop (`2,014 → 750 tok/s`).
> - **`--short-read 0`:** `+75%` worse short TTFT (`223 → 383 ms`).
> - **`STRATA_ARENA_THP=1`:** `4×` slower startup (`14 s → 56 s`).
> - **`STRATA_GDN_TC_ANY_SMS=1` / `STRATA_DF2_OVERLAP_CTX=1` / `STRATA_IQ3_SH9=1`:** Regressed or inside noise on RTX 4060.

---

## Configuration Reference

Canonical files: [`strata-profile.host.json`](configs/strata-profile.host.json) · [`strata-profile.container.json`](configs/strata-profile.container.json) · [`omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json)

<details>
<summary>Engine flags (A/B verified)</summary>

| Flag | Value | Why It Won |
|---|---|---|
| `--native` / `--native-dense-gguf` | `trunk40-IQ3_S-RCO.gguf` | 16.1 GB trunk (1.28 MB/expert avg) doubles GPU cache density |
| `--ple-gguf` | `ple-IQ4_NL.gguf` | Standalone 11.5 GB PLE streamed lazily from NVMe |
| `--expert-profile` / `--expert-cache` | `expert-profile-40x256.bin` / `auto` | Pre-seeds hot experts; auto-sizes to `2,207` slots |
| `--vram-reserve-mib` | `256` | Safe with static KV; frees +205 slots with 370 MiB headroom |
| `--kv` / `--max-context` | `q4_0` / `131072` | Static 128K KV (no `--kv-grow`) → 0.0 MiB growth, 3/3 needles |
| `--prefill` | `4096` | +10–11% cold prefill (up to `2,203 tok/s`) |
| `--draft` / `--draft-model` | `dflash2` / `...dflash2.q4_0-selq4.pack` | 357 MiB VRAM (vs MTP 702 MiB); +5–20 tok/s |
| `--draft-tap` / `--draft-fallback` | `block-input` / `none` | RadixArk convention; predictable VRAM |
| `--mtp-draft-vocab` | `draft_vocab_en.bin` | 40.5K EN/code draft head (+11.5% lossless) |
| `--spec` / `--draft-conf` | `5` / `0.5` | Optimal speculative window & confidence threshold |
| `--lookup-max-t` | `16` | Expands short-read CUDA graph width (-14.9% short TTFT) |
| `--prompt-cache` / `--conversation-cache-*` | `4` spread / `2` slots, `1536` MiB | Cuts warm 111.5K Turn-2 TTFT to `0.205 s` (`261×`) |
| `--vision` | enabled (CPU, 8 threads) | BF16 `strata-vision` at **0 MiB VRAM** (`0.60 s`) |

</details>

<details>
<summary>Environment variables (A/B verified)</summary>

| Variable | Value | Measured Effect |
|---|---|---|
| `STRATA_SM89_PERF` | `1` | Ada Lovelace (`sm_89`) fast path (Wave A) |
| `STRATA_ENGINE_NICE` | `0` | Keeps normal scheduling priority on Linux |
| `STRATA_PREFILL_CPU_SHARE` | `auto` | Restores hybrid CPU+GPU prefill (`2.5×`, Wave B) |
| `STRATA_PF_FUSE_INJECT` | `1` | Fused prefill hot-cache injection; 4/4 win (Wave I) |
| `STRATA_CPU_IQ_ALL_EXACT1` | `1` | AVX-512 exact-1-token CPU IQ dequant (Wave K) |
| `STRATA_NATIVE_DENSE_ARENA` | `1` | **1 contiguous dense slab (`-543 MiB` waste → +444 slots, Wave M)** |
| `STRATA_ROPE_TABLE_SKIP` | `1` | On-the-fly RoPE (`+32 MiB` → +26 slots, Waves M–N) |
| `STRATA_HC_SOA128` | `1` | In-place SoA128 HC repack, `+0 MiB` VRAM (Waves O–P) |
| `STRATA_PF_R16` | `1` | Zero-VRAM FP16 prefill residual (+2.5–3.7% prefill, Wave P) |
| `STRATA_DF2_KV_FUSE` | `1` | Fused DFlash2 KV kernel (Wave Q) |
| `STRATA_QSA_SPLIT_FUSE_Q8` | `1` | Fused Q8 QSA split attention; 4/4 win (Wave Q) |
| `STRATA_ROUTER_FUSED` | `1` | Fused MoE router; 3/3 win (Wave Q) |
| `STRATA_METRICS_FORMAT` | `prometheus` | Enables Local AI Prometheus scraping via [`patch_strata.py`](docker/strata-local-ai/patch_strata.py) |

</details>

---

## Quick Start

![4-step quick start pipeline](docs/images/setup-pipeline.svg)

### 1. Download Upstream Assets
- **Strata `v0.2.32`:** `strata-control 0.1.82` + `strata-q4-lite 0.1.81` CUDA 13 ([Releases](https://github.com/Niko1221/Strata/releases))
- **Model GGUF:** `Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf` ([aimlapi](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF))
- **DFlash2 drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) → pack with `tools/dflash2_pack.py --q4_0-selector`
- **Vision projector:** `mmproj-BF16.gguf` ([Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) → rename to `mmproj-Qwen4-35B-A3B-BF16.gguf`

### 2. Split Trunk & Extract Standalone PLE
Split `trunk40-IQ3_S-RCO.gguf` + `pack/` using Strata's `tools/qwen4_split_gguf.py` and `tools/iq_pack.py`, then extract PLE:

```bash
STRATA_CONTROL=/path/to/strata-control \
  python3 scripts/extract_ple_gguf.py \
    --gguf /path/to/Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf \
    --out /path/to/model/ple-IQ4_NL.gguf
```

### 3. Launch (Host or Docker / Omarchy Local AI)

**Option A — Host (`strata serve`):**
```bash
STRATA_SM89_PERF=1 STRATA_ENGINE_NICE=0 STRATA_PREFILL_CPU_SHARE=auto \
STRATA_PF_FUSE_INJECT=1 STRATA_CPU_IQ_ALL_EXACT1=1 STRATA_NATIVE_DENSE_ARENA=1 \
STRATA_ROPE_TABLE_SKIP=1 STRATA_HC_SOA128=1 STRATA_PF_R16=1 \
STRATA_DF2_KV_FUSE=1 STRATA_QSA_SPLIT_FUSE_Q8=1 STRATA_ROUTER_FUSED=1 \
  /path/to/strata-control/bin/strata serve \
    --config configs/strata-profile.host.json \
    --host 127.0.0.1 --port 11435 --offline
```

**Option B — Docker / Omarchy Local AI:**
Stage `control/` and `engine/` into `docker/strata-base/`, copy `strata-vision` into `docker/strata-local-ai/`, and build:
```bash
docker build -t local/strata-q4-lite:0.1.81 docker/strata-base/
docker build -t local/strata-q4-lite:0.1.81-localai docker/strata-local-ai/
```
Then merge [`configs/omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json) into `~/.local-ai/recipes.json` (setting `weights[0].path`) and start from Local AI. [`patch_strata.py`](docker/strata-local-ai/patch_strata.py) adds vLLM-compatible Prometheus metrics, `<1 ms` `/v1/messages` probe validation, and access logging.

### 4. Verify 7/7 128K Gates
```bash
python3 scripts/run_gates_128k.py http://127.0.0.1:18701 qwen4-35b-a3b-uncensored ./gates-result.json
```

---

## Measured Hardware

Microbenchmarked directly (not spec sheets — see [`benchmarks/THEORY.md`](benchmarks/THEORY.md)):

| Component | Hardware | Measured Result |
|---|---|---|
| **Host / OS** | ASUS TUF Gaming A15 (`FA507UV`), [Omarchy](https://github.com/omacom/omarchy) | AC power, `performance` governor |
| **CPU** | AMD Ryzen 7 8845HS (8C / 16T Zen 4, AVX-512) | **`52.33 GB/s`** DDR5 read @ 8T (`41.00 GB/s` @ 16T) |
| **RAM** | 32 GB DDR5 (`30.63 GiB` usable) | `18.04 GiB` container RSS under load |
| **GPU** | RTX 4060 Laptop GPU (`sm_89`, 8,188 MiB, 140 W) | **`234.4 GB/s`** VRAM · **`32.3 TFLOPS`** FP16 · **`12.2 GB/s`** PCIe |
| **CUDA / Engine** | NVIDIA `620.85.02`, CUDA `13.5` UMD | Strata `v0.2.32` (`0.1.81` CUDA 13 unified engine) |
| **NVMe SSD** | Micron 2400 1 TB PCIe Gen4 | `3.05 GB/s` seq read · ~55–61K PLE rows/s Direct I/O |

---

## Repository Layout

<details>
<summary>View full repository tree</summary>

```text
.
├── README.md                              # Visual overview, benchmarks, architecture & quick start
├── LICENSE                                # MIT License
├── configs/
│   ├── strata-profile.host.json           # Standalone host Strata profile
│   ├── strata-profile.container.json      # Containerized Strata profile (with BF16 CPU vision)
│   ├── omarchy-local-ai-recipe.json       # Omarchy Local AI recipe (Strata 0.1.81 + 128K + Vision)
│   ├── benchmark-config.json              # bench.py harness config (best-strata-128k-v0232)
│   └── ceiling.json                       # Hardware roofline input for ceiling.py
├── docs/images/                           # Hero banner, animated 128K soak GIF & architecture SVGs
├── docker/
│   ├── strata-base/                       # Base Strata container (Node 26 / Debian Trixie slim)
│   └── strata-local-ai/                   # Local AI compatibility image (vision + patch_strata.py)
├── scripts/                               # PLE extractor, 128K gates, bench.py, ceiling.py, queue.sh
├── benchmarks/
│   ├── THEORY.md                          # Measured hardware inventory & theoretical ceilings
│   ├── EXPERIMENT_LOG.md                  # Full hill-climb log (Waves 1–7, S1–S4, A–R)
│   ├── gates-phase2-128k.json             # Phase 2 128K gates
│   ├── gates-phase3-128k-live.json        # Phase 3 (0.1.77) live Docker gates
│   ├── gates-strata-0.1.79-128k-live.json # Strata v0.2.30 (0.1.79) live Docker gates
│   └── gates-strata-0.1.81-128k-live.json # Strata v0.2.32 (0.1.81) live Docker gates
└── systemd/
    └── strata-qwen4.service               # Example systemd user unit
```

</details>

---

## Credits & License

- **Engines & Platform:** [Strata](https://github.com/Niko1221/Strata) (`Niko1221`) · [Omarchy](https://github.com/omacom/omarchy) & [Omarchy Local AI](https://github.com/omacom/omarchy-local-ai) (`omacom`, `0xSero` / [`local-ai-registry`](https://huggingface.co/datasets/0xSero/local-ai-registry)) · [llama.cpp](https://github.com/ggml-org/llama.cpp) (`ggml-org`)
- **Weights & Research:** Qwen Team · [AtomicChat](https://huggingface.co/AtomicChat) · [aimlapi](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (GSQ-RCO, [arXiv:2605.00649](https://arxiv.org/abs/2605.00649)) · [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (DFlash, [arXiv:2602.06036](https://arxiv.org/abs/2602.06036)) · [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · QuaRot ([arXiv:2404.00456](https://arxiv.org/abs/2404.00456)) · TurboQuant ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874))
- **Benchmarking:** [Sybil Solutions (`inference-optimisation-skill`)](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT)

Configs, patches, and docs are released under the **MIT License** ([`LICENSE`](LICENSE)). Upstream model weights and Strata binaries remain under their respective licenses.
