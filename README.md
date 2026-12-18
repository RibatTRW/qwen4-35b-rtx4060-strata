# Qwen4-35B-A3B-Uncensored on an 8 GB RTX 4060

![Qwen4-35B-A3B on RTX 4060 8 GB with Strata v0.2.34 and DFlash2](docs/images/overview.svg)

**[Quick start](#quick-start)** · **[Benchmarks](#benchmarks)** · **[8 GB VRAM layout](#how-it-fits-in-8-gb-vram)** · **[128K verification](#128k-verification-88-gates)** · **[DeepSeek Harness](#deepseek-harness-dsh--compaction)** · **[Configs](configs/)** · **[Raw gate data](benchmarks/gates-strata-0.1.84-128k-live.json)**

Run **Qwen4-35B-A3B-Uncensored** locally on an **8 GB laptop GPU** with **128K context, 4-tier reasoning, OpenAI tool calling, CPU vision, and DeepSeek Harness (`dsh`) + compaction** using [Strata `v0.2.34`](https://github.com/Niko1221/Strata) (`0.1.84` CUDA 13 unified engine + `0.1.84` control) and [Omarchy Local AI](https://github.com/omacom/omarchy-local-ai).

- **Speed:** `89.1 tok/s` host H2H `c1` (`91.0` peak) · `105.4–110.4 tok/s` sustained 2K · `121.5 tok/s` reasoning · `2,061 tok/s` 57K cold prefill
- **VRAM cache:** `2,286` GPU expert slots (**22.3%** of all 10,240 experts) → **87.3–90.7%** GPU hit rate
- **Zero-OOM 128K:** Full 128K `q4_0` KV pre-allocated at startup → **0.0 MiB** VRAM growth across a 111.5K soak (`0.203 s` warm Turn-2, **`283×`** faster)
- **Agent-ready:** Verified end-to-end with **DeepSeek Harness (`dsh`)** (`off`/`low`/`high`/`xhigh` reasoning, tool round-trips, CPU vision, and **`98.4%`** cache-hit local compaction)

| Milestone | Decode | Cold Prefill | Peak Memory |
|---|---:|---:|---:|
| `llama.cpp` baseline · 32K | `33.2 tok/s` | `559 tok/s` | `28.7 GiB` |
| Strata `0.1.77` · Phase 2 · 128K | `96.9 tok/s` | `1,879 tok/s` | `22.6 GiB` |
| Strata `0.1.81` (`v0.2.32`) · Live Docker | `98.5 c1` / `134.7 reason` | `2,203 tok/s` | `25.4 GiB` |
| **Strata `0.1.84` (`v0.2.34`) · Live Docker** | **`105.4–110.4 2K` / `121.5 reason`** | **`2,061 tok/s`** | **`25.2 GiB`** |

![Live 128K multi-turn soak animation showing context filling to 111.5K and all 8 gates passing while RTX 4060 VRAM stays flat at 7,489 MiB](docs/images/soak-128k-demo.gif)

<details>
<summary>Table of contents</summary>

- [Benchmarks](#benchmarks)
- [How It Fits in 8 GB VRAM](#how-it-fits-in-8-gb-vram)
- [128K Verification (8/8 Gates)](#128k-verification-88-gates)
- [DeepSeek Harness (`dsh`) & Compaction](#deepseek-harness-dsh--compaction)
- [What Worked — and What Didn't](#what-worked--and-what-didnt)
- [Configuration Reference](#configuration-reference)
- [Quick Start](#quick-start)
- [Measured Hardware](#measured-hardware)
- [Repository Layout](#repository-layout)
- [Credits & License](#credits--license)

</details>

---

## Benchmarks

![Single-user decode speed progression from llama.cpp to Strata 0.1.84](docs/images/decode.svg)

All experiments used AC power (`performance` governor) and interleaved **Control → Candidate → Control** waves across **220+ runs** following [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) ([full experiment log](benchmarks/EXPERIMENT_LOG.md)).

### Live Production & Milestone Progression

| Configuration | Engine | Context | Decode | Cold Prefill | Memory |
|---|---|---:|---:|---:|---:|
| Baseline (`-fit on`, `AD-IQ4_XS`) | `llama.cpp` | 32K | `33.2 tok/s` | `559 tok/s` | `28.7 GiB` |
| Tuned (`MTP n_max=1`, `AD-IQ4_XS`) | `llama.cpp` | 32K | `40.4 tok/s` | `526 tok/s` | `30.9 GiB` |
| Phase 1 (`MTP spec 4`, `AD-IQ4_XS`) | Strata `0.1.77` | 32K | `75.7 tok/s` | `2,042 tok/s` | `26.9 GiB` |
| Phase 2 (`DFlash2`, `IQ3_S-RCO`) | Strata `0.1.77` | **128K** | `96.9 tok/s` | `1,879 tok/s` | `22.6 GiB` |
| Phase 3 Live Docker (`live-docker-p3`) | Strata `0.1.77` | **128K** | `81.8 tok/s` | `1,837 tok/s` | `24.8 GiB` |
| `v0.2.30` Live Docker (2K gate) | Strata `0.1.79` | **128K** | `111.4 / 119.4` | `2,114 tok/s` | `25.3 GiB` |
| `v0.2.32` Live Docker (`live-docker-0181`) | Strata `0.1.81` | **128K** | `98.5 c1` / `134.7 reason` | `2,203 tok/s` | `25.4 GiB` |
| **`v0.2.34` Live Docker (`live-docker-0184`)** | **Strata `0.1.84`** | **128K** | **`105.4–110.4 2K` / `121.5 reason`** | **`2,061 tok/s`** | **`25.2 GiB`** |

### Apples-to-Apples `0.1.81` (`v0.2.32`) vs `0.1.84` (`v0.2.34`)

| Comparison | Metric | `0.1.81` (`v0.2.32`) | **`0.1.84` (`v0.2.34`)** | Delta |
|---|---|---:|---:|---:|
| **Host 3×3 H2H** (Wave V, 15s cooldown) | c1 Decode (mean / peak) | `89.57 / 90.97 tok/s` | **`89.14 / 90.96 tok/s`** | **Parity (`-0.5%`)** |
| **Host 3×3 H2H** | 16K Cold Prefill / Startup | `1,801.6 tok/s` / `12.3 s` | **`1,802.4 tok/s` / `12.0 s`** | **Parity / `-2.7%`** |
| **Host 3×3 H2H** | Peak GPU Expert Cache Hit | `89.6%` (`2,292` slots) | **`90.7%` (`2,287` slots)** | **`+1.1 pp`** |
| **Live Docker Gates** | Sustained 2K (OFF / ON) | `102.7 / 111.3 tok/s` | **`105.4 / 110.4 tok/s`** | **`+2.7%` / `-0.8%`** |
| **Live Docker Gates** | 111.5K Warm Turn-2 TTFT | `0.205 s` (`261×`) | **`0.203 s` (`283×`)** | **`-1.0%`** |
| **Live Docker Container** | Resident RAM / GPU Slots | `18.04 GiB` / `2,207` | **`17.92 GiB` / `2,286`** | **`-0.12 GiB` / `+79`** |

<details>
<summary>Measurement notes & why v0.2.34 matters on RTX 4060</summary>

- **Harnesses are kept separate:** `bench.py` reports 6-prompt medians (thinking OFF, `T=0.6`, 512 tokens/prompt); `run_gates_128k.py` reports sustained 2,048-token decode, reasoning (thinking ON), and 57K/111.5K cold prefill (`prompt_tokens ÷ TTFT`).
- **Desktop thermal & CPU context:** Live `v0.2.34` gates ran immediately after 30 minutes of Waves S–V (85.8°C GPU) with Superwhisper (`787 MiB` VRAM) and desktop browser tabs active. Under identical interleaved conditions (Wave V 3×3 H2H), `0.1.84` matches `0.1.81` speed within ±0.5% while raising peak GPU cache hit rate to **90.7%**.
- **Upstream `v0.2.33–v0.2.34` stability wins:** Fixes `#9596` (Monitor totals & conversation cache visibility for native GGUF), `#9618` (`/compact` long-context timeout), `#9638` (learned expert profile reuse), `#9812` (>64 tool-image re-encoding stall), `#9850`/`#9995` (clean Linux shutdown), and `#9967`/`#9830` (custom GGUF context changes).

</details>

---

## How It Fits in 8 GB VRAM

`Qwen4-35B-A3B` is a 40-layer hybrid MoE (**30 GDN + 10 full-attention layers**, **256 experts, top-8 active**) with an **11.5 GB PLE table**. Strata splits it across three tiers by access frequency:

![Where the model lives across RTX 4060 VRAM, 32 GB DDR5 RAM, and NVMe SSD](docs/images/placement.svg)

### Inside the 8 GB VRAM Budget

`IQ3_S-RCO` + DFlash2 `selq4` + `STRATA_NATIVE_DENSE_ARENA=1` + `STRATA_ROPE_TABLE_SKIP=1` reclaim ~575 MiB of VRAM waste, expanding the GPU expert cache **3.4×** (`666 → 2,286` slots = **22.3%** of all experts).

![RTX 4060 8 GB VRAM budget showing 1.27 GiB dense arena slab, 2.73 GiB expert cache, static 128K KV, and 369 MiB free](docs/images/vram-budget.svg)

### Decode Step Flow

![How one decode step flows across DFlash2 drafting, GPU expert cache hits, Ryzen 7 AVX-512 misses, NVMe PLE streaming, and CPU vision](docs/images/inference-flow.svg)

<details>
<summary>Full tier-by-tier memory inventory</summary>

| Tier | Component | Size | Format | Role |
|---|---|---:|---|---|
| **RTX 4060 VRAM** (`7,489 MiB` used, `369 MiB` free) | Dense weights (`STRATA_NATIVE_DENSE_ARENA=1`) | `1.27 GiB` | Q4_K–BF16 | 490 matrices in 1 contiguous slab (`-543 MiB` waste) |
| **RTX 4060 VRAM** | LM head (`output.weight`) | `0.39 GiB` | `Q6_K` | 100% GPU resident |
| **RTX 4060 VRAM** | Static 128K KV cache (10 layers) | `0.75 GiB` | `q4_0` | Pre-allocated at startup (**0.0 MiB** growth) |
| **RTX 4060 VRAM** | DFlash2 `selq4` + EN draft vocab | `0.35 GiB` | `Q4_0` | Drafts up to 5 tokens/pass (`STRATA_DF2_KV_FUSE=1`) |
| **RTX 4060 VRAM** | Adaptive GPU Expert Cache (`2,286` slots) | `2.73 GiB` | `IQ3_S` / `IQ2` | `ADAPT_FETCH=2` → **87.3–90.7%** hit rate |
| **RTX 4060 VRAM** | CUDA graphs (`T=1..7, 16`) + scratch | `~1.82 GiB` | Runtime | Eliminates kernel launch overhead |
| **DDR5 RAM** (`17.92 GiB` RSS) | Remaining experts (~78%) + caches + vision | `~14–18 GiB` | Pinned / mmap | 8C Zen 4 AVX-512 misses + CPU vision (`0 MiB` VRAM) |
| **NVMe SSD** | PLE n-gram table (`ple-IQ4_NL.gguf`) | `10.73 GiB` | `IQ4_NL` | Streamed on demand via Direct I/O |

</details>

---

## 128K Verification (8/8 Gates)

![128K production verification scorecard showing all 8 gates passing and 283x faster warm multi-turn TTFT](docs/images/gates-128k.svg)

Verified live on `local/strata-q4-lite:0.1.84-localai` ([raw JSON](benchmarks/gates-strata-0.1.84-128k-live.json)).

| Gate | Test | Status | Key Result (`Strata 0.1.84 / v0.2.34`) |
|---|---|---:|---|
| **1** | Model load & `/v1/models` | **PASS** | **`2,286` GPU expert slots** (`22.3%`), `369 MiB` free VRAM (`16.0 s` ready) |
| **2** | Basic chat (`T=0.0`) | **PASS** | `0.293 s` TTFT, exact stop |
| **3** | Reasoning (Thinking ON) | **PASS** | **`121.50 tok/s`**, valid trace + exact answer (`410`) |
| **4** | OpenAI tool round-trip | **PASS** | Exact tool schema + `XK94-BOMBAY-77` echo |
| **5a** | 57K needle (`56,944` tok) | **PASS** | **3/3 exact**, **`2,060.9 tok/s`** prefill, **`100.98 tok/s`** decode |
| **5b** | 111.5K multi-turn soak | **PASS** | **3/3 exact**, **`1,939.8 tok/s`** prefill, **`0.203 s` T2 TTFT** (`283×`), **`0.0 MiB` growth** |
| **6** | Sustained 2,048-tok decode | **PASS** | **`105.43 tok/s`** (OFF) · **`110.41 tok/s`** (ON) · **`87.3–89.3%`** live GPU hit |
| **7** | CPU Vision (`mmproj-BF16`) | **PASS** | Exact caption in **`0.64 s`**, **`0 MiB` VRAM**, **`17.92 GiB`** container RAM |
| **8** | DeepSeek Harness + Compaction | **PASS** | **4/4** efforts (`off`–`xhigh`), **`98.4%`** cache hit, `0` tool leaks, unit test PASS |

---

## DeepSeek Harness (`dsh`) & Compaction

![DeepSeek Harness (dsh), compaction middleware, Omarchy Local AI, and Strata v0.2.34 stack](docs/images/dsh-stack.svg)

This recipe is verified end-to-end with **Omarchy Local AI** and **DeepSeek Harness (`dsh`)** on `http://127.0.0.1:18701/v1`:

- **4-tier reasoning control:** `reasoning_effort` (`off`, `low`, `high`, `xhigh`) passes cleanly over `openai-completions` SSE with `stream_options.include_usage: true` (`off` emits `0` reasoning tokens; `low`/`high`/`xhigh` stream `reasoning_content` + accurate `reasoning_tokens`).
- **Context compaction (`@deepseek-ai/dsh-compaction-basic` + `local-compaction.mjs`):** Omits `maxTokens` on the provider model entry so `dsh-llm-pi-ai` doesn't reserve the entire 128K window for output, compacts at `thresholdRatio: 0.6` (`~78K` tokens, `16,384` headroom), strips `tools`, drops effort to `low`, and caps checkpoints at `<1,500` words. Live checkpoint verification completed with `finish=stop`, `471` words, `0` tool calls, and **`249/253` (`98.4%`)** prompt cache reuse.
- **Local AI telemetry & probe guard:** [`patch_strata.py`](docker/strata-local-ai/patch_strata.py) patches Control `0.1.84` for vLLM-compatible Prometheus `/metrics` (`171` lines, monotonic `vllm:generation_tokens_total`), uvicorn-style access logs, and `1.05 ms` HTTP 400 rejection of empty `/v1/messages` probes.

---

## What Worked — and What Didn't

> [!TIP]
> **Top wins (up to 3.7–4× over `llama.cpp`):**
> - **Strata + NVMe direct PLE:** `38.6 → 64.0 tok/s`, `3.4×` prefill, `-2.9 GiB` RAM.
> - **`IQ3_S-RCO` + DFlash2 `selq4` + static 128K `q4_0` KV:** `72 → 96.9+ tok/s`, zero mid-turn OOM.
> - **English draft sub-vocab (`draft_vocab_en.bin`):** `+11.5%` lossless decode speedup.
> - **Dense Arena + RoPE Skip (`STRATA_NATIVE_DENSE_ARENA=1`, `STRATA_ROPE_TABLE_SKIP=1`):** Reclaimed `~575 MiB` VRAM → **`2,286` GPU expert slots** (`22.3%`), lifting hit rates to **90.7%**.
> - **Kernel fuses (`STRATA_HC_SOA128`, `STRATA_PF_R16`, `STRATA_DF2_KV_FUSE`, `STRATA_QSA_SPLIT_FUSE_Q8`, `STRATA_ROUTER_FUSED`):** Compounded decode & prefill gains across Waves O–Q and retained cleanly on `v0.2.34`.

> [!WARNING]
> **Tested dead ends (skip these on RTX 4060 8 GB):**
> - **`-t 16` on 8C Zen 4:** `-22%` DDR5 bandwidth and `-39%` verify speed from SMT contention (use `8`).
> - **`--kv-grow` + `--kv int8` at 128K:** Mid-turn OOM on 8 GB VRAM (use static `--kv q4_0`).
> - **`--kv-resident 20480` / `--short-read 0` / `STRATA_ARENA_THP=1`:** `-62%` prefill, `+75%` short TTFT, `4×` slower startup.
> - **Phase 5 (`v0.2.34`) KQP switches on RTX 4060 Laptop:**
>   - `STRATA_KQP_SPILL=1`: `-5.4%` decode (`85.4 tok/s`) & `+8.4%` TTFT (static hot-set pinning + foresight swap beat by `ADAPT_FETCH=2`).
>   - `STRATA_KQP_CUDA=1`: Refused by engine hardware gate (`24 SMs < 28 SM` minimum).
>   - `STRATA_KQP_PARALLEL=1`: `+11.7%` worse short TTFT (`218.7 ms`) for single-user serving.
>   - `STRATA_KQP_CUDA_FAST=1`: Targets `Q2_K`/`Q3_K` K-quants; no gain on `IQ3_S` i-quants.
>   - `qwen4_strp_ranks.bin` (calibrated profile): Improves cold first-prompt hit rate (`59% → 68%`), but `ADAPT_FETCH=2` already converges to ~90% steady state.
>   - `--prefill 6144` (re-tested at `2,287` slots): Failed 2× Wave U repeat on 4K prefill while borrowing 80% of expert slots (keep `--prefill 4096`).

---

## Configuration Reference

Canonical files: [`strata-profile.host.json`](configs/strata-profile.host.json) · [`strata-profile.container.json`](configs/strata-profile.container.json) · [`omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json)

<details>
<summary>Engine flags (A/B verified)</summary>

| Flag | Value | Why It Won |
|---|---|---|
| `--native` / `--native-dense-gguf` | `trunk40-IQ3_S-RCO.gguf` | 16.1 GB trunk (1.28 MB/expert avg) doubles GPU cache density |
| `--ple-gguf` | `ple-IQ4_NL.gguf` | Standalone 11.5 GB PLE streamed lazily from NVMe |
| `--expert-profile` / `--expert-cache` | `expert-profile-40x256.bin` / `auto` | Auto-sizes to `2,286` GPU slots (`22.3%`) with `ADAPT_FETCH=2` |
| `--vram-reserve-mib` | `256` | Safe with static KV; frees +205 slots with `369 MiB` headroom |
| `--kv` / `--max-context` | `q4_0` / `131072` | Static 128K KV (no `--kv-grow`) → `0.0 MiB` growth, 6/6 needles |
| `--prefill` | `4096` | Best balance across 4K–111.5K prefill (beats `6144` in Wave U repeat) |
| `--draft` / `--draft-model` | `dflash2` / `...dflash2.q4_0-selq4.pack` | `357 MiB` VRAM (vs MTP `702 MiB`); `+5–20 tok/s` |
| `--draft-tap` / `--draft-fallback` | `block-input` / `none` | RadixArk convention; predictable VRAM |
| `--mtp-draft-vocab` | `draft_vocab_en.bin` | 40.5K EN/code draft head (`+11.5%` lossless) |
| `--spec` / `--draft-conf` | `5` / `0.5` | Optimal speculative window & confidence threshold |
| `--lookup-max-t` | `16` | Expands short-read CUDA graph width (`-14.9%` short TTFT) |
| `--prompt-cache` / `--conversation-cache-*` | `4` spread / `2` slots, `1536` MiB | Cuts warm 111.5K Turn-2 TTFT to `0.203 s` (`283×`) |
| `--vision` | enabled (CPU, 8 threads) | BF16 `strata-vision` at **0 MiB VRAM** (`0.64 s`) |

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
| `STRATA_PF_R16` | `1` | Zero-VRAM FP16 prefill residual (`+2.5–3.7%` prefill, Wave P) |
| `STRATA_DF2_KV_FUSE` | `1` | Fused DFlash2 KV kernel (Wave Q) |
| `STRATA_QSA_SPLIT_FUSE_Q8` | `1` | Fused Q8 QSA split attention; 4/4 win (Wave Q) |
| `STRATA_ROUTER_FUSED` | `1` | Fused MoE router; 3/3 win (Wave Q) |
| `STRATA_METRICS_FORMAT` | `prometheus` | Enables Local AI Prometheus scraping via [`patch_strata.py`](docker/strata-local-ai/patch_strata.py) |

</details>

---

## Quick Start

![4-step quick start pipeline](docs/images/setup-pipeline.svg)

### 1. Download Upstream Assets
- **Strata `v0.2.34`:** `strata-control 0.1.84` + `strata-q4-lite 0.1.84` CUDA 13 ([Releases](https://github.com/Niko1221/Strata/releases/tag/v0.2.34))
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

**Option B — Docker / Omarchy Local AI + DeepSeek Harness:**
Stage `control/` and `engine/` from the `v0.2.34` tarballs into `docker/strata-base/`, copy `strata-vision` into `docker/strata-local-ai/`, and build:
```bash
docker build -t local/strata-q4-lite:0.1.84 docker/strata-base/
docker build -t local/strata-q4-lite:0.1.84-localai docker/strata-local-ai/
```
Then merge [`configs/omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json) into `~/.local-ai/recipes.json` (setting `weights[0].path`) and start from Local AI. [`patch_strata.py`](docker/strata-local-ai/patch_strata.py) adds vLLM-compatible Prometheus metrics, `1.05 ms` `/v1/messages` probe validation, and access logging.

### 4. Verify 8/8 128K Gates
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
| **RAM** | 32 GB DDR5 (`30.63 GiB` usable) | **`17.92 GiB`** container RSS under load |
| **GPU** | RTX 4060 Laptop GPU (`sm_89`, 8,188 MiB, 24 SMs, 140 W) | **`234.4 GB/s`** VRAM · **`32.3 TFLOPS`** FP16 · **`13.4 GB/s`** PCIe |
| **CUDA / Engine** | NVIDIA `620.85.02`, CUDA `13.5` UMD | Strata `v0.2.34` (`0.1.84` CUDA 13 unified engine) |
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
│   ├── omarchy-local-ai-recipe.json       # Omarchy Local AI recipe (Strata 0.1.84 + 128K + Vision)
│   ├── benchmark-config.json              # bench.py harness config (best-strata-128k-v0234)
│   └── ceiling.json                       # Hardware roofline input for ceiling.py
├── docs/images/                           # Hero banner, animated 128K soak GIF, DSH & architecture SVGs
├── docker/
│   ├── strata-base/                       # Base Strata container (Node 26 / Debian Trixie slim)
│   └── strata-local-ai/                   # Local AI compatibility image (vision + patch_strata.py)
├── scripts/                               # PLE extractor, 128K gates, bench.py, ceiling.py, queue.sh
├── benchmarks/
│   ├── THEORY.md                          # Measured hardware inventory & theoretical ceilings
│   ├── EXPERIMENT_LOG.md                  # Full hill-climb log (Waves 1–7, S1–S4, A–V)
│   ├── gates-phase2-128k.json             # Phase 2 128K gates
│   ├── gates-phase3-128k-live.json        # Phase 3 (0.1.77) live Docker gates
│   ├── gates-strata-0.1.79-128k-live.json # Strata v0.2.30 (0.1.79) live Docker gates
│   ├── gates-strata-0.1.81-128k-live.json # Strata v0.2.32 (0.1.81) live Docker gates
│   └── gates-strata-0.1.84-128k-live.json # Strata v0.2.34 (0.1.84) live Docker + DSH gates
└── systemd/
    └── strata-qwen4.service               # Example systemd user unit (full v0.2.34 env flags)
```

</details>

---

## Credits & License

- **Engines & Platform:** [Strata](https://github.com/Niko1221/Strata) (`Niko1221`) · [Omarchy](https://github.com/omacom/omarchy) & [Omarchy Local AI](https://github.com/omacom/omarchy-local-ai) (`omacom`, `0xSero` / [`local-ai-registry`](https://huggingface.co/datasets/0xSero/local-ai-registry)) · [llama.cpp](https://github.com/ggml-org/llama.cpp) (`ggml-org`)
- **Weights & Research:** Qwen Team · [AtomicChat](https://huggingface.co/AtomicChat) · [aimlapi](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (GSQ-RCO, [arXiv:2605.00649](https://arxiv.org/abs/2605.00649)) · [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (DFlash, [arXiv:2602.06036](https://arxiv.org/abs/2602.06036)) · [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · QuaRot ([arXiv:2404.00456](https://arxiv.org/abs/2404.00456)) · TurboQuant ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874))
- **Benchmarking:** [Sybil Solutions (`inference-optimisation-skill`)](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT)

Configs, patches, and docs are released under the **MIT License** ([`LICENSE`](LICENSE)). Upstream model weights and Strata binaries remain under their respective licenses.
