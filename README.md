<div align="center">

<img src="docs/images/overview.svg" alt="Qwen4-35B-A3B on an 8 GB RTX 4060 with Strata v0.2.34 and DFlash2" width="100%"/>

<br/>

<p>
  <a href="https://github.com/Niko1221/Strata/releases/tag/v0.2.34"><img src="https://img.shields.io/badge/Strata-v0.2.34%20(0.1.84)-0d9488?style=flat-square&labelColor=0f172a" alt="Strata v0.2.34"/></a>
  <img src="https://img.shields.io/badge/GPU-RTX%204060%208%20GB-2563eb?style=flat-square&labelColor=0f172a" alt="RTX 4060 8 GB"/>
  <img src="https://img.shields.io/badge/Context-128K%20Zero--OOM-d97706?style=flat-square&labelColor=0f172a" alt="128K Zero-OOM"/>
  <a href="benchmarks/gates-strata-0.1.84-128k-live.json"><img src="https://img.shields.io/badge/Live%20Gates-8%2F8%20PASS-16a34a?style=flat-square&labelColor=0f172a" alt="8/8 Gates Pass"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-dc2626?style=flat-square&labelColor=0f172a" alt="MITNC-1.0 License"/></a>
</p>

<p>
  <a href="#quick-start"><strong>Quick Start</strong></a> &nbsp;·&nbsp;
  <a href="#how-it-fits-in-8-gb-vram"><strong>8 GB Architecture</strong></a> &nbsp;·&nbsp;
  <a href="#verified-at-128k-88-gates"><strong>8/8 Gates</strong></a> &nbsp;·&nbsp;
  <a href="#benchmarks"><strong>Benchmarks</strong></a> &nbsp;·&nbsp;
  <a href="#deepseek-harness-dsh--compaction"><strong>DeepSeek Harness</strong></a> &nbsp;·&nbsp;
  <a href="configs/"><strong>Configs</strong></a>
</p>

</div>

---

**Conventional wisdom says a 35B MoE model needs a 24 GB workstation GPU.**  
This production recipe runs **Qwen4-35B-A3B-Uncensored** on an **8 GB RTX 4060 laptop** at **105–121.5 tok/s** with a **128K zero-OOM context**, **CPU-only vision**, **OpenAI tool calling**, and **DeepSeek Harness (`dsh`) + compaction** — **3.7× faster than `llama.cpp`**, with **0.0 MiB** VRAM drift across 111.5K tokens.

| Capability | `llama.cpp` Out of the Box | **This Recipe (Strata `v0.2.34`)** | Gain |
|---|---:|---:|---:|
| **Decode Speed** | `33.2 tok/s` | **`105.4–110.4 tok/s`** (`121.5` reasoning) | **`3.3–3.7×` faster** |
| **Cold Prefill** | `559 tok/s` | **`2,061 tok/s`** (`57K` prompt) | **`3.7×` faster** |
| **Max Context** | `32K` (`28.7 GiB` peak) | **`128K` static `q4_0` KV (`25.2 GiB` peak)** | **`4×` context, zero OOM** |
| **111.5K Warm Turn-2** | Full re-prefill | **`203 ms`** (host conversation cache) | **`283×` faster** |
| **Vision & Agents** | VRAM-competing | **CPU BF16 vision (`0 MiB` VRAM) + `dsh` compaction** | **8/8 live gates PASS** |

<br/>

![Live 128K multi-turn soak replay showing context filling to 111.5K and all 8 gates passing while RTX 4060 VRAM stays flat at 7,489 MiB](docs/images/soak-128k-demo.gif)

---

## How It Fits in 8 GB VRAM

`Qwen4-35B-A3B` is a 40-layer hybrid MoE (**30 GDN + 10 full-attention layers**, **256 experts, top-8 active**) with an **11.5 GB per-layer embedding (PLE) table**. Rather than forcing everything into RAM or crashing at long context, [Strata `v0.2.34`](https://github.com/Niko1221/Strata) splits the model across three storage tiers by access frequency:

![Three-tier placement across RTX 4060 VRAM, 32 GB DDR5 RAM, and NVMe SSD](docs/images/placement.svg)

### Zero-Fragmentation 8 GB Packing

Combining `IQ3_S-RCO` weights, the `selq4` DFlash2 drafter, `STRATA_NATIVE_DENSE_ARENA=1`, and `STRATA_ROPE_TABLE_SKIP=1` reclaims **~575 MiB** of VRAM waste — expanding the adaptive GPU expert cache **3.4×** (`666 → 2,286` slots = **22.3%** of all 10,240 experts) while locking a full **128K `q4_0` KV cache** upfront so VRAM never grows mid-conversation.

![RTX 4060 8 GB VRAM memory map showing Dense Arena slab, 2.73 GiB expert cache, static 128K KV, and 369 MiB free headroom](docs/images/vram-budget.svg)

### Inside One Speculative Decode Step

![How one speculative decode step flows across DFlash2, GPU expert hits, Ryzen 7 AVX-512 misses, NVMe PLE streaming, and CPU vision](docs/images/inference-flow.svg)

<details>
<summary><strong>Full tier-by-tier memory inventory</strong></summary>

<br/>

| Tier | Component | Size | Format | Role |
|---|---|---:|---|---|
| **RTX 4060 VRAM** (`7,489 MiB` flat, `369 MiB` free) | Dense weights (`STRATA_NATIVE_DENSE_ARENA=1`) | `1.27 GiB` | Q4_K–BF16 | 490 matrices in 1 contiguous slab (`-543 MiB` waste) |
| **RTX 4060 VRAM** | LM head (`output.weight`) | `0.39 GiB` | `Q6_K` | 100% GPU resident + in-place `HC_SOA128` |
| **RTX 4060 VRAM** | Static 128K KV cache (10 attn layers) | `0.75 GiB` | `q4_0` | Pre-allocated at boot (**0.0 MiB** runtime growth) |
| **RTX 4060 VRAM** | DFlash2 `selq4` + 40.5K EN vocab | `0.35 GiB` | `Q4_0` | Drafts up to 5 tokens in `~1.66 ms` (`DF2_KV_FUSE=1`) |
| **RTX 4060 VRAM** | Adaptive GPU Expert Cache (`2,286` slots) | `2.73 GiB` | `IQ3_S` / `IQ2` | `ADAPT_FETCH=2` → **87.3–90.7%** live GPU hit rate |
| **RTX 4060 VRAM** | CUDA graphs (`T=1..7, 16`) + scratch | `~1.82 GiB` | Runtime | Eliminates kernel launch overhead |
| **DDR5 RAM** (`17.92 GiB` RSS) | Remaining ~78% experts + caches + vision | `~14–18 GiB` | Pinned / mmap | 8C Zen 4 AVX-512 misses + CPU vision (`0 MiB` VRAM) |
| **NVMe SSD** | Standalone PLE table (`ple-IQ4_NL.gguf`) | `10.73 GiB` | `IQ4_NL` | Streamed lazily via Direct I/O (`~61K` rows/s) |

</details>

---

## Verified at 128K (8/8 Gates)

Every release is qualified end-to-end on the live `local/strata-q4-lite:0.1.84-localai` container — not synthetic token loops ([raw gate JSON](benchmarks/gates-strata-0.1.84-128k-live.json)):

![128K production verification scorecard showing 8/8 gates passing and 283x faster warm Turn-2 TTFT](docs/images/gates-128k.svg)

| Gate | Verification | Result (`Strata v0.2.34 / 0.1.84`) |
|---|---|---|
| **1 · Load** | Boot & `/v1/models` | **PASS** — Ready in **`16.0 s`**, **`2,286`** GPU slots (`22.3%`), `369 MiB` free VRAM |
| **2 · Chat** | Short greedy prompt (`T=0.0`) | **PASS** — **`0.293 s`** TTFT, exact stop |
| **3 · Reasoning** | Thinking ON math trace | **PASS** — **`121.50 tok/s`**, valid trace + exact answer (`410`) |
| **4 · Tools** | OpenAI function round-trip | **PASS** — Exact tool schema + `XK94-BOMBAY-77` echo |
| **5a · 57K Needle** | 3 needles in `56,944` tokens | **PASS** — **3/3 exact**, **`2,060.9 tok/s`** prefill, **`100.98 tok/s`** decode |
| **5b · 111.5K Soak** | 3-turn soak at `111,521` tokens | **PASS** — **3/3 exact**, **`0.203 s`** warm Turn-2 (**`283×`**), **`0.0 MiB`** VRAM drift |
| **6 · 2K Sustained** | 2,048-token code + proof | **PASS** — **`105.43 tok/s`** (OFF) · **`110.41 tok/s`** (ON) · **`89.3%`** live GPU hit |
| **7 · CPU Vision** | `mmproj-BF16` image caption | **PASS** — Exact caption in **`0.64 s`**, **`0 MiB`** VRAM, **`17.92 GiB`** container RAM |
| **8 · DSH + Compact** | DeepSeek Harness & compaction | **PASS** — **4/4** efforts (`off`–`xhigh`), **`98.4%`** cache hit, `0` tool leaks, unit test PASS |

---

## Benchmarks

Every flag in this recipe survived **220+ AC-powered, interleaved Control → Candidate → Control runs** following [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) ([full experiment log](benchmarks/EXPERIMENT_LOG.md)).

![Single-user decode speed progression from 33.17 tok/s on llama.cpp to 121.50 tok/s on Strata 0.1.84](docs/images/decode.svg)

### Head-to-Head: Strata `0.1.81` (`v0.2.32`) vs `0.1.84` (`v0.2.34`)

| Harness | Metric | `0.1.81` (`v0.2.32`) | **`0.1.84` (`v0.2.34`)** | Delta |
|---|---|---:|---:|---:|
| **Host 3×3 H2H** (Wave V, 15s cooldown) | `c1` Decode (mean / peak) | `89.57 / 90.97 tok/s` | **`89.14 / 90.96 tok/s`** | **Parity (`-0.5%`)** |
| **Host 3×3 H2H** | 16K Cold Prefill / Startup | `1,801.6 tok/s` / `12.3 s` | **`1,802.4 tok/s` / `12.0 s`** | **Parity / `-2.7%`** |
| **Host 3×3 H2H** | Peak GPU Expert Cache Hit | `89.6%` (`2,292` slots) | **`90.7%` (`2,287` slots)** | **`+1.1 pp`** |
| **Live Docker Gates** | Sustained 2K (OFF / ON) | `102.7 / 111.3 tok/s` | **`105.4 / 110.4 tok/s`** | **`+2.7%` / `-0.8%`** |
| **Live Docker Gates** | 111.5K Warm Turn-2 TTFT | `0.205 s` (`261×`) | **`0.203 s` (`283×`)** | **`-1.0%`** |
| **Live Docker Container** | Resident RAM / GPU Slots | `18.04 GiB` / `2,207` | **`17.92 GiB` / `2,286`** | **`-0.12 GiB` / `+79`** |

<details>
<summary><strong>Full milestone history (llama.cpp → Strata 0.1.77 → 0.1.79 → 0.1.81 → 0.1.84) &amp; harness notes</strong></summary>

<br/>

| Configuration | Engine | Context | Decode | Cold Prefill | Peak Memory |
|---|---|---:|---:|---:|---:|
| Baseline (`-fit on`, `AD-IQ4_XS`) | `llama.cpp` | 32K | `33.2 tok/s` | `559 tok/s` | `28.7 GiB` |
| Tuned (`MTP n_max=1`, `AD-IQ4_XS`) | `llama.cpp` | 32K | `40.4 tok/s` | `526 tok/s` | `30.9 GiB` |
| Phase 1 (`MTP spec 4`, `AD-IQ4_XS`) | Strata `0.1.77` | 32K | `75.7 tok/s` | `2,042 tok/s` | `26.9 GiB` |
| Phase 2 (`DFlash2`, `IQ3_S-RCO`) | Strata `0.1.77` | **128K** | `96.9 tok/s` | `1,879 tok/s` | `22.6 GiB` |
| Phase 3 Live Docker (`live-docker-p3`) | Strata `0.1.77` | **128K** | `81.8 tok/s` | `1,837 tok/s` | `24.8 GiB` |
| `v0.2.30` Live Docker (2K gate) | Strata `0.1.79` | **128K** | `111.4 / 119.4` | `2,114 tok/s` | `25.3 GiB` |
| `v0.2.32` Live Docker (cold boot) | Strata `0.1.81` | **128K** | `98.5 c1` / `134.7 reason` | `2,203 tok/s` | `25.4 GiB` |
| **`v0.2.34` Live Docker (current)** | **Strata `0.1.84`** | **128K** | **`105.4–110.4 2K` / `121.5 reason`** | **`2,061 tok/s`** | **`25.2 GiB`** |

- **Harnesses are never mixed:** `bench.py` measures 6-prompt `c1` medians (thinking OFF, `T=0.6`, 512 tokens); `run_gates_128k.py` measures 2,048-token sustained decode, reasoning (thinking ON), and 57K/111.5K cold prefill (`prompt_tokens ÷ TTFT`).
- **Why upgrade to `v0.2.34`:** Identical `sm_89` speed under controlled Wave V H2H (`89.14` vs `89.57`), `+1.1 pp` peak GPU hit rate, plus upstream `v0.2.33`/`v0.2.34` stability fixes (`#9596` native Monitor/conversation cache stats, `#9618` `/compact` timeout fix, `#9638` learned profile reuse, `#9812` >64 tool-image caching, `#9850`/`#9995` clean Linux shutdown, `#9967`/`#9830` custom GGUF context fix).

</details>

---

## DeepSeek Harness (`dsh`) & Compaction

Built to power a real local coding agent — not just a chat demo:

![DeepSeek Harness (dsh), compaction middleware, Omarchy Local AI, and Strata v0.2.34 integration stack](docs/images/dsh-stack.svg)

- **4-tier reasoning control:** `reasoning_effort` (`off`, `low`, `high`, `xhigh`) streams cleanly over `openai-completions` SSE with `include_usage: true` (`off` emits `0` reasoning tokens; `low`/`high`/`xhigh` emit `reasoning_content` + accurate `reasoning_tokens`).
- **Zero-leak context compaction:** Verified with `@deepseek-ai/dsh-compaction-basic` (`thresholdRatio: 0.6` ≈ `78K` tokens, `16,384` headroom, `maxTokens` omitted on the model entry) and `local-compaction.mjs` (strips `tools`, drops effort to `low`, caps checkpoints `<1,500` words). Live checkpoint completed in `11.2 s` (`finish=stop`, `471` words, `0` tool calls, **`249/253` = `98.4%`** prompt cache hit).
- **Omarchy Local AI bridge:** [`patch_strata.py`](docker/strata-local-ai/patch_strata.py) adds vLLM-compatible Prometheus `/metrics` (`171` lines, monotonic `vllm:generation_tokens_total`), uvicorn caller access logs, and **`1.05 ms`** HTTP 400 rejection of empty `/v1/messages` probes.

---

## Field Notes: 220+ Experiments Distilled

> [!TIP]
> **What delivered the biggest wins:**
> - **Strata + NVMe direct PLE:** `38.6 → 64.0 tok/s`, `3.4×` prefill, `-2.9 GiB` RAM.
> - **`IQ3_S-RCO` + DFlash2 `selq4` + static 128K `q4_0` KV:** `72 → 96.9+ tok/s`, zero mid-turn OOM.
> - **English draft sub-vocab (`draft_vocab_en.bin`):** `+11.5%` lossless decode speedup.
> - **Dense Arena + RoPE Skip:** Reclaimed `~575 MiB` VRAM → **`2,286` GPU expert slots** (`22.3%`), lifting hit rates to **`90.7%`**.
> - **Kernel fuses (`HC_SOA128`, `PF_R16`, `DF2_KV_FUSE`, `QSA_SPLIT_FUSE_Q8`, `ROUTER_FUSED`):** Compounded decode & prefill gains across Waves O–Q.

> [!WARNING]
> **Tested dead ends — skip these on RTX 4060 8 GB:**
> - **`-t 16` on 8C Zen 4:** `-22%` DDR5 bandwidth and `-39%` verify speed from SMT contention (use `8`).
> - **`--kv-grow` + `--kv int8` at 128K:** Mid-turn OOM on 8 GB VRAM (use static `--kv q4_0`).
> - **`--kv-resident 20480` / `--short-read 0` / `STRATA_ARENA_THP=1`:** `-62%` prefill, `+75%` short TTFT, `4×` slower startup.
> - **New `v0.2.34` KQP flags on RTX 4060 Laptop:** `STRATA_KQP_SPILL=1` (`-5.4%` decode; static pinning loses to `ADAPT_FETCH=2`), `STRATA_KQP_CUDA=1` (refused: `24 SMs < 28 SM` gate), `STRATA_KQP_PARALLEL=1` (`+11.7%` short TTFT), `STRATA_KQP_CUDA_FAST=1` (K-quants only, inactive on `IQ3_S`), and `--prefill 6144` (failed 2× Wave U repeat on 4K prefill).

---

## Quick Start

![4-step quick start reproduction pipeline for Strata v0.2.34](docs/images/setup-pipeline.svg)

### 1. Download Upstream Assets
- **Strata `v0.2.34`:** `strata-control 0.1.84` + `strata-q4-lite 0.1.84` CUDA 13 ([Releases](https://github.com/Niko1221/Strata/releases/tag/v0.2.34))
- **Model GGUF:** `Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf` ([aimlapi](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF))
- **DFlash2 drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) → pack with `tools/dflash2_pack.py --q4_0-selector`
- **Vision projector:** `mmproj-BF16.gguf` ([Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) → rename to `mmproj-Qwen4-35B-A3B-BF16.gguf`

### 2. Split Trunk & Extract Standalone PLE
Split `trunk40-IQ3_S-RCO.gguf` + `pack/` with Strata's `tools/qwen4_split_gguf.py` and `tools/iq_pack.py`, then extract PLE:

```bash
STRATA_CONTROL=/path/to/strata-control \
  python3 scripts/extract_ple_gguf.py \
    --gguf /path/to/Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf \
    --out /path/to/model/ple-IQ4_NL.gguf
```

### 3. Launch (Host or Docker / Omarchy Local AI)

**Option A — Standalone Host (`strata serve`):**
```bash
STRATA_SM89_PERF=1 STRATA_ENGINE_NICE=0 STRATA_PREFILL_CPU_SHARE=auto \
STRATA_PF_FUSE_INJECT=1 STRATA_CPU_IQ_ALL_EXACT1=1 STRATA_NATIVE_DENSE_ARENA=1 \
STRATA_ROPE_TABLE_SKIP=1 STRATA_HC_SOA128=1 STRATA_PF_R16=1 \
STRATA_DF2_KV_FUSE=1 STRATA_QSA_SPLIT_FUSE_Q8=1 STRATA_ROUTER_FUSED=1 \
  /path/to/strata-control/bin/strata serve \
    --config configs/strata-profile.host.json \
    --host 127.0.0.1 --port 11435 --offline
```

**Option B — Docker + Omarchy Local AI & DeepSeek Harness:**
Stage `control/` and `engine/` from the `v0.2.34` tarballs into `docker/strata-base/`, copy `strata-vision` into `docker/strata-local-ai/`, and build:
```bash
docker build -t local/strata-q4-lite:0.1.84 docker/strata-base/
docker build -t local/strata-q4-lite:0.1.84-localai docker/strata-local-ai/
```
Merge [`configs/omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json) into `~/.local-ai/recipes.json` (setting `weights[0].path`) and start from Local AI.

### 4. Verify All 128K Gates
```bash
python3 scripts/run_gates_128k.py http://127.0.0.1:18701 qwen4-35b-a3b-uncensored ./gates-result.json
```

<details>
<summary><strong>Configuration Reference — A/B verified flags &amp; environment variables</strong></summary>

<br/>

Canonical files: [`strata-profile.host.json`](configs/strata-profile.host.json) · [`strata-profile.container.json`](configs/strata-profile.container.json) · [`omarchy-local-ai-recipe.json`](configs/omarchy-local-ai-recipe.json) · [`strata-qwen4.service`](systemd/strata-qwen4.service)

| Flag | Value | Why It Won |
|---|---|---|
| `--native` / `--native-dense-gguf` | `trunk40-IQ3_S-RCO.gguf` | 16.1 GB trunk (`1.28 MB`/expert avg) doubles GPU cache density |
| `--ple-gguf` | `ple-IQ4_NL.gguf` | Standalone 11.5 GB PLE streamed lazily from NVMe |
| `--expert-profile` / `--expert-cache` | `expert-profile-40x256.bin` / `auto` | Auto-sizes to `2,286` GPU slots (`22.3%`) with `ADAPT_FETCH=2` |
| `--vram-reserve-mib` | `256` | Safe with static KV; frees +205 slots with `369 MiB` headroom |
| `--kv` / `--max-context` | `q4_0` / `131072` | Static 128K KV (no `--kv-grow`) → `0.0 MiB` drift, 6/6 needles |
| `--prefill` | `4096` | Best 4K–111.5K balance (beats `6144` in Wave U repeat) |
| `--draft` / `--draft-model` | `dflash2` / `...dflash2.q4_0-selq4.pack` | `357 MiB` VRAM (vs MTP `702 MiB`); `+5–20 tok/s` |
| `--draft-tap` / `--draft-fallback` | `block-input` / `none` | RadixArk convention; predictable VRAM |
| `--mtp-draft-vocab` | `draft_vocab_en.bin` | 40.5K EN/code draft head (`+11.5%` lossless) |
| `--spec` / `--draft-conf` / `--lookup-max-t` | `5` / `0.5` / `16` | Optimal draft window + `-14.9%` short-prompt TTFT |
| `--prompt-cache` / `--conversation-cache-*` | `4` spread / `2` slots, `1536` MiB | Cuts warm 111.5K Turn-2 TTFT to `0.203 s` (`283×`) |
| `--vision` | CPU, 8 threads | BF16 `strata-vision` at **0 MiB VRAM** (`0.64 s`) |

| Variable | Value | Measured Effect |
|---|---|---|
| `STRATA_SM89_PERF` | `1` | Ada Lovelace (`sm_89`) fast path (Wave A) |
| `STRATA_ENGINE_NICE` | `0` | Normal Linux scheduling priority |
| `STRATA_PREFILL_CPU_SHARE` | `auto` | Hybrid CPU+GPU prefill (`2.5×`, Wave B) |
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

## Measured Hardware & Repository

Microbenchmarked directly (not spec sheets — see [`benchmarks/THEORY.md`](benchmarks/THEORY.md)):

| Component | Hardware | Measured Result |
|---|---|---|
| **Host / OS** | ASUS TUF Gaming A15 (`FA507UV`), [Omarchy](https://github.com/omacom/omarchy) | AC power, `performance` governor |
| **CPU** | AMD Ryzen 7 8845HS (8C / 16T Zen 4, AVX-512) | **`52.33 GB/s`** DDR5 @ 8T (`41.00 GB/s` @ 16T) |
| **RAM** | 32 GB DDR5 (`30.63 GiB` usable) | **`17.92 GiB`** container RSS under load |
| **GPU** | RTX 4060 Laptop GPU (`sm_89`, `8,188 MiB`, 24 SMs, 140 W) | **`234.4 GB/s`** VRAM · **`32.3 TFLOPS`** FP16 · **`13.4 GB/s`** PCIe |
| **CUDA / Engine** | NVIDIA `620.85.02`, CUDA `13.5` UMD | Strata `v0.2.34` (`0.1.84` CUDA 13 unified engine) |
| **NVMe SSD** | Micron 2400 1 TB PCIe Gen4 | `3.05 GB/s` seq read · `~55–61K` PLE rows/s Direct I/O |

<details>
<summary><strong>Repository layout</strong></summary>

```text
.
├── README.md                              # Product landing page, benchmarks, architecture & quick start
├── LICENSE                                # MIT + NO CLAUDE License (MITNC-1.0)
├── configs/
│   ├── strata-profile.host.json           # Standalone host Strata profile
│   ├── strata-profile.container.json      # Containerized Strata profile (with BF16 CPU vision)
│   ├── omarchy-local-ai-recipe.json       # Omarchy Local AI recipe (Strata 0.1.84 + 128K + Vision)
│   ├── benchmark-config.json              # bench.py harness config (best-strata-128k-v0234)
│   └── ceiling.json                       # Hardware roofline input for ceiling.py
├── docs/images/                           # Obsidian Telemetry SVGs + live 128K soak GIF
├── docker/
│   ├── strata-base/                       # Base Strata container (Node 26 / Debian Trixie slim)
│   └── strata-local-ai/                   # Local AI compatibility image (vision + patch_strata.py)
├── scripts/                               # PLE extractor, 128K gates, bench.py, ceiling.py, queue.sh
├── benchmarks/
│   ├── THEORY.md                          # Measured hardware inventory & theoretical ceilings
│   ├── EXPERIMENT_LOG.md                  # Full hill-climb log (Waves 1–7, S1–S4, A–V)
│   └── gates-strata-0.1.84-128k-live.json # Latest Strata v0.2.34 live Docker + DSH gate data
└── systemd/
    └── strata-qwen4.service               # Systemd user unit (full v0.2.34 env flags)
```

</details>

---

### Credits & License

- **Engines & Platform:** [Strata](https://github.com/Niko1221/Strata) (`Niko1221`) · [Omarchy](https://github.com/omacom/omarchy) & [Omarchy Local AI](https://github.com/omacom/omarchy-local-ai) (`omacom`, `0xSero` / [`local-ai-registry`](https://huggingface.co/datasets/0xSero/local-ai-registry)) · [llama.cpp](https://github.com/ggml-org/llama.cpp) (`ggml-org`)
- **Weights & Research:** Qwen Team · [AtomicChat](https://huggingface.co/AtomicChat) · [aimlapi](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (GSQ-RCO, [arXiv:2605.00649](https://arxiv.org/abs/2605.00649)) · [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (DFlash, [arXiv:2602.06036](https://arxiv.org/abs/2602.06036)) · [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · QuaRot ([arXiv:2404.00456](https://arxiv.org/abs/2404.00456)) · TurboQuant ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874))
- **Benchmarking:** [Sybil Solutions (`inference-optimisation-skill`)](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT)

Original configs, patches, scripts, benchmarks, and docs are released under the **MIT + NO CLAUDE License (`MITNC-1.0`)** ([`LICENSE`](LICENSE), `LicenseRef-MITNC-1.0`). Portions of `scripts/` (`bench.py`, `ceiling.py`, `queue.sh`) adapted from `sybil-solutions/inference-optimisation-skill` retain their upstream MIT copyright and license notice in [`LICENSE`](LICENSE); upstream model weights and Strata binaries remain under their respective licenses.
