<div align="center">

<img src="docs/images/overview.svg" alt="Qwen4-35B-A3B-Uncensored on an 8 GB RTX 4060 with Strata v0.2.38 and DFlash2" width="100%"/>

<br/>

<p>
  <a href="https://github.com/Niko1221/Strata/releases/tag/v0.2.38"><img src="https://img.shields.io/badge/Strata-v0.2.38%20(0.1.90%2F0.1.89)-0d9488?style=flat-square&labelColor=0f172a" alt="Strata v0.2.38"/></a>
  <img src="https://img.shields.io/badge/GPU-RTX%204060%208%20GB-2563eb?style=flat-square&labelColor=0f172a" alt="RTX 4060 8 GB"/>
  <img src="https://img.shields.io/badge/Context-128K%20Zero--OOM-d97706?style=flat-square&labelColor=0f172a" alt="128K Zero-OOM"/>
  <a href="benchmarks/gates-strata-0.1.89-128k-live.json"><img src="https://img.shields.io/badge/Live%20Gates-8%2F8%20PASS-16a34a?style=flat-square&labelColor=0f172a" alt="8/8 Gates Pass"/></a>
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
This production recipe runs **Qwen4-35B-A3B-Uncensored** on an **8 GB RTX 4060 laptop** at **112–143.9 tok/s** with a **128K zero-OOM context**, **2,418 tok/s cold prefill**, **CPU-only vision**, **OpenAI tool calling**, and **DeepSeek Harness (`dsh`) + compaction** — **4.34× faster than `llama.cpp`**, with **0.0 MiB** VRAM drift across 111.5K tokens.

| Capability | `llama.cpp` Out of the Box | **This Recipe (Strata `v0.2.38`)** | Gain |
|---|---:|---:|---:|
| **Decode Speed** | `33.2 tok/s` | **`111.8–115.4 tok/s`** (`143.9` reasoning) | **`3.5–4.34×` faster** |
| **Cold Prefill** | `559 tok/s` | **`2,418 tok/s`** (`16K`) · **`2,378 tok/s`** (`57K`) | **`4.33×` faster** |
| **Max Context** | `32K` (`28.7 GiB` peak) | **`128K` hybrid `q4_0` KV (`24.7 GiB` live)** | **`4×` context, zero OOM** |
| **111.5K Warm Turn-2** | Full re-prefill | **`199 ms`** (host conversation cache) | **`241×` faster** |
| **Vision & Agents** | VRAM-competing | **CPU BF16 vision (`0 MiB` VRAM) + `dsh` compaction** | **8/8 live gates PASS** |

<br/>

![Live 128K multi-turn soak replay showing context filling to 111.5K and all 8 gates passing while RTX 4060 VRAM stays flat at 7,531 MiB](docs/images/soak-128k-demo.gif)

---

## How It Fits in 8 GB VRAM

`Qwen4-35B-A3B` is a 40-layer hybrid MoE (**30 GDN + 10 full-attention layers**, **256 experts, top-8 active**) with an **11.5 GB per-layer embedding (PLE) table**. Rather than forcing everything into RAM or crashing at long context, [Strata `v0.2.38`](https://github.com/Niko1221/Strata) (`Control 0.1.90` + `Qwen4 Engine 0.1.89`) splits the model across three storage tiers by access frequency:

![Three-tier placement across RTX 4060 VRAM, 32 GB DDR5 RAM, and NVMe SSD](docs/images/placement.svg)

### Zero-Fragmentation 8 GB Packing

Combining `IQ3_S-RCO` weights, the `selq4` DFlash2 drafter, `STRATA_NATIVE_DENSE_ARENA=1`, `STRATA_ROPE_TABLE_SKIP=1`, and `0.1.89`'s hybrid KV-spill (`--kv-resident 16384` of `131,072` `q4_0` cells in VRAM + `0.70 GiB` pinned host spill) reclaims **~1.2 GiB** of VRAM — expanding the adaptive GPU expert cache **4.2×** (`666 → 2,777` slots = **27.1%** of all 10,240 experts) while locking VRAM completely flat across 128K conversations.

![RTX 4060 8 GB VRAM memory map showing Dense Arena slab, 3.31 GiB expert cache, 16K hybrid KV, and 327 MiB free headroom](docs/images/vram-budget.svg)

### Inside One Speculative Decode Step

![How one speculative decode step flows across DFlash2, GPU expert hits, Ryzen 7 AVX-512 CpuMoeMissPool misses, NVMe PLE streaming, and CPU vision](docs/images/inference-flow.svg)

<details>
<summary><strong>Full tier-by-tier memory inventory</strong></summary>

<br/>

| Tier | Component | Size | Format | Role |
|---|---|---:|---|---|
| **RTX 4060 VRAM** (`7,531 MiB` flat, `327 MiB` free) | Dense weights (`STRATA_NATIVE_DENSE_ARENA=1`) | `1.27 GiB` | Q4_K–BF16 | 490 matrices in 1 contiguous slab (`-543 MiB` waste) |
| **RTX 4060 VRAM** | LM head (`output.weight`) | `0.39 GiB` | `Q6_K` | 100% GPU resident + `HC_BF16TC` Ada defaults |
| **RTX 4060 VRAM** | Hybrid 128K KV cache (`--kv-resident 16384`) | `0.14 GiB` | `q4_0` | Hot 16K resident in VRAM + `0.70 GiB` pinned spill (**0.0 MiB** VRAM drift) |
| **RTX 4060 VRAM** | DFlash2 `selq4` + 40.5K EN vocab | `0.35 GiB` | `Q4_0` | Drafts up to 5 tokens in `~1.66 ms` (`296 MiB` core + `65 MiB` head) |
| **RTX 4060 VRAM** | Adaptive GPU Expert Cache (`2,777` slots) | `3.31 GiB` | `IQ3_S` / `IQ2` | `ADAPT_FETCH=2` → **88.2–93.7%** live GPU hit rate |
| **RTX 4060 VRAM** | CUDA graphs (`T=1..7, 16`) + scratch | `~1.89 GiB` | Runtime | Eliminates kernel launch overhead (`29` native `sm_89` kernels) |
| **DDR5 RAM** (`17.37 GiB` RSS) | Remaining ~73% experts + `0.70 GiB` KV + caches + vision | `~14–17.4 GiB` | Pinned / mmap | 8C Zen 4 AVX-512 `CpuMoeMissPool` + CPU vision (`0 MiB` VRAM) |
| **NVMe SSD** | Standalone PLE table (`ple-IQ4_NL.gguf`) | `10.73 GiB` | `IQ4_NL` | 8-way LRU cache + Direct I/O streaming (`~54–61K` rows/s) |

</details>

---

## Verified at 128K (8/8 Gates)

Every release is qualified end-to-end on the live `local/strata-q4-lite:0.1.89-localai` container — not synthetic token loops ([raw gate JSON](benchmarks/gates-strata-0.1.89-128k-live.json)):

![128K production verification scorecard showing 8/8 gates passing and 241x faster warm Turn-2 TTFT](docs/images/gates-128k.svg)

| Gate | Verification | Result (`Strata v0.2.38 / 0.1.89`) |
|---|---|---|
| **1 · Load** | Boot & `/v1/models` | **PASS** — Ready in **`20.0 s`**, **`2,777`** GPU slots (`27.1%`), `327 MiB` free VRAM |
| **2 · Chat** | Short greedy prompt (`T=0.0`) | **PASS** — **`0.222 s`** TTFT (`-24.2%` vs `0.1.84`), exact stop |
| **3 · Reasoning** | Thinking ON math trace | **PASS** — **`143.91 tok/s`** (`+18.4%` record), valid trace + exact answer (`410`) |
| **4 · Tools** | OpenAI function round-trip | **PASS** — Exact tool schema + `XK94-BOMBAY-77` echo |
| **5a · 57K Needle** | 3 needles in `56,944` tokens | **PASS** — **3/3 exact**, **`2,377.7 tok/s`** prefill (`+15.4%`), **`116.31 tok/s`** decode (`+15.2%`) |
| **5b · 111.5K Soak** | 3-turn soak at `111,525` tokens | **PASS** — **3/3 exact**, **`2,325.7 tok/s`** cold PP (`+19.9%`), **`0.199 s`** warm Turn-2 (`241×`), **`85.55 tok/s`** Turn-3 (`+8.3%`), **`0.0 MiB`** VRAM drift |
| **6 · 2K Sustained** | 2,048-token code + proof | **PASS** — **`115.42 tok/s`** (OFF, `+9.5%`) · **`111.79 tok/s`** (ON) · **`90.3%`** live GPU hit (`93.7%` peak) |
| **7 · CPU Vision** | `mmproj-BF16` image caption | **PASS** — Exact caption in **`0.75 s`**, **`0 MiB`** VRAM, **`17.37 GiB`** container RAM (`-0.55 GiB`) |
| **8 · DSH + Compact** | DeepSeek Harness & compaction | **PASS** — **4/4** efforts (`off`–`xhigh`), **`98.4%`** cache hit (`247/251`), `0` tool leaks, unit test PASS |

---

## Benchmarks

Every flag in this recipe survived **255+ AC-powered, interleaved Control → Candidate → Control runs** following [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) ([full experiment log](benchmarks/EXPERIMENT_LOG.md)).

![Single-user decode speed progression from 33.17 tok/s on llama.cpp to 143.91 tok/s on Strata 0.1.89](docs/images/decode.svg)

### Head-to-Head: Strata `0.1.84` (`v0.2.34`) vs `0.1.89` (`v0.2.38`)

| Harness | Metric | `0.1.84` (`v0.2.34`) | **`0.1.89` (`v0.2.38`)** | Delta |
|---|---|---:|---:|---:|
| **Host 3×3 H2H** (Wave AB, 15s cooldown) | `c1` Decode (median / 6-prompt mean) | `93.19 / 93.98 tok/s` | **`93.81 / 95.86 tok/s`** *(peak `111.14`)* | **`+0.7% / +2.0%`** |
| **Host 3×3 H2H** | Short-Prompt TTFT (median / mean) | `186.3 / 188.6 ms` | **`159.6 / 158.6 ms`** *(best `129.9 ms`)* | **`-14.3% / -15.9%` (3/3)** |
| **Host 3×3 H2H** | 4K / 16K Cold Prefill (median) | `1,553.5 / 2,037.3 tok/s` | **`1,694.8 / 2,323.9 tok/s`** *(peak `2,372`)* | **`+9.1% / +14.1%` (3/3)** |
| **Host 3×3 H2H** | GPU Expert Slots / Peak Hit Rate | `2,285` (`89.5%`) | **`2,779` (`93.0%`)** | **`+494 slots (+21.6%) / +3.5 pp`** |
| **Live Docker `bench.py`** | `c1` Decode / Short TTFT | `86.50 tok/s` / `200.8 ms` | **`91.77 tok/s` / `172.7 ms`** | **`+6.1%` / `-14.0%`** |
| **Live Docker `bench.py`** | 4K / 16K Cold Prefill | `1,822.3 / 1,958.7 tok/s` | **`2,185.2 / 2,418.1 tok/s`** | **`+19.9% / +23.5%`** |
| **Live Docker Gates** | Reasoning / Sustained 2K (OFF / ON) | `121.5` / `105.4` / `110.4` | **`143.9` / `115.4` / `111.8 tok/s`** | **`+18.4%` / `+9.5%` / `+1.3%`** |
| **Live Docker Gates** | 57K / 111.5K Cold Prefill | `2,061 / 1,940 tok/s` | **`2,378 / 2,326 tok/s`** | **`+15.4% / +19.9%`** |
| **Live Docker Container** | Resident RAM / GPU Slots | `17.92 GiB` / `2,286` | **`17.37 GiB` / `2,777`** | **`-0.55 GiB` / `+491 slots`** |

<details>
<summary><strong>Full milestone history (llama.cpp → Strata 0.1.77 → 0.1.79 → 0.1.81 → 0.1.84 → 0.1.89) &amp; harness notes</strong></summary>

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
| `v0.2.34` Live Docker | Strata `0.1.84` | **128K** | `105.4–110.4 2K` / `121.5 reason` | `2,061 tok/s` | `25.2 GiB` |
| **`v0.2.38` Live Docker (current)** | **Strata `0.1.89`** | **128K** | **`111.8–115.4 2K` / `143.9 reason`** | **`2,418 tok/s` (`16K`) / `2,378` (`57K`)** | **`24.7 GiB`** |

- **Harnesses are never mixed:** `bench.py` measures 6-prompt `c1` medians (thinking OFF, `T=0.6`, 512 tokens); `run_gates_128k.py` measures 2,048-token sustained decode, reasoning (thinking ON), and 57K/111.5K cold prefill (`prompt_tokens ÷ TTFT`).
- **Why upgrade to `v0.2.38` (`Control 0.1.90` + `Engine 0.1.89`):** Pairs the landmark `0.1.89` Qwen4 engine (29 default `sm_89` Ada kernels including `AD102_OPT`/`AD102_QSA`/`PF_GEMM_W8A8`/`PA_I8_TR`/`HC_BF16TC`/`K256_CPASYNC`, universal `CpuMoeMissPool`, 8-way LRU PLE, and fast hybrid KV-spill unlocking `+491` GPU expert slots + `--prefill 6144`) with Control `0.1.90`'s Qwen4 thinking-to-code stall fix, client-dropped reasoning restoration (`#10018`), and `/tokenize` + `/detokenize` (`#7341`) — all while **cutting env flags from 12 down to 7**.

</details>

---

## DeepSeek Harness (`dsh`) & Compaction

Built to power a real local coding agent — not just a chat demo:

![DeepSeek Harness (dsh), compaction middleware, Omarchy Local AI, and Strata v0.2.38 integration stack](docs/images/dsh-stack.svg)

- **4-tier reasoning control:** `reasoning_effort` (`off`, `low`, `high`, `xhigh`) streams cleanly over `openai-completions` SSE with `include_usage: true` (`off` emits `0` reasoning tokens; `low`/`high`/`xhigh` emit `reasoning_content` + accurate `reasoning_tokens`), now paired with Control `0.1.90`'s Qwen4 thinking-to-code transition fix.
- **Zero-leak context compaction:** Verified with `@deepseek-ai/dsh-compaction-basic` (`thresholdRatio: 0.6` ≈ `78K` tokens, `16,384` headroom, `maxTokens` omitted on the model entry) and `local-compaction.mjs` (strips `tools`, drops effort to `low`, caps checkpoints `<1,500` words). Live checkpoint completed cleanly (`finish=stop`, `945` words, `0` tool calls, **`247/251` = `98.4%`** prompt cache hit).
- **Omarchy Local AI bridge:** [`patch_strata.py`](docker/strata-local-ai/patch_strata.py) adds vLLM-compatible Prometheus `/metrics` (`177` lines, monotonic `vllm:generation_tokens_total`), uvicorn caller access logs, and **`0.75 ms`** HTTP 400 rejection of empty `/v1/messages` probes.

---

## Field Notes: 255+ Experiments Distilled

> [!TIP]
> **What delivered the biggest wins:**
> - **Strata + NVMe direct PLE:** `38.6 → 64.0 tok/s`, `3.4×` prefill, `-2.9 GiB` RAM.
> - **`IQ3_S-RCO` + DFlash2 `selq4` + English sub-vocab (`draft_vocab_en.bin`):** `72 → 96.9+ tok/s`, `+11.5%` lossless speedup.
> - **Dense Arena + RoPE Skip + `0.1.89` Hybrid KV-Spill (`--kv-resident 16384`):** Reclaimed `~1.2 GiB` VRAM → **`2,777` GPU expert slots (`27.1%`)**, lifting live hit rates to **`88.2–93.7%`** with **`0.0 MiB`** VRAM drift across 111.5K tokens.
> - **`0.1.89` W8A8 INT8 TC GPU Prefill (`STRATA_PREFILL_CPU_SHARE=0` + `--prefill 6144`):** Dropping legacy `STRATA_PREFILL_CPU_SHARE=auto` and raising chunk size to `6144` unlocked `39/40` non-staged fused prompt layers, rocketing live prefill to **`2,418 tok/s` (16K)** and **`2,378 tok/s` (57K)** (`+15–24%` over `0.1.84`) while cutting our env flags from **12 → 7**.

> [!WARNING]
> **Tested dead ends — skip these on RTX 4060 8 GB:**
> - **`-t 16` on 8C Zen 4:** `-22%` DDR5 bandwidth and `-39%` verify speed from SMT contention (use `8`).
> - **`--kv-grow` + `--kv int8` at 128K:** Mid-turn OOM on 8 GB VRAM (use `--kv q4_0 --kv-resident 16384`).
> - **`STRATA_PREFILL_CPU_SHARE=auto` on `0.1.89`:** Drops prefill `-10–14%` by throttling GPU prefill slot borrowing (`1,101` vs `1,473–1,900` slots); set `STRATA_PREFILL_CPU_SHARE=0`.
> - **Legacy `0.1.84` decode overrides on `0.1.89` (`CPU_IQ_ALL_EXACT1`, `HC_SOA128`, `DF2_KV_FUSE`, `QSA_SPLIT_FUSE_Q8`, `ROUTER_FUSED`):** Superseded by `0.1.89`'s 29 native `sm_89` Ada defaults (`AD102_OPT`, `AD102_QSA`, `HC_BF16TC`, `K256_CPASYNC`); setting them regressed prefill and decode in Waves Y–Z.
> - **`STRATA_ADAPT_OVERLAP=1` / `STRATA_PF_ALIAS=1` / `--pcie-frac 0.20` / `--host-core sibling`:** `ADAPT_OVERLAP` disables `ADAPT_FETCH=2` (`-12%`), `PF_ALIAS` regressed all metrics (`90.7 tok/s`), and locking `--pcie-frac` hurt under host CPU load vs `CpuMoeMissPool` online self-calibration.
> - **Omitting `--kv-resident 16384`:** Relying solely on `auto KV-spill` can transiently fall back to `2,264` slots when host MemAvailable dips; passing `--kv-resident 16384` guarantees `2,777` slots deterministically every boot.

---

## Quick Start

![4-step quick start reproduction pipeline for Strata v0.2.38](docs/images/setup-pipeline.svg)

### 1. Download Upstream Assets
- **Strata `v0.2.38` + `v0.2.37`:** `strata-control 0.1.90` ([v0.2.38](https://github.com/Niko1221/Strata/releases/tag/v0.2.38)) + `strata-q4-lite 0.1.89` CUDA 13 ([v0.2.37](https://github.com/Niko1221/Strata/releases/tag/v0.2.37) — paired by `v0.2.38`'s official feed)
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
STRATA_SM89_PERF=1 STRATA_ENGINE_NICE=0 STRATA_NATIVE_DENSE_ARENA=1 \
STRATA_ROPE_TABLE_SKIP=1 STRATA_PF_R16=1 STRATA_PF_FUSE_INJECT=1 \
STRATA_PREFILL_CPU_SHARE=0 \
  /path/to/strata-control-0.1.90/bin/strata serve \
    --config configs/strata-profile.host.json \
    --host 127.0.0.1 --port 11435 --offline
```

**Option B — Docker + Omarchy Local AI & DeepSeek Harness:**
Stage `control/` (`0.1.90`) and `engine/` (`0.1.89` CUDA 13) into `docker/strata-base/`, copy `strata-vision` into `docker/strata-local-ai/`, and build:
```bash
docker build -t local/strata-q4-lite:0.1.89 docker/strata-base/
docker build -t local/strata-q4-lite:0.1.89-localai docker/strata-local-ai/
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
| `--ple-gguf` | `ple-IQ4_NL.gguf` | Standalone 11.5 GB PLE streamed lazily via Direct I/O + 8-way LRU |
| `--expert-profile` / `--expert-cache` | `expert-profile-40x256.bin` / `auto` | Auto-sizes to **`2,777`** GPU slots (`27.1%`) with `ADAPT_FETCH=2` |
| `--vram-reserve-mib` | `256` | Beat `448` by `+4.2%` decode in Wave AA; leaves `327 MiB` headroom |
| `--kv` / `--kv-resident` / `--max-context` | `q4_0` / `16384` / `131072` | Deterministic 16K VRAM KV + `0.70 GiB` pinned spill → `+491` slots, `0.0 MiB` drift, 6/6 needles |
| `--prefill` | `6144` | Unlocks 39/40 non-staged fused prompt kernels (`+5.1%` 16K prefill in Wave AA, `2,418 tok/s` live) |
| `--draft` / `--draft-model` | `dflash2` / `...dflash2.q4_0-selq4.pack` | `357 MiB` VRAM (vs MTP `702 MiB`); up to `143.9 tok/s` |
| `--draft-tap` / `--draft-fallback` | `block-input` / `none` | RadixArk convention; predictable VRAM |
| `--mtp-draft-vocab` | `draft_vocab_en.bin` | 40.5K EN/code draft head (`+11.5%` lossless) |
| `--spec` / `--draft-conf` / `--lookup-max-t` | `5` / `0.5` / `16` | Optimal draft window + low short-prompt TTFT (`159.6 ms` host, `0.222 s` live) |
| `--prompt-cache` / `--conversation-cache-*` | `4` spread / `2` slots, `1536` MiB | Cuts warm 111.5K Turn-2 TTFT to **`0.199 s`** (`241×`) |
| `--vision` | CPU, 8 threads | BF16 `strata-vision` at **0 MiB VRAM** (`0.75 s`) |

| Variable | Value | Measured Effect |
|---|---|---|
| `STRATA_SM89_PERF` | `1` | Enables all 29 `sm_89` Ada defaults (`AD102_OPT`, `AD102_QSA`, `PF_GEMM_W8A8`, `PA_I8_TR`, `HC_BF16TC`, `K256_CPASYNC`) & suppresses `KQP_PARALLEL` |
| `STRATA_ENGINE_NICE` | `0` | Normal Linux scheduling priority (overrides `nice +5` iGPU throttle) |
| `STRATA_NATIVE_DENSE_ARENA` | `1` | **1 contiguous dense slab (`-543 MiB` waste → +444 slots)** — still required for custom GGUFs |
| `STRATA_ROPE_TABLE_SKIP` | `1` | On-the-fly RoPE (`+32 MiB` → +26 slots) |
| `STRATA_PF_R16` | `1` | Zero-VRAM FP16 prefill residual (`+2.5–3.7%` prefill) |
| `STRATA_PF_FUSE_INJECT` | `1` | Fused prefill hot-cache injection; lossless 0 MiB cost |
| `STRATA_PREFILL_CPU_SHARE` | `0` | Lets `0.1.89` W8A8 INT8 TC GPU prefill borrow `1,900` slots (`+10–14%` prefill vs `auto`) |
| `STRATA_METRICS_FORMAT` | `prometheus` | Enables Local AI Prometheus scraping via [`patch_strata.py`](docker/strata-local-ai/patch_strata.py) |

</details>

---

## Measured Hardware & Repository

Microbenchmarked directly (not spec sheets — see [`benchmarks/THEORY.md`](benchmarks/THEORY.md)):

| Component | Hardware | Measured Result |
|---|---|---|
| **Host / OS** | ASUS TUF Gaming A15 (`FA507UV`), [Omarchy](https://github.com/omacom/omarchy) | AC power, `performance` governor |
| **CPU** | AMD Ryzen 7 8845HS (8C / 16T Zen 4, AVX-512) | **`52.33 GB/s`** DDR5 @ 8T (`41.00 GB/s` @ 16T) |
| **RAM** | 32 GB DDR5 (`30.63 GiB` usable) | **`17.37 GiB`** container RSS under load |
| **GPU** | RTX 4060 Laptop GPU (`sm_89`, `8,188 MiB`, 24 SMs, 140 W) | **`234.4 GB/s`** VRAM · **`32.3 TFLOPS`** FP16 · **`13.4 GB/s`** PCIe |
| **CUDA / Engine** | NVIDIA `620.85.02`, CUDA `13.5` UMD | Strata `v0.2.38` (`Control 0.1.90` + `0.1.89` CUDA 13 unified engine) |
| **NVMe SSD** | Micron 2400 1 TB PCIe Gen4 | `3.05 GB/s` seq read · `~54–61K` PLE rows/s Direct I/O |

<details>
<summary><strong>Repository layout</strong></summary>

```text
.
├── README.md                              # Product landing page, benchmarks, architecture & quick start
├── LICENSE                                # MIT + NO CLAUDE License (MITNC-1.0)
├── configs/
│   ├── strata-profile.host.json           # Standalone host Strata profile (--prefill 6144, --kv-resident 16384)
│   ├── strata-profile.container.json      # Containerized Strata profile (with BF16 CPU vision)
│   ├── omarchy-local-ai-recipe.json       # Omarchy Local AI recipe (Strata 0.1.89 + 128K + Vision)
│   ├── benchmark-config.json              # bench.py harness config (best-strata-128k-v0238)
│   └── ceiling.json                       # Hardware roofline input for ceiling.py
├── docs/images/                           # Obsidian Telemetry SVGs + live 128K soak GIF (Strata v0.2.38)
├── docker/
│   ├── strata-base/                       # Base Strata container (Node 26 / Debian Trixie slim)
│   └── strata-local-ai/                   # Local AI compatibility image (vision + 0.1.90 patch_strata.py)
├── scripts/                               # PLE extractor, 128K gates, bench.py, ceiling.py, queue.sh
├── benchmarks/
│   ├── THEORY.md                          # Measured hardware inventory & theoretical ceilings
│   ├── EXPERIMENT_LOG.md                  # Full hill-climb log (Waves 1–7, S1–S4, A–Z, AA–AB)
│   └── gates-strata-0.1.89-128k-live.json # Latest Strata v0.2.38 live Docker + DSH gate data
└── systemd/
    └── strata-qwen4.service               # Systemd user unit (clean 7-flag v0.2.38 env)
```

</details>

---

### Credits & License

- **Engines & Platform:** [Strata](https://github.com/Niko1221/Strata) (`Niko1221`) · [Omarchy](https://github.com/omacom/omarchy) & [Omarchy Local AI](https://github.com/omacom/omarchy-local-ai) (`omacom`, `0xSero` / [`local-ai-registry`](https://huggingface.co/datasets/0xSero/local-ai-registry)) · [llama.cpp](https://github.com/ggml-org/llama.cpp) (`ggml-org`)
- **Weights & Research:** Qwen Team · [AtomicChat](https://huggingface.co/AtomicChat) · [aimlapi](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF) · [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (GSQ-RCO, [arXiv:2605.00649](https://arxiv.org/abs/2605.00649)) · [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (DFlash, [arXiv:2602.06036](https://arxiv.org/abs/2602.06036)) · [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · QuaRot ([arXiv:2404.00456](https://arxiv.org/abs/2404.00456)) · TurboQuant ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874))
- **Benchmarking:** [Sybil Solutions (`inference-optimisation-skill`)](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT)

Original configs, patches, scripts, benchmarks, and docs are released under the **MIT + NO CLAUDE License (`MITNC-1.0`)** ([`LICENSE`](LICENSE), `LicenseRef-MITNC-1.0`). Portions of `scripts/` (`bench.py`, `ceiling.py`, `queue.sh`) adapted from `sybil-solutions/inference-optimisation-skill` retain their upstream MIT copyright and license notice in [`LICENSE`](LICENSE); upstream model weights and Strata binaries remain under their respective licenses.
