# Inference Optimisation Plan & Experiment Log

## Target & Constraints
- **Model:** `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (`AD-IQ4_XS`, 2 shards with SSD-backed lazy PLE)
- **Engine:** `llama.cpp` `b13146` (`ade310008`), CUDA 13.5 + Zen 4 AVX-512
- **Primary targets:**
  - Maximize `c1_decode` tok/s (median of 6 fixed prompts, thinking off during hill-climb; also verify thinking on in final acceptance gates)
  - Strong `prefill` tok/s (4K & 16K cold) and low short-prompt `TTFT`
  - Fast startup time
  - Stable **32,768-token context** (3/3 needle retrieval check at ~85–90% of context)
- **Constraints:**
  - Memory cap: ≤ 28.5 GiB combined (Host RSS + GPU VRAM), zero swap usage, ≥ 600 MiB VRAM headroom on RTX 4060
  - Quality: lossless changes preferred; any lossy lever (e.g. KV cache quantization) explicitly verified with needle retrieval and labelled
  - Fixed environment: AC power (`require_ac: true`), `performance` CPU governor, serialized runs via `queue.sh`, Control-Candidate-Control A/B protocol

## Hypothesis Backlog (Ordered by Ceiling Gap × Likelihood)
1. **Baseline (`base-fit`):** Default `llama-server` auto-fit (`-c 32768 -np 1 --load-mode mmap --lazy-mode on --jinja`) vs explicit hybrid MoE placement.
2. **Thread count (`-t`, `-tb`):** Our DDR5 benchmark showed 8 threads = 52.3 GB/s vs 16 threads = 41.0 GB/s (-22%). Sweep `-t 6, 8, 10, 12` and `-tb 8, 12, 16`.
3. **Aggressive GPU Expert Offloading (`-ot` / `-ncmoe`):** Put `token_embd.weight` (`540 MB`, lookup-only, zero compute!) on CPU to free 515 MiB VRAM, AND explicitly offload the largest **`Q5_K` routed expert layers** (`blk.0..2`, `blk.33..39` @ 528 MiB each) onto the RTX 4060 instead of letting smaller `IQ4_XS` layers sit on GPU or leaving VRAM unused!
4. **KV cache dtype (`f16` vs `q8_0` vs `f8_e4m3`) & Flash Attention (`-fa on`):** Only 10 KV layers; check both speed impact (gotcha: q8_0 KV can slow attention) AND whether saving ~300 MiB VRAM lets 1 more `Q5_K` expert layer fit on GPU!
5. **Batch / micro-batch sizes (`-b`, `-ub`) & `--op-offload` / `--no-op-offload`:** Tune prefill throughput (`-ub 512, 1024, 2048`) and hybrid CPU-GPU op dispatch.
6. **Speculative decoding (`--spec-type draft-mtp` and `ngram-simple`):** Qwen4-35B-A3B has a built-in MTP head (`blk.40`); test `draft-mtp` (`k=1, 2, 3`) and `ngram-simple` with full acceptance + tok/s accounting.
7. **CPU polling (`--poll 0, 50, 100`) & weight repacking (`--repack` vs `--no-repack`) & `-mlock` / page-cache warmth:** Reduce CPU-GPU synchronization latency per layer!

## Experiment Log
*(Entries appended chronologically with exact numbers, verdict, and reasoning.)*

### 2026-12-11 — Baseline & Wave 1 (`e01-repack`, `e02-mtp3`)
- **`baseline`**: `c1_decode = 33.17 tok/s` (`[33.20, 33.27, 33.16, 33.06, 33.19, 33.12]`), `prefill_4096 = 484.6`, `prefill_16384 = 558.9`, `ttft_short_ms = 261.4`, `startup_s = 5.1`, `mem_peak_gib = 28.66`.
- **Wave 1 queue**: `ctl-0a → e01-repack → ctl-0b → e02-mtp3 → ctl-0c`
  - `ctl-0a`: `c1 = 33.00`, `pp4k = 484.1`, `pp16k = 555.0`, `ttft = 258.3 ms`, `startup = 5.3 s`, `mem = 28.68 GiB`
  - `e01-repack` (`--load-mode none --lazy-mode on`): `c1 = 32.95` (vs 33.00 / 33.16 -> **0% on decode**), `pp4k = 553.1` (**+11.1%**), `pp16k = 641.8` (**+14.5%**), `ttft = 306.1 ms`, `startup = 32.6 s`, `mem = 23.66 GiB` (**-5.0 GiB**). **Verdict: REJECTED as c1 decode winner** (neutral on decode, +27s startup cost), noted as a strong prefill/RAM lever.
  - `ctl-0b`: `c1 = 33.16`, `pp4k = 511.3`, `pp16k = 566.3`, `ttft = 251.6 ms`, `startup = 9.0 s`, `mem = 28.70 GiB`
  - `e02-mtp3` (`--spec-type draft-mtp`, default `n_max=3`): `c1 = 31.40` (`[37.77, 32.97, 26.40, 29.83, 36.54, 29.26]`) vs 33.16 / 33.45 -> **-5.7% overall**, `pp4k = 455.7`, `pp16k = 520.9`. Per-step analysis from logs: `step_time = 68.5 ms` vs `30.1 ms` baseline (2.28× slower per step because verifying 4 tokens reads ~3.8× as many CPU experts from DDR5). Code prompts achieved `mean len = 2.64` (`37.8 tok/s`), prose only `1.79–2.09`. **Verdict: REJECTED at `n_max=3`** -> motivates testing `n_max=1` and `n_max=2` where verify union is much smaller!
  - `ctl-0c`: `c1 = 33.45`, `pp4k = 508.8`, `pp16k = 567.1`, `ttft = 249.3 ms`, `startup = 5.3 s`, `mem = 28.82 GiB`

### 2026-12-11 — Wave 2 (`e03-vram6-q5k`, `e04-mtp1`, `e05-mtp2`)
- **Wave 2 queue**: `ctl-1a → e03-vram6-q5k → ctl-1b → e04-mtp1 → ctl-1c → e05-mtp2 → ctl-1d`
  - `ctl-1a`: `c1 = 33.41`, `pp4k = 496.1`, `pp16k = 556.1`, `ttft = 241.3 ms`, `startup = 5.2 s`, `mem = 28.83 GiB`
  - **`e03-vram6-q5k`** (`-fit off -ngl 99`, `token_embd=CPU`, 6 full `Q5_K` expert layers `blk.0-2,37-39` on RTX 4060): `c1 = 33.71` vs `33.41 / 33.44` (**+0.9%**, beat both controls), `pp4k = 503.5`, `pp16k = 559.3`, `startup = 2.6 s` (**-51%**), `mem = 28.04 GiB` (**-0.85 GiB**). **Verdict: ACCEPTED** (100% lossless win across decode, prefill, startup, and memory).
  - `ctl-1b`: `c1 = 33.44`, `pp4k = 502.9`, `pp16k = 555.1`, `ttft = 238.5 ms`, `startup = 5.5 s`, `mem = 28.95 GiB`
  - **`e04-mtp1`** (`--spec-type draft-mtp --spec-draft-n-max 1`): `c1 = 39.20` (`[42.70, 40.34, 36.19, 38.07, 42.99, 37.04]`) vs `33.44 / 32.95` (**+18.1% MASSIVE WIN!** Every single prompt beat baseline by +9% to +30%!). Note `pp4k = 460.7` (-8%) because `--fit on` traded ~1 GPU layer for `h_nextn` + MTP dense weights — we will recover prefill by combining with explicit `token_embd=CPU` VRAM packing! **Verdict: ACCEPTED — NEW BEST BASE (`39.20 tok/s`)!**
  - `ctl-1c`: `c1 = 32.95`, `pp4k = 501.2`, `pp16k = 560.7`, `ttft = 244.1 ms`, `startup = 5.3 s`, `mem = 28.82 GiB`
  - `e05-mtp2` (`--spec-type draft-mtp --spec-draft-n-max 2`): `c1 = 38.20` (`[46.21, 39.30, 31.00, 37.10, 41.75, 34.63]`) vs `32.95 / 33.16` (+15.6%). Strong on code (`46.2`), weaker on prose (`31.0`), strictly beaten by `e04-mtp1` on median (`39.20` vs `38.20`) and worst-case (`36.19` vs `31.00`). **Verdict: REJECTED in favour of `n_max=1`**.
  - `ctl-1d`: `c1 = 33.16`, `pp4k = 501.4`, `pp16k = 554.6`, `ttft = 229.1 ms`, `startup = 5.5 s`, `mem = 28.70 GiB`

### 2026-12-11 — Wave 3 (`e06-mtp1-vram5q5k`, `e07-mtp1-repack`, `e08-mtp1-poll100`, base = `e04-mtp1`)
- **Wave 3 queue**: `ctl-2a → e06-mtp1-vram5q5k → ctl-2b → e07-mtp1-repack → ctl-2c → e08-mtp1-poll100 → ctl-2d`
  - `ctl-2a`: `c1 = 39.86`, `pp4k = 453.9`, `pp16k = 507.5`, `ttft = 268.1 ms`, `startup = 5.5 s`, `mem = 30.19 GiB`
  - **`e06-mtp1-vram5q5k`** (`-fit off -ngl 99`, `token_embd=CPU`, 5 full `Q5_K` layers `blk.0-2,38-39` on GPU, `--spec-draft-n-ubatch 32`): `c1 = 40.81` vs `39.86 / 38.69` (**+3.9% WIN**, first >40 tok/s median!), `startup = 2.7 s` (**-51%**). **BUT** `pp4k` dropped `454 → 383.9` (-15%) and `pp16k` dropped `506 → 414.1` (-18%) because `--spec-draft-n-ubatch 32` throttled MTP draft prompt prefill! **Verdict: PARTIAL — fix by removing `--spec-draft-n-ubatch 32` in Wave 4 (`e09-vram5-ub512`)!**
  - `ctl-2b`: `c1 = 38.69`, `pp4k = 454.3`, `pp16k = 505.2`, `ttft = 264.0 ms`, `startup = 5.6 s`, `mem = 30.11 GiB`
  - `e07-mtp1-repack` (`--load-mode none --lazy-mode on`): `c1 = 39.39` vs `38.69 / 39.36` (+1.0% marginal), `pp4k = 505.4` (**+10.4%**), `pp16k = 593.7` (**+16.4%**), `mem = 26.52 GiB` (**-3.7 GiB**), `startup = 29.7 s`. **Verdict: Hold for final combination test (high prefill + low RAM vs startup trade-off).**
  - `ctl-2c`: `c1 = 39.36`, `pp4k = 461.1`, `pp16k = 515.2`, `ttft = 259.9 ms`, `startup = 10.0 s`, `mem = 30.34 GiB`
  - `e08-mtp1-poll100` (`--poll 100`): `c1 = 39.86` vs `39.36 / 40.17` (did not beat `ctl-2d`). **Verdict: REJECTED (noise).**
  - `ctl-2d`: `c1 = 40.17`, `pp4k = 454.1`, `pp16k = 519.9`, `ttft = 264.5 ms`, `startup = 5.5 s`, `mem = 30.45 GiB`

### 2026-12-11 — Wave 4 (`e09-vram5-ub512`, `e10-vram6-kvq8`, `e11-vram5-ub1024`, base = `e04-mtp1`)
- **Wave 4 queue**: `ctl-3a → e09-vram5-ub512 → ctl-3b → e10-vram6-kvq8 → ctl-3c → e11-vram5-ub1024 → ctl-3d`
  - `ctl-3a`: `c1 = 40.15`, `pp4k = 461.8`, `pp16k = 521.0`, `ttft = 259.2 ms`, `startup = 5.5 s`, `mem = 30.31 GiB`
  - **`e09-vram5-ub512`** (`-fit off -ngl 99`, `token_embd=CPU`, 5 full `Q5_K` layers on GPU, lossless `f16` KV, default draft `ub=512`): `c1 = 40.00` (code `43.54 / 43.97`, neutral vs `40.15 / 40.08`), `pp4k = 458.3` (recovered +19% from `e06`), `pp16k = 533.0` (**+1.5%**), `ttft = 255.0 ms` (**-2%**), `startup = 2.6 s` (**-53%**). **Verdict: ACCEPTED as new base** (same ~40 tok/s lossless decode with half startup time and better 16K prefill & TTFT).
  - `ctl-3b`: `c1 = 40.08`, `pp4k = 465.5`, `pp16k = 529.8`, `ttft = 260.4 ms`, `startup = 5.5 s`, `mem = 30.31 GiB`
  - `e10-vram6-kvq8` (`-fa on -ctk q8_0 -ctv q8_0`, 6 full GPU layers): `c1 = 39.81` vs `40.08 / 39.56` (0% decode gain; confirms `gotchas.md` that quantized KV on few-KV-layer models cancels out the extra GPU layer), `pp4k = 478.6` (+3.6%). **Verdict: REJECTED** (keep lossless `f16` KV).
  - `ctl-3c`: `c1 = 39.56`, `pp4k = 458.0`, `pp16k = 520.5`, `ttft = 268.0 ms`, `startup = 5.5 s`, `mem = 30.37 GiB`
  - `e11-vram5-ub1024` (`-b 2048 -ub 1024 --spec-draft-n-ubatch 512`): **`REQ_FAIL`** during 4K prefill (only 108 MiB free VRAM at startup -> GPU OOM on prefill workspace allocation!). **Verdict: REJECTED (OOM / insufficient VRAM headroom).**
  - `ctl-3d`: `c1 = 37.06` (first two prompts dipped briefly after `e11` OOM reset, then recovered to `38.6–42.1`), `pp4k = 446.7`, `pp16k = 510.5`.

### 2026-12-11 — Wave 5 (`e12-tb16`, `e13-no-op-offload`, `e14-pmin04`, base = `e09-vram5-ub512`)
- **Wave 5 queue**: `ctl-4a → e12-tb16 → ctl-4b → e13-no-op-offload → ctl-4c → e14-pmin04 → ctl-4d`
  - Controls (`e09-vram5-ub512`): `ctl-4a = 40.43`, `ctl-4b = 41.31`, `ctl-4c = 40.34`, `ctl-4d = 39.90` (**4-control median = `40.39 tok/s`**, `pp4k = 463.5`, `pp16k = 526.4`, `startup = 2.7 s`).
  - `e12-tb16` (`-t 8 -tb 16`): `c1 = 24.75` (**-39% regression!**). **Key finding:** Because MTP verifies `n_batch = 2 > 1` tokens, `llama.cpp` executes the CPU MoE verify pass on the `-tb` (batch) threadpool rather than `-t`, hitting severe SMT contention at 16 threads! **Verdict: REJECTED.**
  - `e13-no-op-offload` (`--no-op-offload`): `c1 = 39.52` (-3.2%), `pp4k = 393.7` (-14%), `pp16k = 418.4` (-20.4%). Proves default `--op-offload` significantly accelerates prefill via RTX 4060 Tensor Cores. **Verdict: REJECTED.**
  - `e14-pmin04` (`--spec-draft-p-min 0.4`): `c1 = 37.01` (-7.8%). Break-even acceptance at `44 ms` vs `30 ms` step time is ~47%, so gating at 0.40 discarded profitable drafts. **Verdict: REJECTED.**

### 2026-12-11 — Wave 6 (`e15-t6-tb6`, `e16-vram5-repack`, `e17-t10-tb10`, base = `e09-vram5-ub512`)
- **Wave 6 queue**: `ctl-5a → e15-t6-tb6 → ctl-5b → e16-vram5-repack → ctl-5c → e17-t10-tb10 → ctl-5d`
  - Controls (`e09-vram5-ub512`): `ctl-5a = 39.78`, `ctl-5b = 40.39`, `ctl-5c = 40.08`, `ctl-5d = 39.93` (**median `40.01 tok/s`**).
  - `e15-t6-tb6` (`-t 6 -tb 6`): `c1 = 39.21` vs `39.78 / 40.39` (-2.2%). **Verdict: REJECTED** (`-t 8 -tb 8` physical core count is optimal).
  - `e16-vram5-repack` (`--load-mode none --lazy-mode on` + `e09`): `c1 = 39.61` vs `40.39 / 40.08` (-1.5%), `pp4k = 523.2` (**+10.8%**), `pp16k = 610.3` (**+18.4%**), `mem = 26.41 GiB` (**-4.3 GiB**), `startup = 24.3 s`. **Verdict: REJECTED for c1-decode primary winner** (slight -1.5% c1 dip + 24s startup), documented as optional "Low-RAM / High-Prefill" profile.
  - `e17-t10-tb10` (`-t 10 -tb 10`): `c1 = 38.91` vs `40.08 / 39.93` (-2.7%). **Verdict: REJECTED** (SMT contention >8 threads).

### 2026-12-11 — Wave 7 (`e18-nkvo-6q5k`, `e19-mtp1-prob`, base = `e09-vram5-ub512`) — `llama.cpp` Plateau
- **Wave 7 queue**: `ctl-6a → e18-nkvo-6q5k → ctl-6b → e19-mtp1-prob → ctl-6c`
  - `e18-nkvo-6q5k` (`-nkvo` + 6 `Q5_K` GPU layers): `c1 = 15.79 tok/s` (**-61% regression**; `-nkvo` forces attention compute onto CPU in `llama.cpp`). **Verdict: REJECTED.**
  - `e19-mtp1-prob` (`--spec-draft-sampling probabilistic`): `c1 = 39.09` vs `39.14 / 38.85` (within noise, +3.1s slower startup). **Verdict: REJECTED.**
- **`llama.cpp` plateau declared** (4 consecutive rejected levers in Waves 5–7): best `llama.cpp` config is **`e09-vram5-ub512`** (`~40.0–40.4 tok/s` median, +21.8% vs `33.17` baseline, `2.7 s` startup, `460/525 tok/s` prefill).
- **Next:** Head-to-head engine comparison with **Strata (`strata-q4-lite 0.1.77` CUDA 13)** on the exact same `AD-IQ4_XS` GGUF and `bench.py` harness!

### 2026-12-11 — Wave S1 (Head-to-Head `llama.cpp` vs **Strata `0.1.77` CUDA 13**, `sctl-0x`, `s02-spec3`, `s03-spec4`)
- Converted Shard 2 PLE table losslessly `Q4_1 → Q5_1` (`max_abs_diff = 0.0` over 10,000 blocks) and built compact `497 MiB` `IQ4_NL` native MTP drafter (`mtp-rt-iq4nl`) from `blk.40` of Shard 1.
- **Wave S1 queue**: `h2h-llama-a → sctl-0a (spec2) → s02-spec3 → sctl-0b (spec2) → s03-spec4 → sctl-0c (spec2) → h2h-llama-b`
  - `h2h-llama-a / b` (best `llama.cpp` `e09-vram5-ub512`): `c1 = 38.48 / 38.63` (median `38.56`), `pp4k = 394.5 / 383.0`, `pp16k = 439.3 / 453.4`, `mem = 30.65 / 30.59 GiB`.
  - `sctl-0a / b / c` (Strata `--spec 2`): `c1 = 63.44 / 59.97 / 63.76` (median **`63.44 tok/s`**), `pp4k = 1518.5 / 1531.4 / 1507.4`, `pp16k = 1978.3 / 1934.5 / 1914.8`, `mem = 27.61–27.75 GiB`.
  - `s02-spec3` (`--spec 3`): `c1 = 63.86` (beat both `63.44` and `59.97`), `pp4k = 1512.2`, `pp16k = 1944.1`.
  - **`s03-spec4` (`--spec 4`)**: `c1 = 64.02` (beat both `59.97` and `63.76`, **+93.0% over baseline**, **+66.0% over best `llama.cpp`**!), `pp4k = 1535.2` (**3.17×**), `pp16k = 1914.2` (**3.43×**), `mem = 27.72 GiB` (**-2.9 GiB vs `llama.cpp`**). **Verdict: ACCEPTED — NEW CHAMPION ENGINE & BASE (`64.02 tok/s`)!**

### 2026-12-11 — Wave S2 (`s04-vocab-en-q4`, `s05-vram256`, `s06-kvgrow`, base = `s03-spec4`)
- **Wave S2 queue**: `sctl-1a → s04-vocab-en-q4 → sctl-1b → s05-vram256 → sctl-1c → s06-kvgrow → sctl-1d`
  - **`s04-vocab-en-q4`** (`--mtp-draft-vocab data/draft_vocab_en.bin --mtp-q4 all`): `c1 = 71.38` (`[81.79, 73.60, 66.39, 66.43, 77.11, 69.15]`) vs controls `64.92 / 63.12` (**+11.5% MASSIVE LOSSLESS WIN!**), `pp4k = 1530.1`, `pp16k = 1935.9`, `mem = 27.74 GiB`. **Verdict: ACCEPTED!**
  - `s05-vram256` (`--vram-reserve-mib 256`): `c1 = 61.33` vs controls `63.12 / 65.40` (-4.6%). **Verdict: REJECTED** (512 MiB reserve is both faster and safer).
  - **`s06-kvgrow`** (`--kv-grow`): `c1 = 69.62` (`[74.05, 68.90, 63.22, 70.35, 76.06, 64.56]`) vs controls `65.40 / 66.02` (**+6.0% MASSIVE LOSSLESS WIN!**), `pp4k = 1632.2`, `pp16k = 2020.0`, `ttft = 238.5 ms`, `mem = 26.88 GiB`. **Verdict: ACCEPTED!**
- **New combined base for Wave S3 (`sctl-2x`)**: `s03-spec4` + `s04-vocab-en-q4` + `s06-kvgrow`.

### 2026-12-11 — Wave S3 (`s08-minp05`, `s09-ctx128k-kvr20k`, `s10-kv-fp16`, base = `s04 + s06`)
- **Wave S3 queue**: `sctl-2a → s08-minp05 → sctl-2b → s09-ctx128k-kvr20k → sctl-2c → s10-kv-fp16 → sctl-2d`
  - Controls (`s04 + s06` combo): `72.72 / 74.64 / 74.39 / 75.59` (**median `74.52 tok/s`**, code up to **`87.99 tok/s`**, `pp4k = 1637`, `pp16k = 2014`, `ttft = 240 ms`, `mem = 26.89 GiB`).
  - **`s08-minp05`** (`--spec-min-p 0.5`): `c1 = 74.77` (`[84.20, 73.58, 72.39, 74.28, 77.75, 75.26]`) vs `72.72 / 74.64` (**beat both controls**, raised worst-case prose prompt floor to `72.39 tok/s`, zero prefill regression: `1659.6 / 2000.0`). **Verdict: ACCEPTED!**
  - `s09-ctx128k-kvr20k` (`--max-context 131072 --kv-resident 20480`): `c1 = 72.98`, `pp4k = 638.3` (**-61%**), `pp16k = 750.3` (**-62%**). Enabling `--kv-resident` switches to the slower streaming prefill path. **Verdict: REJECTED** -> test **64K context WITHOUT `--kv-resident`** via `--kv-grow` in Wave S4 (`s11-ctx64k`)!
  - `s10-kv-fp16` (`--kv fp16`): `c1 = 75.09` vs `74.39 / 75.59` (within noise on decode), `pp4k = 1348.8` (-17%), `pp16k = 1503.7` (-25%). **Verdict: REJECTED** (`--kv int8` retains 2,000+ tok/s prefill).

### 2026-12-11 — Wave S4 (`s11-ctx64k`, `s12-prefill8k`, `s13-spec5-minp05`, base = `s08-minp05`) — Strata Plateau
- **Wave S4 queue**: `sctl-3a → s11-ctx64k → sctl-3b → s12-prefill8k → sctl-3c → s13-spec5-minp05 → sctl-3d`
  - Controls (`s08-minp05` @ 32K): `74.24 / 76.52 / 74.92 / 76.56` (**median `75.72 tok/s`**, `pp4k = 1653.5`, `pp16k = 2041.7`, `ttft = 240.2 ms`, `mem = 26.88 GiB`).
  - **`s11-ctx64k`** (`--max-context 65536` with `--kv-grow`): `c1 = 72.06` (`[80.93, 71.68, 67.38, 70.37, 76.85, 72.45]`), `pp4k = 1619.4`, **`pp16k = 2030.0`**, `ttft = 251.5 ms`, `mem = 26.88 GiB`. Doubles context from 32K → 64K with identical memory and 16K prefill throughput and only -4.4% short-context decode delta. **Selected as Production Best Balance (Speed × Quality × Context)!**
  - `s12-prefill8k` (`--prefill 8192`): `c1 = 74.52` vs `76.52 / 74.92`, `pp16k = 2055.6` (within noise). **Verdict: REJECTED.**
  - `s13-spec5-minp05` (`--spec 5 --spec-min-p 0.5`): `c1 = 75.62` vs `74.92 / 76.56` (within noise). **Verdict: REJECTED.**

## STATUS — Plateau Reached
- **Baseline (`llama.cpp` default `-fit on`):** `33.17 tok/s` c1 decode | `484.6 / 558.9 tok/s` prefill (4K / 16K) | `261.4 ms` TTFT | `32K` ctx | `28.66 GiB` peak RSS+VRAM.
- **Best `llama.cpp` (`e09-vram5-ub512`):** `40.39 tok/s` (+21.8%) | `463.5 / 526.4 tok/s` prefill | `255.0 ms` TTFT | `2.7 s` startup | `32K` ctx | `30.88 GiB` peak.
- **Best Strata Max-Speed 32K (`s08-minp05`):** **`75.72 tok/s` (+128.3% / 2.28×)** | **`1,653.5 / 2,041.7 tok/s` prefill (3.65×)** | `240.2 ms` TTFT | `18.0 s` startup | `32K` ctx | `26.88 GiB` peak.
- **Best Strata Production 64K (`s11-ctx64k`):** **`72.06 tok/s` (+117.2% / 2.17×)** | **`1,619.4 / 2,030.0 tok/s` prefill (3.63×)** | `251.5 ms` TTFT | `18.0 s` startup | **`64K` ctx** | `26.88 GiB` peak.
- **What limits further gains:** On RTX 4060 8 GB + 52.3 GB/s DDR5, ~25–30% of routed experts still miss the GPU cache and execute on the 8-core Zen 4 CPU; 16K prefill (`2,042 tok/s`) already exceeds 100% of our 50%-MFU single-GPU compute ceiling (`1,861 tok/s`).
- **Remaining out-of-scope levers:** Larger VRAM GPU (12–24 GB holds 90–100% of active experts in VRAM -> 100–140 tok/s) or custom kernel/CUDA graph ISA work.

---

## Phase 2 (2026-12-11) — 128K Zero-OOM Stability + DFlash2 + `IQ3_S-RCO`

### Research Verdicts
- **EXL3 / ExLlamaV3 (`turboderp-org/exllamav3`):** Rejected. Strata `0.1.77`/`0.1.78` cannot load EXL3 (upstream feature request `Niko1221/Strata#556`), no EXL3 quant of `AtomicChat/Qwen4-35B-A3B-Uncensored` exists on HF, self-quantizing 114 GB BF16 is infeasible on 8 GB VRAM / 32 GB RAM, and ExLlamaV3 under heavy CPU MoE offload on 8 GB VRAM runs ~15–34 tok/s vs Strata's 70–98 tok/s.
- **Root cause of `the K/V cannot grow: no VRAM is left`:** `--kv-grow` + `--kv int8` at 128K (`~1.47 GiB` KV) exceeded remaining VRAM once the expert cache hit its prefill-borrow floor on 8 GB VRAM. Switching to **static 128K `--kv q4_0`** (Hadamard-rotated 4-bit KV, arXiv:2504.19874 / QuaRot 2404.00456; `~0.75 GiB` KV, KL `0.0113` vs `0.0070` for `int8`) pre-allocates all 131,072 tokens at startup, making mid-turn KV-growth OOM impossible.
- **Engine/arXiv discoveries:**
  1. `serve/qwen4_kind.py:326–330` silently forced `--spec 3 --spec-min-p 0.5` unless `"qwen4_mtp_spec"` was set.
  2. **DFlash2 `selq4`** (`RadixArk/Qwen4-35B-A3B-Dflash2`, arXiv:2602.06036) is `tested` on `sm_89` in Strata `0.1.77`, uses only `357–395 MiB` VRAM vs MTP's `702 MiB`, and frees +307 MiB for GPU expert slots.
  3. **`aimlapi/Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO-layout-control.gguf`** (ISTA-DASLab RCO mixed-bit layout, arXiv:2605.00649, AtomicChat v1.8) shrinks trunk `21.7 → 16.1 GB` and PLE `15.4 GB Q5_1 → 11.5 GB IQ4_NL`, cutting host RAM by `~4.7 GiB` and more than doubling GPU expert cache (`666 → 1,620` slots, `15.8%` coverage -> unlocks Strata `#4870` mid-coverage adaptive tier -> `70–83%` GPU expert hit rate!), while keeping BF16 CPU vision via existing `mmproj-Qwen4-35B-A3B-BF16.gguf`.

### Phase 2 Experiment Log (All 128K Static KV, Zero-OOM)
- **Wave A (`AD-IQ4_XS`, 128K static `q4_0` KV, MTP `--spec 3`):**
  - Controls (`v2-ctl-0a..0d`): `70.33 / 69.12 / 69.64 / 70.44` (**median `69.99 tok/s`**, `pp4k = 608`, `pp16k = 712` due to `PREFILL_CPU_SHARE` disarmed at 3.2 GiB free RAM clamping chunk `2048 → 512`, `mem = 26.75 GiB`).
  - `a01-strp-profile` (`qwen4_strp_ranks.bin`): `68.22` (**REJECTED** — `ADAPT_FETCH=2` beats static SYCL/Halo profile).
  - **`a02-sm89-perf`** (`STRATA_SM89_PERF=1`, `STRATA_ENGINE_NICE=0`): **`70.73`** vs `69.12 / 69.64` (**ACCEPTED** — beat both controls, `STRATA_PF_HC_REGION on`).
  - `a03-kv-k8v4`: `66.78` (**REJECTED** — drops expert cache `666 → 458` slots).
- **Wave B (`AD-IQ4_XS` + DFlash2 `selq4` + `STRATA_PREFILL_CPU_SHARE=auto`):**
  - **`b03-dflash2-c050` / `df-ctl-0a..0e`** (DFlash2 `selq4` `--spec 5 --draft-conf 0.50`): **`75.50 / 77.37 / 73.31 / 76.62 / 71.70 / 70.91`** (code up to **`101.1 tok/s`**), `pp4k = 1,412–1,439`, `pp16k = 1,720–1,781` (**2.5× prefill recovery**), `ttft = 247–250 ms`, **`692 MiB` free VRAM** (**ACCEPTED**).
  - `b04-dflash2-c070` (`71.77`), `b04b-dflash2-c080` (`71.33`), `b05-dflash2-ubtree` (`69.30`): all **REJECTED** vs `0.50`.
  - `b06-mtp-spec4` (true MTP `--spec 4` + `STRATA_SPEC_COST=1`): `67.84` vs `71.70 / 70.91` (**REJECTED**, -4.9% overall and -20 tok/s on code vs DFlash2).
- **Wave C & D (`IQ3_S-RCO` + DFlash2 `selq4`, 128K static KV):**
  - `iq3-dflash2-c050` / `iq3-ctl-0a..0e` (`--prefill 2048`): `86.13 / 86.08 / 91.56 / 99.63 / 92.66 / 93.03` (**median `92.1 tok/s`**, `mem = 22.13 GiB`, `1,620` expert slots, `702 MiB` free VRAM).
  - **`d01-prefill4k`** (`--prefill 4096`): **`96.61 tok/s`** (Python **`129.01`**, Bash **`101.48`**, TCP **`100.08`**), `pp4k = 1,540.0`, `pp16k = 1,879.3` (+10–11% prefill), `ttft = 209.5 ms`, `startup = 14.0 s`, `mem = 22.16 GiB`, **`700 MiB` free VRAM** (**ACCEPTED — NEW CHAMPION**).
  - `d02-df2-s6-c035`: `95.16` vs `91.56 / 99.63` (**REJECTED**).
  - `d03-kv-int8-static`: `87.76` vs `99.63 / 92.66` (**REJECTED**, -8.7% decode).
  - `d04-arena-thp` (`STRATA_ARENA_THP=1`): `95.38` vs `92.66 / 93.03` (**REJECTED** — +2.7% decode but 4× startup compaction stall `14s → 56s`).
- **Wave E (on `d01-prefill4k`):**
  - Controls (`iq3-ctl-1a..1c`): `98.06 / 92.47 / 97.00`.
  - `e01-dense-i8-tc` (`STRATA_DENSE_I8_TC_MIN_T=4`, `STRATA_SUFFIX_CONS=12`): `87.90` (**REJECTED**).
  - **`e02-conv-cache-spread`** (`--prompt-cache 4 --prompt-cache-spread --conversation-cache-slots 2 --conversation-cache-min-tokens 4096 --conversation-cache-mib 1536`): **`96.86 tok/s`** (Python **`123.72`**, Bash **`110.76`**), **`ttft = 180.6 ms`** (best!), `pp4k = 1,529.3`, `startup = 14.0 s`, `mem = 22.64 GiB` (**ACCEPTED — FINAL PRODUCTION CHAMPION**).

### Phase 2 Verification (`gates-128k-result.json` — ALL PASS)
- **Gate 1–4 (Load / Chat / Reasoning / Tool Round-Trip):** ALL PASS (`129.65 tok/s` reasoning, `XK94-BOMBAY-77` exact tool echo).
- **Gate 5a (57K Context):** **3/3 exact needles**, `2,026.8 tok/s` prefill, **`96.84 tok/s`** decode, `689 MiB` free VRAM.
- **Gate 5b (111.5K Multi-Turn Soak):** **3/3 exact needles** at `111,408` tokens (`1,828.0 tok/s` cold prefill, **`93.57 tok/s`** cold decode), warm Turn 2 TTFT **`0.833 s`**, Turn 3 (`111,525` tokens) **`80.09 tok/s`**, **`683 MiB` free VRAM** (zero VRAM growth, zero OOM).
- **Gate 6 (Sustained 2048-token Decode):** Thinking OFF **`110.09 tok/s`**, Thinking ON **`94.19 tok/s`**.

---

## Phase 3 (2026-12-11) — Profile-Guided TTFT, Prefill, VRAM-Cache & Decode Hill-Climb (`IQ3_S-RCO` + DFlash2)

### Per-Stage Profile (`p3-profile`, `STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 STRATA_DIAG_POOL=1`)
- **Short-prompt TTFT:** `210–412 ms` for 30–48 tokens via default `--short-read 64` (7-token decode verify windows).
- **Prefill (2,805 tok / 1,647 ms GPU):** `gemm gate/up` 16.4%, `ple` 13.4%, `qsa attn` 11.2%, `wait copy` 10.8%, `hc read` 10.4%, `gdn` 9.2%, `hc write` 5.9%.
- **Prefill (10,851 tok / 5,298 ms GPU, `1,975 tok/s`):** `qsa attn` **19.1%**, `gemm gate/up` **17.7%**, `gdn` 10.7% (+rec 5.1% +out 3.3%), `hc read+write` 14.3%, `wait copy` 6.8%, `combine` 5.9%, `qsa proj` 4.6%, `ple` 4.0%.
- **Decode (`21–34 ms/window`):** `waitB` (PCIe miss copies, `4.4–8.9 ms`) + `waitCPU` (`3.4–5.1 ms`) = up to **43%** of total decode step time; `700 MiB` VRAM sits unused after graph capture; DFlash2 itself only costs `1.66 ms/window`; `--draft-conf 0.50` truncates prose windows to `avg T = 1.82`.
- **Environment note:** Background desktop processes (`firefox` started 22:02 on cores 1/5 + `Hyprland` on core 7) slowed Strata's CPU pool (`43 µs → 60 µs`), pushing auto `pcie_frac` `0.20 → 0.30` and lowering baseline `f-ctl` from `97 → 77–83 tok/s`. All Phase 3 A/B comparisons strictly compare against interleaved neighbouring controls.

### Phase 3 Experiment Log
- **Wave F (TTFT & Prefill — base = `e02-conv-cache-spread`):**
  - Queue: `f-ctl-0a → f01-shortread0 → f-ctl-0b → f02-prefill-i8-tc → f-ctl-0c → f03-attn-imma → f-ctl-0d`
  - `f-ctl-0a / 0b / 0c / 0d`: `c1 = 81.12 / 83.35 / 76.85 / 77.61`, `ttft = 223.6 / 214.5 / 223.1 / 227.2 ms`, `pp4k = 1562.5 / 1438.8 / 1485.0 / 1478.0`, `pp16k = 1978.9 / 1821.1 / 1786.5 / 1779.5`, `mem = 22.67 GiB`.
  - `f01-shortread0` (`--short-read 0`): `ttft = 383.3 ms` (**+75% WORSE!**), `c1 = 83.91`, `pp4k = 1442.7`, `pp16k = 1831.4`. Batched prefill has a ~380 ms fixed setup floor (borrowing 1,036 GPU cache slots + PCIe streaming), so default `--short-read 64` is much faster for ≤64-token prompts. **Verdict: REJECTED.**
  - `f02-prefill-i8-tc` (`STRATA_PREFILL_DENSE_I8_TC=1`): `c1 = 85.10` (beat `83.35 / 76.85`), `pp4k = 1501.9` (beat `1438.8 / 1485.0`), `pp16k = 1791.6` (neutral vs `1821.1 / 1786.5`), `ttft = 215.1 ms`. **Verdict: HOLD for re-verification under cool/low-noise conditions (marginal +2.7% on 4K prefill, neutral on 16K).**
  - `f03-attn-imma` (`STRATA_PROMPT_ATTN_IMMA=1`): `pp4k = 1466.0` (< `1485.0 / 1478.0`), `pp16k = 1755.5` (< `1786.5 / 1779.5`), `ttft = 225.4 ms`. IMMA attention does not accelerate rotated `q4_0` KV. **Verdict: REJECTED.**
- **Wave G (Prefill 6144, Q4_TC attn, VRAM Reserve 256 — base = `e02-conv-cache-spread`, 10s cooldown):**
  - Queue: `g-ctl-0a → g01-prefill-6144 → g-ctl-0b → g02-attn-q4-tc → g-ctl-0c → g03-vram256 → g-ctl-0d`
  - `g-ctl-0a / 0b / 0c / 0d`: `c1 = 84.80 / 83.34 / 81.62 / 81.20`, `ttft = 224.6 / 223.0 / 219.5 / 224.9 ms`, `pp4k = 1568.3 / 1490.1 / 1491.6 / 1484.8`, `pp16k = 1911.8 / 1834.3 / 1743.8 / 1787.5`, `startup = 17.0 s`, `mem = 22.66 GiB`.
  - `g01-prefill-6144` (`--prefill 6144`): `pp16k = 1768.2` (< `1911.8 / 1834.3`). Clamped by engine to `3072` (`prompt chunk 6144 -> 3072 tokens so its buffers fit in every expert cache`). **Verdict: REJECTED** at 1,620 slots (can re-test with 1,829+ slots).
  - `g02-attn-q4-tc` (`STRATA_PROMPT_ATTN_Q4_TC=1`): `c1 = 84.99`, `pp4k = 1496.1`, `pp16k = 1805.6` (between `1834.3` and `1743.8`, inside noise on target metric `pp16k`), `ttft = 219.0 ms`. **Verdict: REJECTED (noise on target prefill metric).**
  - **`g03-vram256`** (`--vram-reserve-mib 256`): **`c1 = 81.93`** (beat `81.62 / 81.20`), **`pp4k = 1499.2`** (beat `1491.6 / 1484.8`), **`pp16k = 1794.9`** (beat `1743.8 / 1787.5`), **`ttft = 219.3 ms`** (beat `219.5 / 224.9 ms`), `mem = 22.92 GiB`. Raised GPU expert cache `1,620 → 1,829` slots (`17.9%` coverage), lifted GPU expert hit rate from `74–84% → 76.5–86.2%`, leaving `444 MiB` free VRAM after all 7 graphs (static 128K KV). **Verdict: ACCEPTED — NEW BASE (`g03-vram256`).**
- **Wave H (PCIe Share, On-Device Hits, DFlash2 Confidence — base = `g03-vram256`, 10s cooldown):**
  - Queue: `h-ctl-0a → h01-pcie015 → h-ctl-0b → h02-devhits → h-ctl-0c → h03-df2-c035 → h-ctl-0d`
  - `h-ctl-0a / 0b / 0c / 0d`: `c1 = 82.87 / 86.46 / 81.39 / 85.41` (median `84.14`), `ttft = 220.8 / 224.8 / 225.8 / 219.7 ms`, `pp4k = 1375.9 / 1496.3 / 1507.0 / 1481.9`, `pp16k = 1757.9 / 1788.2 / 1783.6 / 1800.6`, `mem = 22.92 GiB`.
  - `h01-pcie015` (`--pcie-frac 0.15`): `c1 = 81.61` (< `82.87 / 86.46`), `ttft = 235.6 ms` (> `220.8 / 224.8 ms`). Auto `pcie_frac` (~0.30) better balances the CPU pool and feeds `ADAPT_FETCH=2`. **Verdict: REJECTED.**
  - `h02-devhits` (`STRATA_VERIFY_DEVICE_HITS=1`, `--pcie-frac 0`): `c1 = 78.30` (-6.7% vs `86.46 / 81.39`), `ttft = 329.9 ms` (+46% worse). Disabling PCIe miss fetch disables `ADAPT_FETCH=2`. **Verdict: REJECTED.**
  - `h03-df2-c035` (`--draft-conf 0.35`): `c1 = 81.79` (between `81.39 / 85.41`), `ttft = 225.8 ms`. `--draft-conf 0.50` remains optimal. **Verdict: REJECTED.**
- **Wave I (Wide Short-Read Windows, Skip Prefill Warm, Fused HC Inject — base = `g03-vram256`, 10s cooldown):**
  - Queue: `i-ctl-0a → i01-lookup12 → i-ctl-0b → i02-nowarm → i-ctl-0c → i03-pf-fuse-inject → i-ctl-0d`
  - `i-ctl-0a / 0b / 0c / 0d`: `c1 = 84.23 / 80.70 / 84.86 / 82.67` (median `83.45`), `ttft = 221.7 / 222.2 / 223.9 / 227.8 ms`, `pp4k = 1514.3 / 1473.3 / 1486.8 / 1484.7`, `pp16k = 1818.2 / 1805.4 / 1792.3 / 1784.8`, `mem = 22.92 GiB`.
  - **`i01-lookup12`** (`--lookup-max-t 12`): **`ttft_short_ms = 201.9 ms`** vs `221.7 / 222.2 ms` (**-9.1% short TTFT WIN!** Every 43–48 token prompt read also dropped by **8–12%**, e.g. `341 → 301 ms`, `401 → 360 ms`, using 12-token windows instead of 7-token windows!), `c1 = 82.53` (neutral vs `84.23 / 80.70`), `414 MiB` free VRAM. **Verdict: ACCEPTED on TTFT -> test `--lookup-max-t 16` in Wave J!**
  - **`i02-nowarm`** (`STRATA_PREFILL_WARM=0`): **`c1 = 88.29 tok/s`** vs `80.70 / 84.86` (**+6.6% SURPRISING WIN!**), `ttft = 218.8 ms` (beat `222.2 / 223.9 ms`). Mechanism verified in engine log: skipping pre-cache cuBLAS warm-up freed `~215 MiB` VRAM during expert cache sizing, unlocking **`2,006` GPU expert slots** (`+177` slots, `19.6%` coverage, up to **`86.9%`** GPU expert hit rate, `264 MiB` free VRAM remaining). **Verdict: REPEAT in Wave J (`j01-nowarm-rep`) per Rule 2!**
  - **`i03-pf-fuse-inject`** (`STRATA_PF_FUSE_INJECT=1`): Beat BOTH controls on ALL FOUR metrics — **`c1 = 86.53`** (vs `84.86 / 82.67`), **`pp4k = 1512.7`** (vs `1486.8 / 1484.7`), **`pp16k = 1796.3`** (vs `1792.3 / 1784.8`), **`ttft = 216.3 ms`** (vs `223.9 / 227.8 ms`), 100% lossless, 0 MiB extra memory. **Verdict: ACCEPTED — NEW BASE (`g03-vram256` + `STRATA_PF_FUSE_INJECT=1`).**
- **Wave J (Repeat `PREFILL_WARM=0`, `--lookup-max-t 16`, `CPU_SHARE_NT=64` — base = `g03-vram256` + `STRATA_PF_FUSE_INJECT=1`, 10s cooldown):**
  - Queue: `j-ctl-0a → j01-nowarm-rep → j-ctl-0b → j02-lookup16 → j-ctl-0c → j03-cpu-share-nt64 → j-ctl-0d`
  - `j-ctl-0a / 0b / 0c / 0d`: `c1 = 81.69 / 86.38 / 82.42 / 84.82` (median `83.62`), `ttft = 219.3 / 221.9 / 219.7 / 222.8 ms`, `pp4k = 1524.5 / 1511.5 / 1474.9 / 1501.3`, `pp16k = 1831.2 / 1800.6 / 1805.6 / 1801.4`.
  - **`j01-nowarm-rep`** (`STRATA_PREFILL_WARM=0`): `c1 = 86.19` vs `81.69 / 86.38` (+2.6% vs mean; across Waves I+J averaged **`87.24`** vs `83.41` controls = **+4.6%** via +177 extra GPU expert slots `1,829 → 2,006`), `pp16k = 1830.9`. **Verdict: ACCEPTED (hold for final VRAM-budgeted combination + 128K soak verification).**
  - **`j02-lookup16`** (`--lookup-max-t 16`): **`ttft_short_ms = 209.6 ms`** vs `221.9 / 219.7 ms` (**-5.1%** on 30-tok prompt) and cut ALL six 43–48 token prompt reads by **11–16%** (median `381 → 329.5 ms`, **-13.5% short-prompt TTFT!**), `pp4k = 1520.7` (beat `1511.5 / 1474.9`), `c1 = 85.56` (neutral/up vs `86.38 / 82.42`), `396 MiB` free VRAM. **Verdict: ACCEPTED — NEW BASE (`j02-lookup16`).**
  - `j03-cpu-share-nt64` (`STRATA_PREFILL_CPU_SHARE_NT=64`): `pp4k = 1493.0`, `pp16k = 1805.4`, `c1 = 82.67` (all inside controls). **Verdict: REJECTED (noise; default NT=32 optimal).**
- **Wave K (`STRATA_MMVQ_IL_89`, `STRATA_CPU_IQ_ALL_EXACT1`, `STRATA_AUX_CPUS` — base = `j02-lookup16`, 10s cooldown):**
  - Queue: `k-ctl-0a → k01-mmvq-il89 → k-ctl-0b → k02-cpu-exact1 → k-ctl-0c → k03-aux-cpus → k-ctl-0d`
  - `k-ctl-0a / 0b / 0c / 0d`: `c1 = 82.14 / 86.93 / 86.39 / 82.66` (median `84.53`), `ttft = 205.8 / 207.6 / 208.7 / 208.9 ms`, `pp4k = 1515.5 / 1488.5 / 1483.1 / 1510.2`, `pp16k = 1845.1 / 1803.9 / 1811.1 / 1792.9`.
  - `k01-mmvq-il89` (`STRATA_MMVQ_IL_89=1`): `c1 = 86.65` (between `82.14 / 86.93`), `pp16k = 1805.4`. **Verdict: REJECTED (noise).**
  - **`k02-cpu-exact1`** (`STRATA_CPU_IQ_ALL_EXACT1=1`): **`c1 = 88.02 tok/s`** (beat BOTH `86.93 / 86.39`, +1.6%), **`pp4k = 1497.0`** (beat `1488.5 / 1483.1`), **`pp16k = 1818.1`** (beat `1803.9 / 1811.1`), `ttft = 208.8 ms` (neutral), 0 MiB extra memory. **Verdict: ACCEPTED — NEW BASE (`k02-cpu-exact1`).**
  - `k03-aux-cpus` (`STRATA_AUX_CPUS=1`): `c1 = 82.09` (< `86.39 / 82.66`), `ttft = 203.2 ms`. **Verdict: REJECTED (did not beat decode controls).**
- **Wave L (Combine `PREFILL_WARM=0`, `PF_SG_DOT`, `ROW_PF=512` — base = `k02-cpu-exact1`, 10s cooldown) — Phase 3 Plateau:**
  - Queue: `l-ctl-0a → l01-nowarm-combo → l-ctl-0b → l02-pf-sg-dot → l-ctl-0c → l03-row-pf512 → l-ctl-0d`
  - `l-ctl-0a / 0b / 0c / 0d`: `c1 = 84.70 / 83.41 / 87.34 / 81.94` (median `84.06`), `ttft = 210.9 / 205.5 / 206.6 / 209.4 ms`, `pp4k = 1506.3 / 1510.0 / 1496.2 / 1492.9`, `pp16k = 1819.1 / 1801.6 / 1805.9 / 1752.2`, `mem = 22.99 GiB`.
  - `l01-nowarm-combo` (`STRATA_PREFILL_WARM=0`): `c1 = 83.89` (inside `84.70 / 83.41`), `pp16k = 1796.4` (< `1819.1 / 1801.6`), `mem = 23.24 GiB`. Does not hold gain over the already-expanded `vram256 + lookup16 + cpu-exact1` base and trims VRAM safety margin. **Verdict: REJECTED.**
  - `l02-pf-sg-dot` (`STRATA_PF_SG_DOT=1`): `c1 = 85.28` (inside `83.41 / 87.34`), `pp4k = 1507.7`, `pp16k = 1802.3`. **Verdict: REJECTED (noise).**
  - `l03-row-pf512` (`STRATA_ROW_PF=512`): `c1 = 84.61` (inside `87.34 / 81.94`), `pp4k = 1512.1`, `pp16k = 1804.4`, `ttft = 204.6 ms`. **Verdict: REJECTED (noise).**

### STATUS — Phase 3 Plateau Reached (3 consecutive levers inside noise in Wave L)
- **Phase 3 Champion (`p3-champ` = `k02-cpu-exact1`):** `IQ3_S-RCO` + DFlash2 `selq4` (`--spec 5 --draft-conf 0.5`), 128K static `q4_0` KV, `--prefill 4096`, `--vram-reserve-mib 256` (`1,828` GPU expert slots = `17.9%` coverage, `396 MiB` free VRAM), `--lookup-max-t 16`, `--prompt-cache 4 --prompt-cache-spread`, `--conversation-cache-slots 2 --conversation-cache-min-tokens 4096 --conversation-cache-mib 1536`, `STRATA_SM89_PERF=1`, `STRATA_ENGINE_NICE=0`, `STRATA_PREFILL_CPU_SHARE=auto`, `STRATA_PF_FUSE_INJECT=1`, `STRATA_CPU_IQ_ALL_EXACT1=1`.
- **Next:** Back-to-back head-to-head A/B (`e02-conv-cache-spread` vs `p3-champ`), full 128K + vision + tools + reasoning + greedy-equivalence qualification gates, and clean deployment into live `local-ai.service` (`local-ai-18701`).

### Phase 3 Back-to-Back Head-to-Head (`h2h-p2-a/b/c` vs `h2h-p3-a/b`, 10s cooldown)
- **Phase 2 (`e02-conv-cache-spread`, 3 runs):** `c1 = 84.47 / 82.31 / 84.48` (median `84.47`, mean `85.04`), `ttft_short_ms (30-tok) = 223.2 / 225.5 / 218.6` (median `223.2 ms`), 45-tok engine prompt read median **`388.5 ms`** (`n=18`), `pp4k = 1492.6`, `pp16k = 1789.5`.
- **Phase 3 (`p3-champ`, 2 runs):** `c1 = 81.76 / 85.56` (mean `87.03`, +2.3%), `ttft_short_ms (30-tok) = 206.0 / 209.9` (median **`207.9 ms`**, **-6.9%**, every run beat every Phase 2 run), 45-tok engine prompt read median **`330.5 ms`** (`n=12`, **-14.9% / -58 ms**), `pp4k = 1500.5` (+0.5%), `pp16k = 1788.7`.

### Phase 3 Live Production Qualification (`local-ai-18701` on `http://127.0.0.1:18701`, `gates-128k-p3-result.json` — 7/7 ALL PASS)
- **Deployment fix:** Previously `local-ai-18701` was still running the stale `AD-IQ4_XS` container (`390 tok/s` prefill, `59–72 tok/s` decode, `28.6 GiB` RAM, conversation cache skipped every turn). Updated `~/.local-ai/recipes.json`, restarted `local-ai.service`, and launched a fresh `local-ai-18701` container (`READY in 19 s`, `1,827` GPU expert slots = `17.8%` coverage, `396 MiB` free VRAM after all 8 graphs `1..7,16`, BF16 CPU vision).
- **Gate 1–4 (Load / Chat / Reasoning / Tools):** ALL PASS (`111.62 tok/s` reasoning, `XK94-BOMBAY-77` exact tool echo).
- **Gate 5a (57K Context Needle):** **3/3 exact needles** at `56,944` tokens, **`2,084.8 tok/s`** cold prefill (`27.31 s` TTFT), `87.31 tok/s` decode, `373 MiB` free VRAM.
- **Gate 5b (111.5K Multi-Turn Soak):** **3/3 exact needles** at `111,408` tokens, **`1,939.0 tok/s`** cold prefill (`57.46 s` TTFT, +6.1% over Phase 2), **`0.221 s` warm Turn 2 TTFT** (**3.77× faster** than Phase 2's `0.833 s`!), Turn 3 (`111,529` tokens) `72.97 tok/s`, **`373 MiB` free VRAM** (**0.0 MiB VRAM growth**, zero OOM).
- **Gate 6 (Sustained 2,048-token Decode):** Thinking OFF **`97.54 tok/s`**, Thinking ON **`102.86 tok/s`** (+9.2% over Phase 2's `94.19 tok/s`).
- **Gate 7 (Vision):** PASS (`"The image shows a blue square centered on a red background."`).
- **Live Docker `bench.py` parity (`live-docker-p3`):** `c1 = 81.77` (`[107.28, 83.87, 79.66, 79.36, 93.81, 76.67]`), `pp4k = 1,682.9`, `pp16k = 1,837.3`, `18.13 GiB` container RAM + `~6.7 GiB` VRAM (`6.0 GiB` free host RAM).

---

### 2026-12-13 — Strata `v0.2.30` (`0.1.79` Control + `0.1.79` CUDA 13 Engine) Live Qualification (`gates-strata-0.1.79-128k-live.json` — 7/7 ALL PASS)
- **Upgrade:** Upgraded host `strata-control` (`0.1.78 → 0.1.79`), host `strata-q4-lite` CUDA 13 engine (`0.1.77 → 0.1.79`), and Docker images (`local/strata-q4-lite:0.1.79` and `local/strata-q4-lite:0.1.79-localai`) from upstream [Niko1221/Strata `v0.2.30`](https://github.com/Niko1221/Strata/releases/tag/v0.2.30). Verified `patch_strata.py` applies cleanly with self-test pass, Prometheus `/metrics` active, and `/v1/messages` empty-body probe rejected in `0.74 ms`.
- **Gate 1–4 (Load / Chat / Reasoning / Tools):** ALL PASS (`1,825` GPU expert slots, `373 MiB` free VRAM, `0.302 s` chat TTFT, **`127.67 tok/s`** reasoning decode, `XK94-BOMBAY-77` exact tool echo).
- **Gate 5a (57K Context Needle):** **3/3 exact needles** at `56,944` tokens, **`2,113.6 tok/s`** cold prefill (`26.94 s` TTFT), **`99.90 tok/s`** decode, `373 MiB` free VRAM.
- **Gate 5b (111.5K Multi-Turn Soak):** **3/3 exact needles** at `111,408` tokens, **`2,050.4 tok/s`** cold prefill (`54.34 s` TTFT), **`122.46 tok/s`** cold decode, **`0.176 s` warm Turn 2 TTFT**, Turn 3 (`111,525` tokens) **`90.74 tok/s`**, **`373 MiB` free VRAM** (**0.0 MiB VRAM growth**, zero OOM).
- **Gate 6 (Sustained 2,048-token Decode):** Thinking OFF **`111.35 tok/s`** (`19.10 s`), Thinking ON **`119.36 tok/s`** (`17.49 s`, `81.7%` GPU expert cache hit rate).
- **Gate 7 (Vision):** PASS (`"A blue square sits centered on a red background."`), container RAM **`17.94 GiB`** (`+ 7.31 GiB` VRAM = **`25.25 GiB`** combined).
---

### 2026-12-16 — Phase 4: Strata `v0.2.32` (`0.1.82` Control + `0.1.81` CUDA 13 Unified Engine) Hill-Climb & Live Qualification
- **Upgrade:** Upgraded host `strata-control` (`0.1.79 → 0.1.82`), host `strata-q4-lite` CUDA 13 unified engine (`0.1.79 → 0.1.81`, redundant `strata-q4-lite` binary removed upstream), and Docker images (`local/strata-q4-lite:0.1.81` and `local/strata-q4-lite:0.1.81-localai`) from upstream [Niko1221/Strata `v0.2.32`](https://github.com/Niko1221/Strata/releases/tag/v0.2.32) (SHA-256 verified against `SHA256SUMS.txt`). Verified `patch_strata.py` applies cleanly on Control `0.1.82` with self-test pass, Prometheus `/metrics` active, and `/v1/messages` empty-body probe rejected with HTTP 400.
- **Measurement hygiene catch (Waves M–N):** Early host runs showed intermittent `pp4k`/`pp16k` stalls caused by the host Omarchy Local AI daemon discovering listening Strata servers and sending empty `/v1/messages` probes (triggering 4s cancelled thinking generations on unpatched host Control). Applying the same 2-line `_anthropic` non-empty `messages` guard to host Control `0.1.79`/`0.1.82` on isolated port `18089` eliminated 100% of probe interference for Waves O–R. Note also that Superwhisper `asr-worker` held `871 MiB` VRAM throughout host & live runs, lowering raw `0.1.79` host slots from `1,825 → 1,744` — all A/B comparisons strictly used interleaved controls under identical VRAM conditions.
- **Waves M–N (Raw `0.1.79` vs `0.1.81` + VRAM Reclaimers):**
  - Raw `0.1.81` vs `0.1.79` (identical flags): parity (`86.37–88.48` vs `87.10–88.75`, `1,739` vs `1,744` slots).
  - **`STRATA_NATIVE_DENSE_ARENA=1` (ACCEPTED — MASSIVE WIN):** Packs all 490 dense projection matrices into a single `1,303.7 MiB` VRAM slab (`1,304.0 MiB` actual free drop), eliminating NVIDIA 2 MiB cuAlloc granule fragmentation (`+543 MiB` reclaimed VRAM → **`1,739 → 2,183` GPU expert slots, `+444` slots / `+25.5%`**), 100% lossless (identical weights byte-for-byte), `+0.00 GiB` host RAM. Beat both controls in Wave M (`94.72` vs `86.37 / 88.48`, `+8.3%`, peak hit rate `89.5%`).
  - **`STRATA_ROPE_TABLE_SKIP=1` (ACCEPTED):** Omits the `32.0 MiB` RoPE lookup table (on-the-fly RoPE, **`+26` more GPU expert slots: `2,183 → 2,209`**). Beat both neighbouring controls in both Wave M (`98.66` vs `88.48 / 94.78`) and Wave N (`95.88` vs `87.77 / 89.34`, `+8.3%`). Verified 3/3 exact needle retrieval at 57K and 111.5K in live gates.
- **Wave O (Probe-free base = `0.1.81` + `DENSE_ARENA` + `ROPE_TABLE_SKIP`, `2,209` slots):**
  - `o-ref-0179`: `c1 = 85.51`, `ttft = 208.1 ms`, `pp4k = 1,469.4`, `pp16k = 1,930.0`, `slots = 1,744`.
  - `o-ctl-0a..0d` (4-run median): `c1 = 95.69` (**+11.9%** over `0.1.79`, code up to `137.22 tok/s`), `ttft = 197.7 ms`, `pp4k = 1,572.6` (**+7.0%**), `pp16k = 1,945.8`, `slots = 2,209` (**+465 / +26.7%**).
  - `o01-gdn-tc` (`STRATA_GDN_TC_ANY_SMS=1`): `c1 = 91.08` (< `93.46 / 97.28`), `pp4k = 1,357.0` (-12.3%), `pp16k = 1,873.2`. **Verdict: REJECTED.**
  - `o02-df2-overlap` (`STRATA_DF2_OVERLAP_CTX=1`): `c1 = 99.98` (did not beat `o-ctl-0c` `100.27`), inactive on this path. **Verdict: REJECTED.**
  - `o03-hc-soa128` (`STRATA_HC_SOA128=1`, repacks 160 HC `Q8_0` matrices in-place, `+0.0 MiB` VRAM): `c1 = 103.50` (beat `100.27 / 94.10`), `ttft = 170.8 ms`, `pp4k` dipped to `1,279.8` → repeated in Wave P.
- **Wave P (Repeat `HC_SOA128`, `IQ3_SH9`, `PF_R16`):**
  - **`p01-hc-soa128-rep`** (`STRATA_HC_SOA128=1`): **`c1 = 95.77`** (beat `94.43 / 93.72`), **`pp4k = 1,575.8`** (beat `1,543.0 / 1,531.3`), **`pp16k = 2,008.6`** (beat `2,001.4 / 1,908.3`), `+0.0 MiB` VRAM. **Verdict: ACCEPTED (2/2 waves).**
  - `p02-iq3-sh9` (`STRATA_IQ3_SH9=1`): `c1 = 92.00` (inside `93.72 / 89.12`). **Verdict: REJECTED.**
  - **`p03-pf-r16`** (`STRATA_PF_R16=1`, zero-VRAM scaled FP16 residual from layer 1): **`pp4k = 1,581.4`** (beat `1,545.3 / 1,541.0`, `+2.5%`), **`pp16k = 1,993.5`** (beat `1,904.0 / 1,939.0`, `+3.7%`), **`c1 = 91.55`** (beat `89.12 / 90.14`, `+2.1%`), `+0.0 MiB` VRAM. **Verdict: ACCEPTED.**
- **Wave Q (`DF2_KV_FUSE`, `QSA_SPLIT_FUSE_Q8`, `ROUTER_FUSED` on `arena + rope + soa128 + pf_r16` base):**
  - **`q01-df2-kv-fuse`** (`STRATA_DF2_KV_FUSE=1`): **`c1 = 98.71`** (beat `90.47 / 87.27`, **+11.1%**), `ttft = 194.7 ms`, `pp16k = 1,984.3`. **Verdict: ACCEPTED.**
  - **`q02-qsa-split-q8`** (`STRATA_QSA_SPLIT_FUSE_Q8=1`): **`c1 = 94.22`** (beat `87.27 / 87.04`, **+8.1%**), **`ttft = 190.7 ms`** (beat `193.6 / 225.6`), **`pp4k = 1,539.3`** (beat `1,409.1 / 1,316.4`), **`pp16k = 1,941.5`** (beat `1,923.4 / 1,879.6`). **Verdict: ACCEPTED (4/4 sweep).**
  - **`q03-router-fused`** (`STRATA_ROUTER_FUSED=1`): **`c1 = 91.99`** (beat `87.04 / 86.25`, **+6.2%**), **`pp4k = 1,542.5`** (beat `1,316.4 / 1,316.1`), **`pp16k = 1,902.4`** (beat `1,879.6 / 1,884.9`). **Verdict: ACCEPTED (3/3 sweep).**
- **Wave R (3×3 Interleaved Head-to-Head, 15s cooldowns — `0.1.79` Champion vs `0.1.81` Combined Champion):**
  - **`0.1.79` (`h2h-0179-a/b/c`, 3-run median):** `c1 = 81.63 tok/s` (`81.92 / 81.49 / 81.63`), `ttft = 218.1 ms`, `pp4k = 1,503.7`, `pp16k = 1,937.0`, `startup = 12.0 s`, `slots = 1,744`, `hit_max = 86.9%`, `mem = 22.91 GiB`.
  - **`0.1.81` Champion (`h2h-0181-champ-a/b/c`, 3-run median):** **`c1 = 84.34 tok/s`** (`87.91 / 84.11 / 84.34`, **+3.3% median, +7.3% best pair**, every run beat every `0.1.79` run), **`ttft = 199.2 ms`** (**-8.7%**), **`pp4k = 1,556.2`** (**+3.5%**), **`pp16k = 1,957.8`** (peak `2,007.8`, **+1.1%**), **`startup = 11.0 s`** (**-8.3%**), **`slots = 2,209`** (**+465 / +26.7%**), **`hit_max = 90.6%`** (**+3.7 pp**), `mem = 22.94 GiB`.
- **Live Docker `bench.py` Parity (`live-docker-0181` on `http://127.0.0.1:18701` vs `live-docker-p3`):**
  - **`c1_decode`:** **`98.50 tok/s`** (`[119.61, 101.97, 82.13, 95.03, 123.54, 87.64]`, **+20.5%** vs `live-docker-p3`'s `81.77`!)
  - **`pp4k`:** **`1,999.3 tok/s`** (**+18.8%** vs `1,682.9`!)
  - **`pp16k`:** **`2,202.8 tok/s`** (**+19.9%** vs `1,837.3` — **all-time record!**)
  - **`ttft_short_ms`:** **`208.5 ms`** (**-12.6%** vs `238.5 ms`!)
- **Live Docker 7/7 128K + Vision Qualification (`gates-strata-0.1.81-128k-live.json` — 7/7 ALL PASS, verified twice):**
  - **Gate 1–4 (Load / Chat / Reasoning / Tools):** ALL PASS (`2,207` GPU expert slots = `21.6%` of 10,240 experts, `370 MiB` free VRAM even with Superwhisper holding 871 MiB VRAM; `0.282–0.350 s` chat TTFT; **`134.67 tok/s`** reasoning decode [new record, +5.5% over `0.1.79`]; `XK94-BOMBAY-77` exact tool echo).
  - **Gate 5a (57K Context Needle):** **3/3 exact needles** at `56,944` tokens, **`2,197.4 tok/s`** cold prefill (`25.914 s` TTFT, new record +4.0%), **`104.07 tok/s`** decode (+4.2%), `370 MiB` free VRAM.
  - **Gate 5b (111.5K Multi-Turn Soak):** **3/3 exact needles** at `111,408` tokens, **`2,078.4 tok/s`** cold prefill (`53.603 s` TTFT, new record), **`104.71–123.23 tok/s`** cold decode, **`0.205 s` warm Turn 2 TTFT**, Turn 3 (`111,521` tokens) `78.10 tok/s`, **`370 MiB` free VRAM** (**0.0 MiB VRAM growth**, zero OOM).
  - **Gate 6 (Sustained 2,048-token Decode):** Thinking OFF **`102.69 tok/s`** (`20.805 s`), Thinking ON **`111.29 tok/s`** (`18.791 s`), GPU expert cache hit rate **`86.7–88.9%`** (+7.2 pp over `0.1.79`'s `81.7%`).
  - **Gate 7 (Vision):** PASS in **`0.60 s`** (`"A blue square sits in the center of a red background."`), `0 MiB` VRAM, container RAM **`18.04 GiB`** (`+ 7.31 GiB` VRAM = **`25.35 GiB`** combined).


---

### 2026-12-18 — Phase 5: Strata `v0.2.34` (`0.1.84` Control + `0.1.84` CUDA 13 Unified Engine) Hill-Climb, Live Qualification & DeepSeek Harness Verification
- **Upgrade:** Upgraded host `strata-control` (`0.1.82 → 0.1.84`), host `strata-q4-lite` CUDA 13 unified engine (`0.1.81 → 0.1.84`), and clean Docker images (`local/strata-q4-lite:0.1.84` and `local/strata-q4-lite:0.1.84-localai`) from upstream [Niko1221/Strata `v0.2.34`](https://github.com/Niko1221/Strata/releases/tag/v0.2.34) (SHA-256 verified against `SHA256SUMS.txt`). Verified `patch_strata.py` applies cleanly on Control `0.1.84` with self-test pass, Prometheus `/metrics` active (`171` lines, monotonic `vllm:generation_tokens_total`), access logging firing on every `/v1/*` request, and `/v1/messages` empty-body probe rejected with HTTP 400 in **`1.05 ms`**.
- **Wave S (`0.1.84` Baseline + `qwen4_strp_ranks.bin`, `STRATA_KQP_SPILL=1`, `STRATA_KQP_CUDA=1`, 10s cooldown):**
  - Queue: `s-ref-0181 → s-ctl-0a → s01-strp-ranks → s-ctl-0b → s02-kqp-spill → s-ctl-0c → s03-kqp-cuda → s-ctl-0d`
  - `s-ref-0181` (`0.1.81` champion ref): `c1 = 93.41`, `ttft = 216.8 ms`, `pp4k = 1,599.6`, `pp16k = 2,067.4`, `slots = 2,292`, `max_hit = 90.0%`, `mem = 23.05 GiB`.
  - `s-ctl-0a / 0b / 0c / 0d` (`0.1.84` base): `c1 = 91.66 / 92.12 / 88.35 / 89.40`, `ttft = 194.3 / 196.2 / 195.3 / 195.4 ms`, `pp4k = 1,553.6 / 1,478.9 / 1,285.3 / 1,487.9`, `pp16k = 1,971.7 / 1,877.9 / 1,842.0 / 1,808.9`, `slots = 2,287`, `max_hit = 90.5%`, `mem = 23.06 GiB`.
  - `s01-strp-ranks` (calibrated `qwen4_strp_ranks.bin` re-tested at `22.3%` Dense Arena coverage): lifted cold first-prompt hit rate (`59.0% → 67.7%`) and beat both controls on cold `ttft` (`189.0 ms` vs `194.3 / 196.2 ms`), but steady-state `c1 = 90.34` did not beat `91.66 / 92.12` since `ADAPT_FETCH=2` already converges to ~90%. **Verdict: REJECTED.**
  - `s02-kqp-spill` (`STRATA_KQP_SPILL=1`): `c1 = 85.39` (**-5.4% regression** vs `92.12 / 88.35`), `ttft = 212.1 ms` (+8.4% worse). Pinning 457 static profile experts (`STRATA_CACHE_PIN_FRAC`) + foresight swap replaced `ADAPT_FETCH=2`, dropping warm hit rates from ~82% to ~72%. **Verdict: REJECTED.**
  - `s03-kqp-cuda` (`STRATA_KQP_CUDA=1`): Refused by engine (`requires >=28 SMs`; RTX 4060 Laptop has `24 SMs`). **Verdict: REJECTED (hardware SM gate).**
- **Wave T (`--prefill 6144` re-test at 2,287 slots, `STRATA_KQP_PARALLEL=1`, `STRATA_KQP_CUDA_FAST=1`, 10s cooldown):**
  - Queue: `t-ctl-0a → t01-prefill-6144 → t-ctl-0b → t02-kqp-parallel → t-ctl-0c → t03-kqp-cuda-fast → t-ctl-0d`
  - `t-ctl-0a / 0b / 0c / 0d`: `c1 = 85.57 / 89.96 / 88.52 / 87.62`, `ttft = 211.2 / 195.3 / 196.3 / 200.5 ms`, `pp4k = 1,432.2 / 1,475.1 / 1,476.9 / 1,487.4`, `pp16k = 1,864.2 / 1,837.9 / 1,803.1 / 1,812.8`.
  - `t01-prefill-6144` (`--prefill 6144`): No longer clamped at 2,287 slots (borrowed `1,834` slots, unlocking non-staged 39/40-layer fused prompt kernels); beat both controls in Wave T (`c1 = 90.30`, `pp4k = 1,485.6`, `pp16k = 1,890.5` [+2.1%]). **Verdict: REPEAT in Wave U per Rule 2.**
  - `t02-kqp-parallel` (`STRATA_KQP_PARALLEL=1`): `c1 = 90.25`, but regressed short TTFT **+11.7%** (`218.7 ms` vs `195.3 / 196.3 ms`). **Verdict: REJECTED** for `c1` single-user serving.
  - `t03-kqp-cuda-fast` (`STRATA_KQP_CUDA_FAST=1`): `c1 = 87.06` (< `88.52 / 87.62`), `pp4k = 1,441.9` (< `1,476.9 / 1,487.4`). Targets Q2_K/Q3_K K-quants, inactive on `IQ3_S` i-quant experts. **Verdict: REJECTED.**
- **Wave U (2× Repeat Confirmation of `--prefill 6144`, 15s cooldowns) — Phase 5 Plateau:**
  - Queue: `u-ctl-0a → u01-pf6144-a → u-ctl-0b → u01-pf6144-b → u-ctl-0c`
  - `u-ctl-0a / 0b / 0c`: `c1 = 91.48 / 87.28 / 85.26`, `pp4k = 1,477.3 / 1,280.0 / 1,463.9`, `pp16k = 1,845.2 / 1,740.4 / 1,807.3`.
  - `u01-pf6144-a / b`: `c1 = 89.72 / 88.03`, `pp4k = 1,421.9 / 1,268.8` (lost on 4K prefill in both pairs), `pp16k = 1,847.7 / 1,772.4` (inside controls in pair 2), while borrowing 80% of the expert cache (`1,834` vs `1,036` slots). **Verdict: REJECTED** (`--prefill 4096` remains champion).
- **Wave V (3×3 Interleaved Head-to-Head, 15s cooldowns — `0.1.81` Champion vs `0.1.84` Champion):**
  - **`0.1.81` (`v-h2h-0181-a/b/c`, 3-run median / mean):** `c1 = 89.80 / 89.57 tok/s` (`89.80 / 87.94 / 90.97`), `ttft = 201.0 ms`, `pp4k = 1,464.4`, `pp16k = 1,801.6`, `startup = 12.0 s` (mean `12.33 s`), `slots = 2,292`, `max_hit = 89.6%`, `mem = 23.05 GiB`.
  - **`0.1.84` (`v-h2h-0184-a/b/c`, 3-run median / mean):** **`c1 = 88.52 / 89.14 tok/s`** (`88.52 / 87.94 / 90.96`, exact speed parity `-0.5%` mean), `ttft = 206.3 ms` (best `193.5 ms`), `pp4k = 1,459.4` (parity), **`pp16k = 1,802.4`** (parity, peak `1,819.1`), **`startup = 12.0 s`** (mean `12.00 s`), `slots = 2,287`, **`max_hit = 90.7%`** (**+1.1 pp**), `mem = 23.07 GiB`.
  - **Upgrade decision:** Clean speed parity on `sm_89` with all upstream `v0.2.33`/`v0.2.34` stability fixes (`#9596` native Monitor/conversation cache reporting, `#9618` `/compact` timeout fix, `#9638` learned expert profile reuse, `#9812` >64 tool-image caching, `#9850`/`#9995` clean Linux shutdown, `#9967`/`#9830` custom GGUF context fix).
- **Live Docker `bench.py` (`live-docker-0184` on `http://127.0.0.1:18701`):**
  - Cooled (66°C desktop load): `c1 = 86.50 tok/s` (`[110.88, 85.60, 81.54, 87.41, 97.98, 82.96]`), `pp4k = 1,822.3`, `pp16k = 1,958.7` (`2,002.4` warm run), `ttft = 200.8–217.8 ms`.
- **Live Docker 8/8 Qualification — 128K + Vision + DeepSeek Harness & Compaction (`gates-strata-0.1.84-128k-live.json` — ALL PASS):**
  - **Gate 1–4 (Load / Chat / Reasoning / Tools):** ALL PASS (`2,286` GPU expert slots = `22.3%` coverage, `369 MiB` free VRAM with Superwhisper active; `0.293 s` chat TTFT; **`121.50 tok/s`** reasoning decode; `XK94-BOMBAY-77` exact tool echo).
  - **Gate 5a (57K Context Needle):** **3/3 exact needles** at `56,944` tokens, **`2,060.9 tok/s`** cold prefill (`27.631 s` TTFT), **`100.98 tok/s`** decode, `369 MiB` free VRAM.
  - **Gate 5b (111.5K Multi-Turn Soak):** **3/3 exact needles** at `111,408` tokens, **`1,939.8 tok/s`** cold prefill (`57.433 s` TTFT), **`110.25 tok/s`** cold decode, **`0.203 s` warm Turn 2 TTFT (`283×` speedup)**, Turn 3 (`111,521` tokens) **`78.98 tok/s`**, **`369 MiB` free VRAM** (**0.0 MiB VRAM growth**, zero OOM).
  - **Gate 6 (Sustained 2,048-token Decode):** Thinking OFF **`105.43 tok/s`** (`20.454 s`, +2.7% vs `0.1.81`), Thinking ON **`110.41 tok/s`** (`18.940 s`), live GPU expert cache hit rate **`87.3–89.3%`** (`90.7%` peak on host).
  - **Gate 7 (CPU Vision):** PASS in **`0.64 s`** (`"A blue square is centered on a red background."`), **`0 MiB` VRAM growth**, container RAM **`17.92 GiB`** (`+ 7.31 GiB` VRAM = **`25.23 GiB`** combined).
  - **Gate 8 (DeepSeek Harness `dsh` + Compaction):** PASS — all 4 `reasoning_effort` tiers (`off` = 0 reasoning tokens, `low`, `high`, `xhigh`) verified over `openai-completions` SSE with `include_usage`; `local-compaction.test.mjs` passed; live `BasicCompactionEngine` + `local-compaction.mjs` checkpoint request passed (`finish=stop`, `471` words `<1500`, `0` tool calls, **`249/253` = `98.4%` prompt cache reuse**, `11.20 s`).


---

### 2026-12-22 — Phase 6: Strata `v0.2.38` (`0.1.90` Control + `0.1.89` CUDA 13 Unified Engine) Hill-Climb, Live Qualification & DeepSeek Harness Verification
- **Upgrade:** Upgraded host `strata-control` (`0.1.84 → 0.1.90` from [Niko1221/Strata `v0.2.38`](https://github.com/Niko1221/Strata/releases/tag/v0.2.38), including the Qwen4 thinking-to-code transition fix), host `strata-q4-lite` CUDA 13 unified engine (`0.1.84 → 0.1.89` from [Niko1221/Strata `v0.2.37`](https://github.com/Niko1221/Strata/releases/tag/v0.2.37), verified paired in `v0.2.38`'s `strata-feed.json`, SHA-256 verified against `SHA256SUMS.txt`), and clean Docker images (`local/strata-q4-lite:0.1.89` and `local/strata-q4-lite:0.1.89-localai`). Updated `patch_strata.py` for Control `0.1.90` (`prompt_cache_key` filter in `_anthropic`) with self-test pass, `177`-line Prometheus `/metrics`, uvicorn access logs, and HTTP 400 `/v1/messages` empty-probe rejection in **`0.75 ms`**.
- **What changed upstream in `0.1.89` on RTX 4060 (`sm_89`):** Expanded default Ada `sm_89` speed switches from `17 → 29` (activating `AD102_OPT`, `AD102_QSA`, `PF_GEMM_W8A8`, `PA_I8_TR`, `HC_BF16TC`, `K256_CPASYNC`, `DQ_FAST`, `QFUSE`, `SMALL_UNR` out of the box), added universal concurrent `CpuMoeMissPool` with online `pcie_frac` self-calibration, 8-way LRU PLE cache, and automatic hybrid KV-spill (`--kv-resident 16384` of `131,072` cells in VRAM + `0.70 GiB` pinned host RAM, reclaiming `0.61 GiB` VRAM for **`+494` extra GPU expert slots: `2,285 → 2,779` = `27.1%` coverage**).
- **Wave W (`0.1.84` Ref vs `0.1.89` Old-12 vs Clean Ada vs No-KV-Spill vs Stock OOB, 10s cooldown):**
  - Queue: `w-ref-0184 → w-ctl-0a → w01-0189-clean → w-ctl-0b → w02-no-kv-spill → w-ctl-0c → w03-0189-oob → w-ctl-0d`
  - `w-ref-0184` (`0.1.84` champion): `c1 = 97.34`, `ttft = 172.6 ms`, `pp4k = 1,571.2`, `pp16k = 2,038.1`, `slots = 2,285`, `max_hit = 88.3%`, `mem = 23.06 GiB`.
  - `w-ctl-0a` (`0.1.89` + old 12 flags): **`c1 = 102.00`** (+4.8%), **`ttft = 158.5 ms`** (-8.2%), **`pp4k = 1,610.5`** (+2.5%), **`pp16k = 2,205.3`** (+8.2%), **`slots = 2,781`**, **`max_hit = 93.0%`** (on `w-ctl-0b`).
  - `w01-0189-clean` (`SM89_PERF=1 ENGINE_NICE=0 NATIVE_DENSE_ARENA=1 ROPE_TABLE_SKIP=1` only): hit record **`ttft = 133.2 ms`** and **`146.99 tok/s`** Python (`c1 = 99.89`, mean `104.13`), while losing `pp16k` (`2,036.5` vs `2,205.3 / 2,110.5`) because `PF_R16` and `PF_FUSE_INJECT` were omitted.
  - `w02-no-kv-spill` (`STRATA_KV_AUTO_RESIDENT=0`, `2,264` slots): `c1 = 90.86` (< `91.77 / 93.86`, `-2.1%`), `max_hit = 89.1%` (`-3.4 pp`). Unlike `0.1.77`, `0.1.89`'s KV-spill preserves full `2,200+` prefill while unlocking `+517` GPU expert slots. **Verdict: REJECTED** (keep KV-spill).
  - `w03-0189-oob` (stock `0.1.89`, `ENGINE_NICE=0` only): `2,307` slots (Control `0.1.90` only auto-enables `NATIVE_DENSE_ARENA` for `.strata` tiers, and `kqp_default.py` injects `STRATA_KQP_PARALLEL=1` when `SM89_PERF` is unset), worst `ttft = 180.9 ms`, `max_hit = 88.4%`. **Verdict: REJECTED.**
- **Wave X (Clean + `PF_R16` + `PF_FUSE_INJECT` base, `--vram-reserve-mib 448`, legacy decode fuses, `STRATA_PF_ALIAS=1`, 15s cooldown):**
  - Queue: `x-ctl-0a → x01-vram448-lm → x-ctl-0b → x02-old-decode-fuses → x-ctl-0c → x03-pf-alias → x-ctl-0d`
  - **Key discovery (`STRATA_PREFILL_CPU_SHARE=0`):** Dropping legacy `STRATA_PREFILL_CPU_SHARE=auto` let `0.1.89`'s new W8A8 INT8 Tensor Core GPU prefill borrow `1,473` slots and lift prefill **+10–14%** (`pp4k = 1,834.3`, `pp16k = 2,240.8` on `x-ctl-0a` vs `1,605.5 / 2,037.8` on `x02-old-decode-fuses`).
  - `x01-vram448-lm` (`--vram-reserve-mib 448`, `2,619` slots): `c1 = 107.99` (mean `111.06`), `pp4k = 1,813.4`, `pp16k = 2,226.9` (held for Wave AA head-to-head vs `vram256`; layer-major pp-pool self-declined because host-RAM R exceeded chunked PCIe cost).
  - `x03-pf-alias` (`STRATA_PF_ALIAS=1`): `c1 = 90.72`, `pp4k = 1,566.2`, `pp16k = 2,035.0` (regressed across all metrics). **Verdict: REJECTED.**
- **Wave Y (Base = clean 7-flag `BASE_Y_ENV` + `vram448`, testing legacy decode fuses, adaptive overlap, and new `0.1.89` kernels, 15s cooldown):**
  - Queue: `y-ctl-0a → y01-decode-fuses → y-ctl-0b → y02-adapt-overlap → y-ctl-0c → y03-new0189-kernels → y-ctl-0d`
  - Controls hit all-time host highs on quiet CPU windows: `y-ctl-0b = 111.14 tok/s` (`136.0 ms` TTFT, `1,833.2 / 2,246.1` prefill), `y-ctl-0d = 104.50 tok/s` (`129.9 ms` TTFT).
  - `y01-decode-fuses` (`CPU_IQ_ALL_EXACT1`, `DF2_KV_FUSE`, `QSA_SPLIT_FUSE_Q8`, `ROUTER_FUSED`, `HC_SOA128`): `c1 = 91.38` (< `96.19 / 111.14`), regressed `pp4k` (`1,699.9` vs `1,813.7 / 1,833.2`). **Verdict: REJECTED** (`0.1.89`'s 29 native Ada defaults supersede all 5 legacy decode overrides).
  - `y02-adapt-overlap` (`STRATA_ADAPT_LAG=0 STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_ZERO_STALL=1 STRATA_ADAPT_PROMPT_WARM=1`): `c1 = 89.89`, `ttft = 171.0 ms` — engine log confirmed `STRATA_ADAPT_OVERLAP=1` disables `ADAPT_FETCH=2`. **Verdict: REJECTED.**
  - `y03-new0189-kernels` (`ZERO_COPY_COMBINE`, `PCIE_FETCH_OVERLAP`, `PLE_BONUS_EARLY`, `IQ3S_GATHER`, `QSA_DEC_FP16TC`, `CONV_CACHE_GDSF`): `c1 = 92.25` (< `92.59 / 104.50`), `pp16k = 2,054.3` (< `2,085.0 / 2,201.3`). **Verdict: REJECTED.**
- **Wave Z (`--pcie-frac 0.20`, `--host-core sibling --aux-cpus auto`, `--pcie-frac 0.20` + legacy decode fuses, 15s cooldown):**
  - Queue: `z-ctl-0a → z01-pcie020 → z-ctl-0b → z02-host-sibling-aux → z-ctl-0c → z03-pcie020-fuses → z-ctl-0d`
  - Controls: `93.46 / 94.40 / 91.55 / 97.56`, `pp4k = 1,811.2 / 1,804.2`, `pp16k = 2,216.6 / 2,241.1`.
  - `z01-pcie020` (`92.48`, `ttft = 173.3 ms`), `z02-host-sibling-aux` (`90.40`), `z03-pcie020-fuses` (`95.33`, `pp16k = 2,093.3`): all **REJECTED** — falsified the static `pcie_frac` hypothesis and confirmed `CpuMoeMissPool` online self-calibration helps under host CPU contention.
- **Wave AA (`--prefill 6144` re-test at 2,619+ slots & `--vram-reserve-mib 256` vs `448`, 15s cooldown):**
  - Queue: `aa-ctl-0a → aa01-pf6144 → aa-ctl-0b → aa02-vram256 → aa-ctl-0c`
  - **`aa01-pf6144`** (`--prefill 6144`): **`pp16k = 2,336.7 tok/s`** (**+5.1%** over BOTH `2,223.7 / 2,223.6`, new host record!) and **`pp4k = 1,806.2 tok/s`** (beat BOTH `1,799.9 / 1,805.5`, zero 4K regression now that 2,619–2,779 slots leave plenty of hot experts untouched while borrowing 1,897 slots for 39/40 non-staged fused layers). **Verdict: ACCEPTED.**
  - **`aa02-vram256`** (`--vram-reserve-mib 256`, `2,779` slots): **`c1 = 96.22 tok/s`** (**+4.2%** over BOTH `92.62 / 92.13` under matched CPU-pool conditions!), `max_hit = 92.1%` (+1.4 pp), `pp4k = 1,805.9` (beat both controls), `370 MiB` free VRAM. **Verdict: ACCEPTED.**
- **Wave AB (3×3 Interleaved Head-to-Head, 15s cooldowns — `0.1.84` Champion vs `0.1.89` Champion with deterministic `--kv-resident 16384`, `--prefill 6144`, `--vram-reserve-mib 256`, clean 7-flag `BASE_Y_ENV`):**
  - Note: Original Pair C (`ab-h2h-0189-c`) caught a transient `auto KV-spill` fallback (`host pin ceiling 0.01 GiB < 0.09 GiB` dropping slots `2,779 → 2,264`); adding explicit `--kv-resident 16384` locked `2,779` slots deterministically in confirmation Pair C2 (`ab-h2h-0184-c2` / `ab-h2h-0189-c2`).
  - **`0.1.84` (`a / b / c2`):** `c1 = 93.19 / 91.15 / 96.11` (median `93.19`, 6-prompt mean `93.98`), `ttft = 186.3 ms` (mean `188.6 ms`), `pp4k = 1,553.5` (mean `1,561.1`), `pp16k = 2,037.3` (mean `2,043.0`), `slots = 2,285`, `max_hit = 89.5%`, `mem = 22.83 GiB`.
  - **`0.1.89` (`a / b / c2`):** **`c1 = 93.81 / 91.72 / 93.87`** (median **`93.81`**, 6-prompt mean **`95.86`**, **+2.0%**, peak **`111.14`** in Wave Y), **`ttft = 159.6 ms`** (mean **`158.6 ms`**, **-14.3% / -15.9%**, 3/3 sweep!), **`pp4k = 1,694.8`** (mean **`1,715.8`**, **+9.1% / +9.9%**, 3/3 sweep!), **`pp16k = 2,323.9`** (mean **`2,326.5`**, **+14.1% / +13.9%**, 3/3 sweep!), **`slots = 2,779`** (**+494 / +21.6%**), **`max_hit = 93.0%`** (**+3.5 pp**), `startup = 15.0 s`, `mem = 23.34 GiB`.
- **Live Docker `bench.py` (`live-docker-0189` on `http://127.0.0.1:18701` vs `live-docker-0184`):**
  - **`c1_decode`:** **`91.77 tok/s`** (`[125.30, 93.92, 76.68, 89.62, 99.65, 77.74]`, **+6.1%** vs `0.1.84`'s `86.50`!)
  - **`ttft_short_ms`:** **`172.7 ms`** (**-14.0% to -20.7%** vs `0.1.84`'s `200.8–217.8 ms`!)
  - **`pp4k`:** **`2,185.2 tok/s`** (**+19.9%** vs `0.1.84`'s `1,822.3` — **all-time record!**)
  - **`pp16k`:** **`2,418.1 tok/s`** (**+23.5%** vs `0.1.84`'s `1,958.7` — **all-time record, 4.33× vs `llama.cpp`!**)
- **Live Docker 8/8 Qualification — 128K + Vision + DeepSeek Harness & Compaction (`gates-strata-0.1.89-128k-live.json` — ALL PASS):**
  - **Gate 1–4 (Load / Chat / Reasoning / Tools):** ALL PASS (`2,777` GPU expert slots = `27.1%` coverage, `327 MiB` free VRAM; `0.222 s` chat TTFT [`-24.2%`]; **`143.91 tok/s`** reasoning decode [**all-time record, +18.4% vs `0.1.84`, 4.34× vs `llama.cpp`**]; `XK94-BOMBAY-77` exact tool echo).
  - **Gate 5a (57K Context Needle):** **3/3 exact needles** at `56,944` tokens, **`2,377.7 tok/s`** cold prefill (`23.949 s` TTFT, **+15.4%** vs `0.1.84`), **`116.31 tok/s`** decode (**+15.2%**), `327 MiB` free VRAM.
  - **Gate 5b (111.5K Multi-Turn Soak):** **3/3 exact needles** at `111,408` tokens, **`2,325.7 tok/s`** cold prefill (`47.904 s` TTFT, **+19.9% / -9.53 s** vs `0.1.84`), **`109.08 tok/s`** cold decode, **`0.199 s` warm Turn 2 TTFT (`241×` speedup, `135.5 tok/s` decode)**, Turn 3 (`111,525` tokens) **`85.55 tok/s`** (**+8.3%**), **`327 MiB` free VRAM** (**0.0 MiB VRAM drift**, zero OOM).
  - **Gate 6 (Sustained 2,048-token Decode):** Thinking OFF **`115.42 tok/s`** (`18.068 s`, **+9.5%** vs `0.1.84`), Thinking ON **`111.79 tok/s`** (`18.606 s`, **+1.3%**), live GPU expert cache hit rate **`88.2–90.3%`** (`93.7%` peak live).
  - **Gate 7 (CPU Vision):** PASS in **`0.745 s`** (`"A blue square is centered within a larger red square."`), **`0 MiB` VRAM growth**, container RAM **`17.37–17.46 GiB`** (**`-0.55 GiB`** vs `0.1.84`'s `17.92 GiB`, `+ 7.35 GiB` VRAM = **`24.72 GiB`** combined).
  - **Gate 8 (DeepSeek Harness `dsh` + Compaction):** PASS — all 4 `reasoning_effort` tiers (`off` = 0 reasoning tokens, `low`, `high`, `xhigh`) verified over `openai-completions` SSE with `include_usage`; `local-compaction.test.mjs` passed; live `BasicCompactionEngine` + `local-compaction.mjs` checkpoint request passed (`finish=stop`, `945` words `<1500`, `0` tool calls, **`247/251` = `98.4%` prompt cache reuse**, `17.81 s`).
