# Theoretical Ceilings: Qwen4-35B-A3B-Uncensored AD-IQ4_XS on ASUS TUF A15 (Ryzen 7 8845HS + RTX 4060 8 GB)

## 1. Measured Hardware Inventory (not spec sheets)
- **Host:** ASUS TUF Gaming A15 (`FA507UV`), Arch Linux (Omarchy), AC power (`ACAD/online=1`), CPU governor `performance`.
- **CPU:** AMD Ryzen 7 8845HS (8C/16T Zen 4, AVX-512 + VNNI + BF16, up to 5.1 GHz).
- **System RAM:** 30.63 GiB total (~24.35 GiB available before server load).
  - Measured read bandwidth (`bw_bench`, 512 MiB buffer):
    - 4 threads: `50.81 GB/s`
    - **8 threads (physical cores): `52.33 GB/s` (peak)**
    - 12 threads: `50.43 GB/s`
    - 16 threads (SMT): `41.00 GB/s` (-21.6% regression due to SMT contention)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (AD107M, 8188 MiB total, ~6970–7071 MiB free, driver 620.85.02, CUDA 13.5 UMD, 140 W max power limit).
  - Measured VRAM D2D bandwidth (`gpu_bench`, 512 MiB): **`234.40 GB/s`** (91.6% of 256 GB/s spec).
  - Measured FP16 Tensor Core GEMM (FP32 accum): **`32.25 TFLOPS`** @ 4096³, **`32.32 TFLOPS`** @ 8192³ (no thermal droop).
  - Measured PCIe Gen4 pinned transfer: **`12.23 GB/s` H2D**, **`12.30 GB/s` D2H**.
- **Storage:** Micron 2400 1 TB PCIe Gen4 NVMe (`MTFDKBA1T0QFM-1BD1AABGB`), ~95 GiB free, ~`3.05 GB/s` read.
- **Engine:** `llama.cpp` `b13146` (commit `ade310008`), CUDA 13.5 + `libggml-cpu-zen4.so`.

## 2. Exact Checkpoint Byte Breakdown (`AD-IQ4_XS`, parsed from GGUF headers)
Model architecture: `qwen4exp`, 40 target layers (30 `linear_attention`/GDN + 10 `full_attention`) + 1 built-in MTP layer (`blk.40`), 256 routed experts (top-8 active = `3.125%`), `hidden_size=2048`, `vocab_size=248320`, `n_kv_heads=2`, `head_dim=256`.

| Component | Exact Size (GB) | Exact Size (GiB) | Quant Types | Placement |
|---|---:|---:|---|---|
| Dense per-layer weights (`blk.0..40`: attn 1.306, GDN 0.276, other 0.228, shared exp 0.137, router 0.086, PLE proj 0.022) | 2.055 | 1.914 | Q8_0 / F32 / BF16 | **RTX 4060 VRAM** |
| LM head (`output.weight`) | 0.540 | 0.503 | Q8_0 | **RTX 4060 VRAM** |
| Token embedding (`token_embd.weight`) | 0.540 | 0.503 | Q8_0 | VRAM or CPU (lookup only, 2 KB/tok) |
| Routed experts (`blk.0..39`: 10× Q5_K @ 553.6 MB + 30× IQ4_XS/Q4_K @ 436.2 MB) | 18.622 | 17.343 | IQ4_XS, Q4_K, Q5_K | **Hybrid: CPU RAM + max layers in VRAM** |
| MTP routed experts (`blk.40`) | 0.856 | 0.797 | Q8_0 | VRAM (if MTP enabled) or CPU |
| PLE n-gram table (`per_layer_token_embd.weight`, Shard 2) | 12.800 | 11.921 | Q4_1 | **NVMe SSD lazy mmap (`--lazy-mode on`)** |
| **Total Non-PLE Weights** | **22.619** | **21.066** | | |

## 3. Theoretical Ceilings

### A. Single-Tier All-VRAM Reference (`scripts/ceiling.py`, 234.4 GB/s)
If all 21.07 GiB fit on the RTX 4060:
- c1 decode @ 4K: **73 tok/s** (no spec), **93 tok/s** (1 draft, a=1.75)
- Prefill (50% MFU of 32.32 TFLOPS): **2,551 tok/s** @ 4K, **1,861 tok/s** @ 32K

### B. Realistic Two-Tier Hybrid Ceilings (RTX 4060 @ 234.4 GB/s + Ryzen DDR5 @ 52.33 GB/s)
Per target token (`blk.0..39`), short context (`~0` KV):
- **Dense + LM head:** `~2.54 GB`
- **Active routed experts (top-8/256):** `18.622 GB × (8/256) = 0.582 GB`

| Configuration | GPU Read / tok | CPU Read / tok | Time Floor / tok | Practical c1 Decode Ceiling |
|---|---:|---:|---:|---:|
| **CPU-only (`-ngl 0`, `-t 16` @ 41 GB/s)** | 0 GB | 3.12 GB | 76.1 ms | **13.1 tok/s** |
| **CPU-only (`-ngl 0`, `-t 8` @ 52.3 GB/s)** | 0 GB | 3.12 GB | 59.7 ms | **16.8 tok/s** |
| **Hybrid (`-cmoe`, all 40 expert layers on CPU)** | 2.54 GB (10.8 ms) | 0.582 GB (11.1 ms) | 21.9 ms | **45.6 tok/s** |
| **Hybrid + 5 Q5_K expert layers on GPU (`-ncmoe 35`)** | 2.63 GB (11.2 ms) | 0.495 GB (9.5 ms) | 20.7 ms | **48.4 tok/s** |
| **Hybrid + 7 Q5_K expert layers on GPU (if `token_embd` on CPU)** | 2.66 GB (11.4 ms) | 0.461 GB (8.8 ms) | 20.2 ms | **49.6 tok/s** |
| **Hybrid + MTP 1-draft (`a=1.75`, verify union 1.97×)** | 3.25 GB (13.9 ms) | 0.91 GB (17.4 ms) | 31.3 ms / 1.75 | **~55.9 tok/s** |

*Note:* Actual hybrid speed will also incur ~1–4 ms/token of PCIe activation transfers (`40 layers × 2 × 4 KB` = tiny, ~0.3 MB/tok, latency-bound rather than bandwidth-bound) plus CPU-GPU synchronization overhead (~50–100 µs/layer × 35 layers ≈ 2–3.5 ms/tok). Including ~3 ms sync overhead, the realistic achievable hybrid ceiling without speculation is **~40–44 tok/s**!

### C. KV Cache & Memory Cap
- Only **10 full-attention layers**, `n_kv_heads = 2`, `head_dim = 256`:
  - `f16`: `20,480 B/token` -> **640 MiB @ 32K**, **1.25 GiB @ 64K**, **2.50 GiB @ 128K**
  - `q8_0`: `~10,880 B/token` -> **340 MiB @ 32K**, **680 MiB @ 64K**
- **Memory cap:** Combined host RSS + GPU VRAM ≤ **28.5 GiB** (targeting host RSS ≤ 20 GiB so ≥4–6 GiB RAM remains free for the desktop and zero swap is touched; VRAM ≤ 7.4 GiB leaving ≥0.6 GiB headroom on RTX 4060).
- **Startup floor:** Non-PLE weights (22.6 GB) via `mmap` demand paging + ~6 GB GPU upload @ 3.05 GB/s NVMe + 12.2 GB/s PCIe ≈ **3–8 s** warm / **8–15 s** cold.

---

## 4. Phase 3 Theoretical Ceilings: `aimlapi/Qwen4-35B-A3B-Uncensored-1.8-IQ3_S-RCO` + DFlash2 `selq4` (Strata `0.1.77`)

### Exact Checkpoint Byte Breakdown (`trunk40-IQ3_S-RCO.gguf`, 16.127 GB + `ple-IQ4_NL.gguf`, 11.520 GB)

| Component | Exact Size (GB) | Exact Size (GiB) | Quant Types | Placement |
|---|---:|---:|---|---|
| Dense per-layer weights (full attn 0.890, GDN 0.197, other 0.216, shared exp 0.134, router 0.084, PLE proj 0.042) | 1.563 | 1.456 | Q4_K / Q5_K / Q6_K / Q8_0 / BF16 | **RTX 4060 VRAM** (+0.33 GiB Q8_0 HC verify) |
| LM head (`output.weight`) | 0.417 | 0.389 | Q6_K | **RTX 4060 VRAM** |
| Token embedding (`token_embd.weight`) | 1.017 | 0.947 | BF16 | Mapped host RAM (lookup only, 4 KB/tok) |
| Routed experts (`blk.0..39`: 10,240 experts, 224–346 MB/layer, avg 1.281 MB/expert) | 13.120 | 12.219 | IQ3_S (10.50 GB), IQ3_XXS (1.64 GB), IQ2/IQ1 (0.98 GB) | **Hybrid: 1,620+ slots in VRAM (~15.8–18.5% static+adaptive → 70–83% hit rate) + pinned host RAM** |
| DFlash2 `selq4` drafter + 40,525-tok draft head | 0.374 | 0.349 | Q4_0 weights (292 MiB) + Q4_0/Q6_K head (65 MiB) | **RTX 4060 VRAM** |
| Static 128K `q4_0` KV cache (10 full-attn layers, Hadamard-rotated) | ~0.78 | ~0.73 | Q4_0 | **RTX 4060 VRAM (pre-allocated, zero OOM)** |
| PLE n-gram table (`ple-IQ4_NL.gguf`) | 11.520 | 10.729 | IQ4_NL | **NVMe SSD direct I/O (`--ple-io direct`, ~61K rows/s)** |

### Two-Tier Hybrid + DFlash2 Decode Ceilings (`234.4 GB/s` VRAM + `52.33 GB/s` DDR5 + `13.4 GB/s` PCIe)

- **Dense + LM head per target step:** `~1.98 GB` @ `234.4 GB/s` = **`8.45 ms`** floor.
- **DFlash2 single parallel draft pass (drafts up to `k` tokens in 1 pass):** `~0.37 GB` @ `234.4 GB/s` = **`1.6 ms`** floor.
- **Verify window routed experts (W = 6 tokens, k = 5 drafts):**
  - Theoretical uncorrelated union = `1 - (1 - 8/256)^6 = 17.35%` (`2.28 GB`); empirically correlated across adjacent tokens ≈ `~1.35–1.50 GB` unique routed experts per window.
  - At **75% GPU hit rate** (`1,620` slots): `~1.05 GB` GPU hits (`4.5 ms`) + `~0.30 GB` CPU misses (`5.7 ms` at 52.3 GB/s peak DDR5, or `10.0 ms` at current `30 GB/s` effective CPU pool) + `~0.06 GB` PCIe (overlapped).
  - **Step floor:** `8.45 + 1.6 + 4.5 + 5.7` = **`20.3 ms/step`** (at peak DDR5) / **`24.6 ms/step`** (at 30 GB/s CPU pool).
  - **Practical c1 decode ceiling (`a = 2.8` mixed median / `a = 3.4` code):**
    - Mixed median (`a = 2.8`): **`138 tok/s`** (peak DDR5) / **`114 tok/s`** (current CPU pool).
    - Code (`a = 3.4`): **`167 tok/s`**.
    - Current Phase 2 champion (`96.9 tok/s` median) is at **~70% of the hybrid DFlash2 ceiling** (`~85%` at current CPU pool bandwidth), leaving concrete headroom in: (1) GPU expert cache size & adaptive policy, (2) CPU pool efficiency / bandwidth, (3) DFlash2 window width / confidence / UBTree / draft head size, (4) `sm_89` kernel & prefill switches, and (5) startup time (`STRATA_PREFILL_WARM=0`).
- **Prefill ceiling (50% MFU of 32.32 TFLOPS FP16 = 16.16 TFLOPS; INT8/FP8 TC = ~32 TFLOPS):**
  - 4K prompt: **`2,551 tok/s`** (FP16 50% MFU); 16K–32K: **`1,861–2,200 tok/s`**. Current champion achieves `1,530–2,030 tok/s` (**60–100% of FP16 ceiling**).

