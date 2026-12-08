# Kernel Performance Optimizations (Performance Track)

This document tracks **performance optimizations** in `halo/kernels/` on the
`ft-inkling` branch. Correctness, NaN-safety, and dispatch fixes are tracked
separately in [`kernel-correctness-fixes.md`](./kernel-correctness-fixes.md).

All latency, register, spill, and numerical equivalence numbers below were
measured on **NVIDIA H100** using warm-cache `triton.testing.do_bench` (25
warmup / 100 rep iterations) with separate Triton JIT compilation.

## Verified H100 Results Summary

| # | File | Symbol | Workload (H100) | Baseline | Optimized | Speedup | Regs / Spills | Max Abs Err |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| 1 | `halo/kernels/lowp/deepgemm.py` | `deepgemm_grouped_gemm` / `_layouts` | 64 experts, 4,096 tok, 3 MoE projs (`int64` `offs`) | `0.8378 ms` | `0.2498 ms` | **3.35×** | 3 syncs → 1 sync | `0.0` |
| 2 | `halo/kernels/lowp/fake_quant_triton.py` | `fake_quant_triton` (`mxfp4`) | `4096×1024 bf16`, `block_size=128` | `0.0185 ms` | `0.0139 ms` | **1.33×** | `168 → 101` regs | `0.0` |
| 2b | `halo/kernels/lowp/fake_quant_triton.py` | `fake_quant_triton` (`mxfp4`) | `4096×1024 bf16`, `block_size=256` | `0.0187 ms` | `0.0142 ms` | **1.32×** | `255 → 102` regs, **`2 → 0` spills** | `0.0` |
| 3 | `halo/kernels/fused_glu.py` | `_glu_launch` (`_glu_fwd_kernel`) | `16384×128 bf16` (narrow width) | `0.0184 ms` | `0.0163 ms` | **1.13×** | `32 → 25` regs | `0.0` |
| 4 | `halo/kernels/block_sparse_attention.py` | `warm_block_sparse_kernels` | Load-time warmup for `torch.int64` block indices | Cold JIT on step 1 | Pre-warmed at load | Eliminates step-1 stall | — | `0.0` |

---

## Detailed Notes

### 1. Preserving `_layouts` Memo Hits for `int64` Offsets in `deepgemm_grouped_gemm`

- **File:** `halo/kernels/lowp/deepgemm.py`
- **Problem:** `deepgemm_grouped_gemm` unconditionally ran `offs.to(torch.int32)` before calling `_DeepGEMMGroupedFn.apply`. Standard MoE routing produces `int64` `offs` (e.g., from `torch.cumsum`), so each of the three MoE projections (gate, up, down) allocated a distinct temporary `int32` tensor with a new storage pointer. Because `_layouts` caches by tensor storage pointer via `_Memo`, this caused 100% cache misses and repeated GPU→CPU `offs.tolist()` synchronizations.
- **Fix:** Pass `offs` directly into `_DeepGEMMGroupedFn.apply(...)` so `_layouts` hits the memo cache across shared `int64` `offs` tensors. In `_DeepGEMMGroupedFn.backward`, cast `offs if offs.dtype == torch.int32 else offs.to(torch.int32)` lazily only when taking the non-FP8 `grouped_mm_grads` path.
- **H100 Verification:** Over 200 iterations of 3 consecutive MoE projections (64 experts, 4,096 tokens, `int64` `offs`), per-layer layout overhead dropped from **`0.83782 ms` → `0.24984 ms` (`3.353×` speedup)** with identical `segments` and `rows`.

### 2. Per-Program Element Cap in `fake_quant_triton`

- **File:** `halo/kernels/lowp/fake_quant_triton.py`
- **Problem:** `fake_quant_triton` launched with a hardcoded `BPP = _BPP` (64 blocks per program). At `block_size=128` or `256` (8,192–16,384 elements per CTA), Triton allocates up to 255 registers and spills to local memory (`n_spills=2`).
- **Fix:** Compute `bpp = max(1, min(_BPP, 4096 // block_size))` and launch `grid = (triton.cdiv(n_blocks, bpp),)` with `BPP=bpp`.
- **H100 Verification (`mxfp4_fake_quant_kernel`, `4096×1024 bf16`):**

| `block_size` | `BPP` (base → opt) | Regs (base → opt) | Spills (base → opt) | Baseline (ms) | Optimized (ms) | Speedup | Max Abs Err |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 32 | `64 → 64` | `44 → 44` | `0 → 0` | `0.01250` | `0.01239` | `1.01×` | `0.0` |
| 64 | `64 → 64` | `102 → 102` | `0 → 0` | `0.01364` | `0.01383` | `0.99×` | `0.0` |
| 128 | `64 → 32` | `168 → 101` | `0 → 0` | `0.01847` | `0.01393` | **1.33×** | `0.0` |
| 256 | `64 → 16` | `255 → 102` | **`2 → 0`** | `0.01874` | `0.01421` | **1.32×** | `0.0` |

### 3. Adaptive Narrow-Width Tiling in `fused_glu._glu_launch`

- **File:** `halo/kernels/fused_glu.py`
- **Problem:** `_glu_launch(n_rows, width)` selected `(BLOCK_M=1024, ROWS=4)` for any `width <= 1024`. On narrow widths (`width=128` or `256`), 75–87.5% of lanes are masked while each CTA retires only 4 rows.
- **Fix:** For `width <= 1024`, adapt `block_m = min(1024, triton.next_power_of_2(max(width, 64)))` and `rows = min(16, 4096 // block_m)`, keeping launch config keyed solely on `width` so EP small-token warmup still compiles the same binary as full dispatch.
- **H100 Verification (`_glu_fwd_kernel`, `16384` rows, `bf16`):**

| Shape | Config (base → opt) | Regs (base → opt) | Baseline (ms) | Optimized (ms) | Speedup | Max Abs Err |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `16384×128` | `BM=1024,R=4 → BM=128,R=16` | `32 → 25` | `0.01843` | `0.01629` | **1.13×** | `0.0` |
| `16384×256` | `BM=1024,R=4 → BM=256,R=16` | `32 → 26` | `0.01921` | `0.01886` | `1.02×` | `0.0` |
| `16384×512` | `BM=1024,R=4 → BM=512,R=8` | `32 → 32` | `0.02488` | `0.02522` | `0.99×` | `0.0` |
| `16384×1024` | `BM=1024,R=4 → BM=1024,R=4` | `32 → 32` | `0.04157` | `0.04153` | `1.00×` | `0.0` |

### 4. `torch.int64` Index Warmup in `warm_block_sparse_kernels`

- **File:** `halo/kernels/block_sparse_attention.py`
- **Problem:** `warm_block_sparse_kernels` precompiled only `torch.int16` and `torch.int32` index dtypes. Callers passing PyTorch's default `torch.int64` block index tensors incurred a cold Triton JIT compilation stall on the first training step.
- **Fix:** Extend the warmup loop to `for index_dtype in (torch.int16, torch.int32, torch.int64):`.

---

## Verification

```bash
pytest tests/cpu/kernels/test_kernel_perf_optimizations.py
ruff check halo/kernels/fused_glu.py halo/kernels/lowp/fake_quant_triton.py \
  halo/kernels/lowp/deepgemm.py halo/kernels/block_sparse_attention.py \
  tests/cpu/kernels/test_kernel_perf_optimizations.py
```
