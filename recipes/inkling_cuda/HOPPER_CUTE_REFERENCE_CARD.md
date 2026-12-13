# Hopper (`sm_90a`) CuTe & GEMM Optimization Reference Card (H200)

Use the best backend for the operator:
- **CuTe C++ (`#include <cute/tensor.hpp>` via `torch.utils.cpp_extension.load_inline`)**: Best for **FP32/TF32 Hopper WGMMA (`SM90_64xNx8_F32TF32TF32_SS`)**, **TMA**, pipelined `cp.async` GEMMs, and complex fused GEMM+epilogue/reduction kernels.
- **CuTe Python DSL (`cutlass.cute` 4.6.2)**: Best for rapid MLIR-compiled kernels with **`cute.nvgpu.warp.MmaTF32Op((16, 8, 8))`** (FP32/TF32), **`cute.nvgpu.warpgroup.MmaF16BF16Op`** (BF16/FP16 Hopper WGMMA + TMA `PipelineTmaAsync`), and fused elementwise/epilogue kernels with zero-copy DLPack (`from_dlpack`).
- **Triton (`@triton.jit`)**: Best for memory-bound non-GEMM ops (norms, softmax, reductions, elementwise chains, pooling) and lightweight fused epilogues.

---

## 1. Precision & Correctness Contract (Mandatory)
- Preserve **every** `nn.Parameter` and buffer name/shape from `Model` so `load_state_dict(ref.state_dict(), strict=True)` and `perturbation_gate` pass. Never cache derived weights in `__init__` (recompute or apply `self.weight` live in `forward` because `perturbation_gate` mutates parameters/buffers in-place!).
- **TF32 vs IEEE FP32**:
  - When `torch.backends.cuda.matmul.allow_tf32` is True on GEMM/Conv ops, TF32 Tensor Cores (`MmaTF32Op` / `SM80_16x8x8_F32TF32TF32F32_TN` / `SM90_64xNx8_F32TF32TF32_SS`) accumulate in FP32 and match PyTorch cuBLAS within `1e-2`.
  - When `allow_tf32` is False (strict IEEE FP32 audit), fall back to FP32 FMA (`input_precision='ieee'` in Triton, or FP32 scalar/SIMT FMA in CUDA/CuTe) so `max_abs_err <= 1e-4`. Check `torch.backends.cuda.matmul.allow_tf32` at runtime if using TF32!
- Never mutate input tensors in-place; allocate output via `torch.empty(...)`.

---

## 2. Path A — CuTe C++ via `load_inline` (`sm_90a`, CUTLASS `/workspace/cutlass/include`)

### Boilerplate & Caching (Zero Recompile Overhead)
```python
import os, hashlib, torch
from torch.utils.cpp_extension import load_inline

_EXT_CACHE = {}

def _get_ext(cuda_src: str, cpp_src: str, functions: list[str]):
    key = hashlib.md5((cuda_src + cpp_src).encode()).hexdigest()[:12]
    if key not in _EXT_CACHE:
        cutlass_inc = os.path.join(os.environ.get("CUTLASS_PATH", "/workspace/cutlass"), "include")
        _EXT_CACHE[key] = load_inline(
            name=f"cute_gemm_{key}",
            cpp_sources=[cpp_src],
            cuda_sources=[cuda_src],
            functions=functions,
            extra_cuda_cflags=[
                "-O3", "-std=c++17", "-arch=sm_90a", "-Xptxas=-v",
                "--expt-relaxed-constexpr", f"-I{cutlass_inc}",
            ],
            extra_cflags=["-O3", "-std=c++17"],
            with_cuda=True,
        )
    return _EXT_CACHE[key]
```

### Core CuTe C++ Primitives (`#include <cute/tensor.hpp>`)
- **Layouts & Tensors**:
  - Row-major `(M, K)`: `auto mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(K, Int<1>{}));`
  - Col-major / Transposed `B` `(N, K)` (e.g. `nn.Linear` weight `[out_features, in_features]`): `auto mB = make_tensor(make_gmem_ptr(B), make_shape(N, K), make_stride(K, Int<1>{}));` (K-major for BOTH A and B -> `TN` layout, ideal for `SM80_16x8x8_F32TF32TF32F32_TN` and `SM90_64xNx8_F32TF32TF32_SS`!).
  - Tile slice: `auto gA = local_tile(mA, make_tile(Int<BM>{}, Int<BK>{}), make_coord(bx, _));`
- **Swizzled Shared Memory (Eliminates Bank Conflicts)**:
  - `using SmemLayoutAtom = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<_8, _32>, Stride<_32, _1>>{}));` (for FP32/TF32 K-major tiles) or `GMMA::Layout_K_SW128_Atom<tfloat32_t>` for Hopper WGMMA.
  - Tile to stages: `tile_to_shape(SmemLayoutAtom{}, make_shape(Int<BM>{}, Int<BK>{}, Int<STAGES>{}))`.
- **Async GMEM->SMEM Pipeline (`cp.async`, 128-bit vectorized)**:
  - `using G2SCopyAtom = Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, float>;` (requires 16-byte / 4-float alignment; use predicated `copy_if` or element fallback for unaligned irregular shapes like `M=8205, K=2949`!).
  - Software pipeline loop (`STAGES = 3` or `4`): issue `STAGES - 1` `cp_async_fence()` preloads before main K-loop; inside loop `cp_async_wait<STAGES - 2>(); __syncthreads();` -> MMA -> issue next stage `cp_async_fence()`.
- **Tensor Core MMA Atoms on Hopper (`sm_90a`)**:
  - **Warp TF32 MMA (universal, rock-solid on any M/N/K)**:
    - `TiledMMA`: `make_tiled_mma(SM80_16x8x8_F32TF32TF32F32_TN{}, Layout<Shape<_2, _2, _1>>{}, Tile<_32, _32, _8>{})` (128 threads = 4 warps; or `Layout<Shape<_4, _2, _1>>` = 256 threads for 128x128 tiles).
    - Convert FP32 -> TF32 automatically via `tfloat32_t` or `cute::cast<tfloat32_t>` before `cute::gemm(tiled_mma, tCrA, tCrB, tCrC)`.
  - **Hopper WGMMA TF32 (`sm_90a`, peak H200 throughput)**:
    - Requires 128-thread warpgroup (`GMMA::MMA_64x128x8_F32TF32TF32_SS<GMMA::Major::K, GMMA::Major::K>`), SMEM descriptor layout (`GMMA::Layout_K_SW128_Atom<tfloat32_t>`), `warpgroup_arrive(); cute::gemm(tiled_mma, tCsA, tCsB, tCrC); warpgroup_commit_batch(); warpgroup_wait<0>();`.
- **Fused Epilogue (Beats cuBLAS on L2 Tasks!)**:
  - Before writing `tCrC` back to `gC`, apply bias, scale, subtract, ReLU (`fmaxf(v, 0.0f)`), Swish (`v / (1.0f + expf(-v))`), GELU (`0.5f * v * (1.0f + erff(v * 0.70710678f))`), Hardtanh, Mish, or residual add **directly in registers**! Zero extra HBM round-trips.
  - For dynamic SMEM > 48 KB on H200 (up to 227 KB/SM): call `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);` before launch!
  - Always check `cudaGetLastError()` and pass `at::cuda::getCurrentCUDAStream()`.

---

## 3. Path B — CuTe Python DSL (`cutlass.cute` 4.6.2)

### Verified 4.6.2 Imports & Zero-Copy PyTorch Interop
```python
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import cutlass.utils as cutils
import cutlass.pipeline as cpipe
```
- Wrap PyTorch CUDA tensors zero-copy: `a_cute = from_dlpack(a.contiguous(), assumed_align=16)` (keep `assumed_align=4` if irregular/unaligned!).
- **Compile ONCE and cache on `self._compiled[(shape, dtype)]`** via `cute.compile(self._jit_fn, a_cute, b_cute, c_cute, stream)` — calling `@cute.jit` uncached per forward adds Python overhead!
- Pass active PyTorch stream: `import cuda.bindings.driver as cuda_drv` or `cutlass.torch.current_stream()`.
- **Verified Hopper MMA & Copy Atoms in `cutlass 4.6.2`**:
  - **FP32 / TF32 GEMM**: `cute.nvgpu.warp.MmaTF32Op(shape_mnk=(16, 8, 8))` + `cute.make_tiled_mma(...)` + `cute.nvgpu.cpasync.CopyG2SOp()` + `cute.arch.cp_async_commit_group()` / `cp_async_wait_group(...)` / `cute.arch.sync_threads()`.
  - **BF16 / FP16 GEMM (Hopper WGMMA + TMA)**: `cute.nvgpu.warpgroup.MmaF16BF16Op(...)`, `cutlass.utils.sm90_make_trivial_tiled_mma`, `sm90_make_smem_layout_a/b/epi`, `cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp`, `cutlass.pipeline.PipelineTmaAsync`, `cute.nvgpu.warpgroup.fence()` / `commit_group()` / `wait_group(0)`.
  - **Fused Epilogue & Math Ops**: `cute.math.exp`, `cute.math.erf`, `cute.math.tanh`, `cute.math.rsqrt`, `cute.where`, `cute.clamp`, `cute.max`, `cute.min` operate directly on register fragments (`TensorSSA`) before vectorized GMEM store.
  - **SMEM Allocation**: `smem = cutils.SmemAllocator()` -> `sA = smem.allocate_tensor(cutlass.Float32, sA_layout, byte_alignment=128)`.

---

## 4. Hopper GEMM Tuning & NCU Bottleneck Playbook
Read `ncu_metrics`, `bottleneck_diagnosis`, and `compiler_stats` (`ptxas_registers`, `ptxas_spill_stores`) before editing:
1. **`ptxas_spill_stores > 0` or `local_ld/st > 0` or `regs >= 200`**: Reduce tile `BM x BN` (e.g. `128x128 -> 128x64` or `64x128`), reduce `STAGES`, or add `__launch_bounds__(THREADS, 1)` / `2`.
2. **`smem_bank_conflicts > 10k`**: Replace flat SMEM layout with `Swizzle<3, 3, 3>` (or `GMMA::Layout_K_SW128_Atom`) or pad leading dim by `+4` floats.
3. **`low_tensor_core_util` (`tc_pct < 35%`)**: Switch from SIMT scalar FMA to TF32 MMA (`SM80_16x8x8_F32TF32TF32F32_TN` / `SM90_64x128x8_F32TF32TF32_SS` / `warp.MmaTF32Op`), increase `BK` (`16 -> 32`), and add 3-4 stage `cp.async` pipelining.
4. **Small `M` or `N`, huge `K` (e.g. `M=128, K=32768` or `L1_6`)**: Standard 2D grid underutilizes H200's **132 SMs**! Use **Split-K** (split `K` across `grid.z = 4..16` with workspace + fast reduction epilogue or `atomicAdd`) or **Warp-Specialized Persistent CTAs** with L2 tile swizzling (`GROUP_M = 8`).
5. **Triangular / Symmetric / Diagonal GEMMs**: Skip zero tiles (`if (block_m * BM > (block_n + 1) * BN) return;` for upper triangular, reverse for lower triangular) to cut FLOPs in half!
6. **`memory_bandwidth_bound` (`dram_pct >= 65%`) or `multi_kernel_overhead` (`launches >= 3`)**: Fuse bias, activations, scaling, residual add, or row-wise reduction directly into the GEMM epilogue so intermediate `[M, N]` never touches HBM!
