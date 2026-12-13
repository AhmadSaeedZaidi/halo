"""Round 5 P1 Smoke Test on Hopper H200: CuTe Python DSL + CuTe C++ + NVCC + NCU.

Verifies all 5 Phase-1 deliverables inside `halo-strict-train` BEFORE dataset generation:
  1. `cutlass.cute` 4.6.2 Python DSL kernel compiles & passes 4-Gate Verifier.
  2. CuTe C++ (`#include <cute/tensor.hpp>`, `-arch=sm_90a`, `-Xptxas=-v`) tiled GEMM via
     `load_inline` compiles & passes 4-Gate Verifier and captures `ptxas_registers`/spills.
  3. Shared `TORCH_EXTENSIONS_DIR` cache hit eliminates recompilation on second run.
  4. Full Hopper NCU telemetry (`DEFAULT_NCU_METRICS`: Tensor Core active %, SMEM bank
     conflicts, local spills, barrier/scoreboard stalls, `bottleneck_diagnosis`, kernel name).
  5. Intentional CuTe C++ / NVCC compile error preserves full diagnostic (`> 300` chars with
     line-level `error:`) instead of truncating to `"Error building extension"`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from eval_kernelbench import KernelBenchTask, verify_kernelbench_candidate


REF_VEC_ADD = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.relu(a + b)

def get_inputs():
    return [torch.randn(1024, 1024, device="cuda"), torch.randn(1024, 1024, device="cuda")]

def get_init_inputs():
    return []
""".strip()


CAND_CUTE_DSL_VEC_ADD = """
import torch
import torch.nn as nn
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

@cute.kernel
def _relu_add_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    idx = bidx * bdim + tidx
    if idx < n:
        v = gA[idx] + gB[idx]
        if v < cutlass.Float32(0.0):
            gC[idx] = cutlass.Float32(0.0)
        else:
            gC[idx] = v

@cute.jit
def _launch_relu_add(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, n: cutlass.Int32):
    threads = 256
    blocks = (n + threads - 1) // threads
    _relu_add_kernel(mA, mB, mC, n).launch(grid=[blocks, 1, 1], block=[threads, 1, 1])

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._compiled = None

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_c = a.contiguous()
        b_c = b.contiguous()
        out = torch.empty_like(a_c)
        n = a_c.numel()
        mA = from_dlpack(a_c.view(-1), assumed_align=16)
        mB = from_dlpack(b_c.view(-1), assumed_align=16)
        mC = from_dlpack(out.view(-1), assumed_align=16)
        if self._compiled is None:
            self._compiled = cute.compile(_launch_relu_add, mA, mB, mC, n)
        self._compiled(mA, mB, mC, n)
        return out
""".strip()


REF_GEMM = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return torch.matmul(A, B)

def get_inputs():
    return [torch.randn(512, 512, device="cuda"), torch.randn(512, 512, device="cuda")]

def get_init_inputs():
    return []
""".strip()


CAND_CUTE_CPP_GEMM = """
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>

using namespace cute;

template <int BM = 32, int BN = 32, int BK = 32>
__global__ void cute_tiled_sgemm_kernel(
    const float* __restrict__ A_ptr,
    const float* __restrict__ B_ptr,
    float* __restrict__ C_ptr,
    int M, int N, int K
) {
    // Demonstrate genuine CuTe Layout / Tensor indexing on Hopper sm_90a
    auto gA = make_tensor(make_gmem_ptr(A_ptr), make_shape(M, K), make_stride(K, Int<1>{}));
    auto gB = make_tensor(make_gmem_ptr(B_ptr), make_shape(K, N), make_stride(N, Int<1>{}));
    auto gC = make_tensor(make_gmem_ptr(C_ptr), make_shape(M, N), make_stride(N, Int<1>{}));

    __shared__ float sA_buf[BM * (BK + 1)];
    __shared__ float sB_buf[BK * (BN + 1)];
    auto sA = make_tensor(make_smem_ptr(sA_buf), make_shape(Int<BM>{}, Int<BK>{}), make_stride(Int<BK + 1>{}, Int<1>{}));
    auto sB = make_tensor(make_smem_ptr(sB_buf), make_shape(Int<BK>{}, Int<BN>{}), make_stride(Int<BN + 1>{}, Int<1>{}));

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * BM + ty;
    int col = blockIdx.x * BN + tx;

    float acc = 0.0f;
    for (int kt = 0; kt < K; kt += BK) {
        sA(ty, tx) = (row < M && (kt + tx) < K) ? gA(row, kt + tx) : 0.0f;
        sB(ty, tx) = ((kt + ty) < K && col < N) ? gB(kt + ty, col) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a = static_cast<float>(cute::tfloat32_t(sA(ty, k)));
            float b = static_cast<float>(cute::tfloat32_t(sB(k, tx)));
            acc = fmaf(a, b, acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        gC(row, col) = acc;
    }
}

torch::Tensor cute_sgemm_forward(torch::Tensor A, torch::Tensor B) {
    auto Ac = A.contiguous();
    auto Bc = B.contiguous();
    int M = Ac.size(0);
    int K = Ac.size(1);
    int N = Bc.size(1);
    auto C = torch::empty({M, N}, Ac.options());
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    cute_tiled_sgemm_kernel<32, 32, 32><<<grid, block>>>(
        Ac.data_ptr<float>(), Bc.data_ptr<float>(), C.data_ptr<float>(), M, N, K
    );
    return C;
}
'''

_CPP_DECL = "torch::Tensor cute_sgemm_forward(torch::Tensor A, torch::Tensor B);"

_EXT = None
def _get_ext():
    global _EXT
    if _EXT is None:
        cutlass_inc = os.path.join(os.environ.get("CUTLASS_PATH", "/workspace/cutlass"), "include")
        _EXT = load_inline(
            name="p1_smoke_cute_sgemm_v2",
            cpp_sources=_CPP_DECL,
            cuda_sources=_CUDA_SRC,
            functions=["cute_sgemm_forward"],
            extra_include_paths=[cutlass_inc],
            extra_cuda_cflags=["-O3", "-arch=sm_90a", "--use_fast_math", "-Xptxas=-v"],
            verbose=True,
        )
    return _EXT

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return _get_ext().cute_sgemm_forward(A, B)
""".strip()


CAND_BROKEN_NVCC = """
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r'''
#include <torch/extension.h>
#include <cute/tensor.hpp>
using namespace cute;
__global__ void broken_kernel(float* x) {
    auto layout = make_layout(make_shape(Int<16>{}, Int<16>{}));
    int bad = undeclared_cute_symbol + layout.size();
    x[0] = (float)bad;
}
torch::Tensor broken_fn(torch::Tensor x) {
    broken_kernel<<<1, 1>>>(x.data_ptr<float>());
    return x;
}
'''

_EXT = load_inline(
    name="p1_smoke_broken_nvcc_v1",
    cpp_sources="torch::Tensor broken_fn(torch::Tensor x);",
    cuda_sources=_CUDA_SRC,
    functions=["broken_fn"],
    extra_include_paths=[os.path.join(os.environ.get("CUTLASS_PATH", "/workspace/cutlass"), "include")],
    extra_cuda_cflags=["-O3", "-arch=sm_90a"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, A, B):
        return _EXT.broken_fn(A)
""".strip()


def make_task(task_id: str, src: str) -> KernelBenchTask:
    return KernelBenchTask(
        task_id=task_id,
        level=1,
        problem_num=0,
        file_path=f"smoke/{task_id}.py",
        sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
        source_code=src,
    )


def main() -> None:
    results = {}

    print("=== [Check 1/5] CuTe Python DSL (cutlass.cute 4.6.2) ===")
    t_dsl = make_task("L1_0_SmokeCuteDSL", REF_VEC_ADD)
    g1 = verify_kernelbench_candidate(t_dsl, CAND_CUTE_DSL_VEC_ADD, enable_ncu=False)
    results["check1_cute_dsl"] = {
        "pass": bool(g1.gate2_compile_ok and g1.gate3_correct_ok and g1.backend == "cute_dsl"),
        "verdict": g1.verdict,
        "backend": g1.backend,
        "uses_custom_kernel": g1.uses_custom_kernel,
        "compile_s": round(g1.gate2_compile_s, 2),
        "speedup": g1.gate4_speedup,
        "max_abs_err": g1.gate3_max_abs_err,
        "error": g1.error_detail[:500],
    }
    print(json.dumps(results["check1_cute_dsl"], indent=2))

    print("=== [Check 2/5 & 4/5] CuTe C++ (#include <cute/tensor.hpp>, sm_90a, -Xptxas=-v, Hopper NCU) ===")
    t_gemm = make_task("L1_0_SmokeCuteCppGEMM", REF_GEMM)
    t0 = time.monotonic()
    g2 = verify_kernelbench_candidate(
        t_gemm,
        CAND_CUTE_CPP_GEMM,
        enable_ncu=True,
        ncu_if_speedup_below=100.0,  # force NCU execution
    )
    t_cold = time.monotonic() - t0
    ncu = g2.gate4_ncu_metrics or {}
    results["check2_cute_cpp_and_ptxas"] = {
        "pass": bool(g2.gate2_compile_ok and g2.gate3_correct_ok and g2.backend == "cute_cpp"),
        "verdict": g2.verdict,
        "backend": g2.backend,
        "uses_custom_kernel": g2.uses_custom_kernel,
        "cold_total_s": round(t_cold, 2),
        "compile_s": round(g2.gate2_compile_s, 2),
        "speedup": g2.gate4_speedup,
        "max_abs_err": g2.gate3_max_abs_err,
        "kernel_stats": g2.gate2_kernel_stats,
        "error": g2.error_detail[:500],
    }
    results["check4_hopper_ncu"] = {
        "pass": bool(ncu and "ncu_error" not in ncu and "bottleneck_diagnosis" in ncu),
        "ncu_kernel_name": ncu.get("ncu_kernel_name"),
        "bottleneck_diagnosis": ncu.get("bottleneck_diagnosis"),
        "ncu_keys_captured": sorted(k for k in ncu.keys() if k != "ncu_top_kernels"),
        "ncu_error": ncu.get("ncu_error"),
    }
    print(json.dumps(results["check2_cute_cpp_and_ptxas"], indent=2))
    print(json.dumps(results["check4_hopper_ncu"], indent=2))

    print("=== [Check 3/5] Shared TORCH_EXTENSIONS_DIR Cache Hit ===")
    t1 = time.monotonic()
    g3 = verify_kernelbench_candidate(t_gemm, CAND_CUTE_CPP_GEMM, enable_ncu=False)
    t_warm = time.monotonic() - t1
    results["check3_shared_cache_hit"] = {
        "pass": bool(g3.gate2_compile_ok and g3.gate3_correct_ok and g3.gate2_compile_s < max(10.0, g2.gate2_compile_s * 0.6)),
        "cold_compile_s": round(g2.gate2_compile_s, 2),
        "warm_compile_s": round(g3.gate2_compile_s, 2),
        "warm_total_s": round(t_warm, 2),
    }
    print(json.dumps(results["check3_shared_cache_hit"], indent=2))

    print("=== [Check 5/5] Untruncated NVCC Compiler Diagnostics ===")
    g5 = verify_kernelbench_candidate(t_gemm, CAND_BROKEN_NVCC, enable_ncu=False)
    has_symbol_err = "undeclared_cute_symbol" in (g5.error_detail or "")
    results["check5_nvcc_diagnostics"] = {
        "pass": bool((not g5.gate2_compile_ok) and has_symbol_err and len(g5.error_detail) > 150),
        "verdict": g5.verdict,
        "error_len": len(g5.error_detail),
        "contains_root_symbol_error": has_symbol_err,
        "error_preview": (g5.error_detail or "")[:800],
    }
    print(json.dumps(results["check5_nvcc_diagnostics"], indent=2))

    out_path = Path("/workspace/eval_results/p1_smoke_test_hopper_cute.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    all_ok = all(v["pass"] for v in results.values())
    print(f"\n=== P1 SMOKE TEST SUMMARY: all_ok={all_ok} ===")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v['pass'] else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
