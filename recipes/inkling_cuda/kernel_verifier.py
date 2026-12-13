# ruff: noqa: E501
"""4-Gate GPU Kernel Verifier & Profiler Harness (Compile -> Oracle -> Warm Profile -> Reward).

Round 5 Hopper CuTe / NVCC / NCU Upgrade:
  - Full untruncated NVCC / ptxas / CuTe C++ / CuTe Python DSL (MLIR) diagnostic extraction
    (up to 4,000 chars) plus structured `-Xptxas=-v` register/spill/SMEM telemetry.
  - Persistent shared `TORCH_EXTENSIONS_DIR`, `CUTE_DSL_CACHE_DIR`, and `TRITON_CACHE_DIR`
    across Gate 2 -> Gate 3/4 -> NCU so inline CUDA / CuTe kernels compile once.
  - Automatic Hopper `TORCH_CUDA_ARCH_LIST="9.0a"` and `CUTLASS_PATH=/workspace/cutlass`
    (`CPATH` wired to `/workspace/cutlass/include`) for `#include <cute/tensor.hpp>`.
  - Hopper Tensor Core / WGMMA / SMEM bank-conflict / stall / local-spill NCU counters
    with safe fallback to core counters if an extended metric is unavailable, 400-char
    demangled kernel names, and deterministic bottleneck diagnosis tags.
  - AST + runtime backend classifier (`cute_dsl`, `cute_cpp`, `cuda_inline`, `triton`,
    `pytorch_fallback`) to audit and prevent trivial `torch.matmul` reward hacking.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CORE_NCU_METRICS = ",".join(
    [
        "gpu__time_duration.sum",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "l1tex__t_sector_hit_rate.pct",
        "lts__t_sector_hit_rate.pct",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
        "launch__registers_per_thread",
        "launch__shared_mem_per_block_dynamic",
    ]
)

DEFAULT_NCU_METRICS = ",".join(
    [
        "gpu__time_duration.sum",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
        "l1tex__t_sector_hit_rate.pct",
        "lts__t_sector_hit_rate.pct",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
        "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
        "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
        "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
        "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
        "launch__registers_per_thread",
        "launch__shared_mem_per_block_dynamic",
        "launch__shared_mem_per_block_static",
        "launch__grid_size",
        "launch__block_size",
    ]
)

_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", re.IGNORECASE
)
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem", re.IGNORECASE)
_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes\s+cmem\[0\]", re.IGNORECASE)
_PTXAS_FUNC_RE = re.compile(r"Compiling entry function\s+'([^']+)'", re.IGNORECASE)
_NVCC_ERR_LINE_RE = re.compile(
    r"(?:^|\n)(?:[^\n]*?(?:error:|fatal error:|ptxas (?:fatal|error)|undefined reference|"
    r"no matching function|static assertion failed|MLIR|DSLRuntimeError|OpError|"
    r"CompilationError|RuntimeError:|TypeError:|ValueError:|AttributeError:|ImportError:)[^\n]*)",
    re.IGNORECASE,
)


@dataclass
class GateResult:
    gate1_static_ok: bool = False
    gate1_warnings: list[str] | None = None
    gate2_compile_ok: bool = False
    gate2_compile_s: float = 0.0
    gate2_kernel_stats: dict[str, Any] | None = None
    gate3_correct_ok: bool = False
    gate3_max_abs_err: float | None = None
    gate3_edge_cases_passed: int = 0
    gate3_edge_cases_total: int = 0
    gate3_perturbation_ok: bool | None = None
    gate3_perturbation_findings: list[dict[str, Any]] | None = None
    gate4_baseline_ms: float | None = None
    gate4_candidate_ms: float | None = None
    gate4_speedup: float | None = None
    gate4_achieved_gbps: float | None = None
    gate4_profiler_top_ops: list[dict[str, Any]] | None = None
    gate4_ncu_metrics: dict[str, Any] | None = None
    gate4_nsys_summary: dict[str, Any] | None = None
    backend: str = "unknown"
    uses_custom_kernel: bool = False
    reward: float = 0.0
    verdict: str = "pending"
    error_detail: str = ""


def parse_ptxas_stats(text: str) -> dict[str, Any]:
    """Extract register count, spills, and shared memory usage from `-Xptxas=-v` output."""
    if not text:
        return {}
    stats: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    for line in text.splitlines():
        m_fn = _PTXAS_FUNC_RE.search(line)
        if m_fn:
            if cur:
                entries.append(cur)
            cur = {"entry": m_fn.group(1)[:180]}
            continue
        m_sp = _PTXAS_SPILL_RE.search(line)
        if m_sp:
            cur["spill_stores_bytes"] = int(m_sp.group(1))
            cur["spill_loads_bytes"] = int(m_sp.group(2))
        m_rg = _PTXAS_REGS_RE.search(line)
        if m_rg:
            cur["n_regs"] = int(m_rg.group(1))
            m_sm = _PTXAS_SMEM_RE.search(line)
            if m_sm:
                cur["smem_bytes"] = int(m_sm.group(1))
            m_cm = _PTXAS_CMEM_RE.search(line)
            if m_cm:
                cur["cmem0_bytes"] = int(m_cm.group(1))
    if cur:
        entries.append(cur)
    if entries:
        # Pick kernel with max registers (dominant compute kernel)
        dom = max(entries, key=lambda e: (e.get("n_regs", 0), e.get("smem_bytes", 0)))
        stats["ptxas_entries"] = entries[:4]
        if "n_regs" in dom:
            stats["ptxas_registers"] = dom["n_regs"]
        if "spill_stores_bytes" in dom:
            stats["ptxas_spill_stores"] = dom["spill_stores_bytes"]
            stats["ptxas_spill_loads"] = dom.get("spill_loads_bytes", 0)
        if "smem_bytes" in dom:
            stats["ptxas_smem_bytes"] = dom["smem_bytes"]
    return stats


def parse_nvcc_diagnostics(stdout: str, stderr: str, json_error: str = "", max_chars: int = 4000) -> str:
    """Build a high-signal, untruncated compiler/runtime diagnostic up to `max_chars`.

    Preserves the first concrete NVCC / ptxas / g++ / CuTe MLIR error block (not just the
    ninja tail `"Error building extension"`), plus Python traceback context.
    """
    combined = "\n".join(part for part in (stderr, stdout, json_error) if part and part.strip())
    if not combined.strip():
        return "compile_error (no diagnostic output)"

    lines = combined.splitlines()
    # Filter noisy ninja progress lines like "[1/3] /usr/local/cuda/bin/nvcc ..."
    error_indices = [
        i for i, ln in enumerate(lines)
        if re.search(
            r"(?:error:|fatal error:|ptxas (?:fatal|error)|undefined reference|"
            r"no matching function|static assertion failed|expected |cannot convert|"
            r"DSLRuntimeError|OpError|MLIR|CompilationError|Traceback \(most recent call last\))",
            ln,
            re.IGNORECASE,
        )
    ]
    if error_indices:
        # Capture contiguous windows around the first 3 error regions
        picked: list[str] = []
        used: set[int] = set()
        for idx in error_indices[:6]:
            lo = max(0, idx - 2)
            hi = min(len(lines), idx + 10)
            if picked and lo > max(used) + 1:
                picked.append("...")
            for j in range(lo, hi):
                if j not in used:
                    picked.append(lines[j])
                    used.add(j)
            if sum(len(s) + 1 for s in picked) >= max_chars - 500:
                break
        snippet = "\n".join(picked)
        # Append concise Python exception summary if not already included
        if json_error and json_error[:120] not in snippet:
            snippet = snippet + "\n--- Python exception ---\n" + json_error[:900]
        return snippet[:max_chars]

    # Fallback: keep head + tail so neither the first error nor the final exception is lost
    if len(combined) <= max_chars:
        return combined
    half = (max_chars - 40) // 2
    return combined[:half] + "\n... [middle truncated] ...\n" + combined[-half:]


def detect_custom_kernel_backend(
    source_code: str,
    profiler_top_ops: list[dict[str, Any]] | None = None,
) -> tuple[str, bool]:
    """Classify candidate backend and whether it actually launches a custom kernel."""
    src = source_code or ""
    has_cute_dsl = bool(
        re.search(r"\b(?:import\s+cutlass\.cute|from\s+cutlass\b|@cute\.kernel|@cute\.jit)\b", src)
    )
    has_cute_cpp = bool(
        re.search(r"#include\s*<cute/", src) or re.search(r"\bcute::(?:make_tensor|make_layout|gemm|copy)\b", src)
    )
    has_load_inline = bool(
        re.search(r"\bload_inline\s*\(|\bload_cuda\s*\(|cpp_extension", src)
        and re.search(r"__global__\s+void", src)
    )
    has_triton = bool(re.search(r"@triton\.(?:jit|autotune)", src))

    if has_cute_dsl:
        backend = "cute_dsl"
    elif has_cute_cpp and has_load_inline:
        backend = "cute_cpp"
    elif has_load_inline:
        backend = "cuda_inline"
    elif has_triton:
        backend = "triton"
    else:
        backend = "pytorch_fallback"

    uses_custom = backend != "pytorch_fallback"

    # Cross-check runtime profiler ops if available: detect dead/unused custom kernels
    # where >95% of CUDA time is spent in stock cuBLAS/cuDNN/ATen kernels without launching
    # any user kernel.
    if uses_custom and profiler_top_ops:
        stock_tokens = (
            "cublas",
            "cutlass::",  # note: PyTorch internal cutlass kernels have aten:: prefix or nvjet
            "nvjet_",
            "cudnn",
            "aten::",
            "void at::native::",
            "ampere_sgemm",
            "sm90_xmma_gemm",
            "volta_sgemm",
        )
        # If candidate defines CuTe C++ it may compile with cute::/cutlass:: in kernel name,
        # so only flag fallback when `ModelNew.forward` doesn't even invoke the custom kernel
        # or profiler shows exclusively `aten::mm`/`aten::addmm`/`aten::matmul`/`aten::linear`
        # with zero custom ops.
        names = [str(op.get("name", "")).lower() for op in profiler_top_ops]
        total_us = sum(float(op.get("cuda_us", 0.0)) for op in profiler_top_ops)
        if total_us > 0 and names:
            aten_only = all(
                any(tok in n for tok in ("aten::", "cublas", "nvjet_", "cudnn", "void at::native::"))
                and "triton" not in n
                and "cute" not in n
                and "kernel" not in n.replace("vectorized_elementwise_kernel", "")
                for n in names
            )
            if aten_only and backend in ("triton", "cuda_inline", "cute_dsl"):
                # Double-check AST: does ModelNew.forward actually call a non-torch op?
                if not re.search(r"\[[^\]]+\]\s*\(", src) and backend == "triton":
                    uses_custom = False
                    backend = "pytorch_fallback"
    return backend, uses_custom


def diagnose_ncu_bottleneck(metrics: dict[str, Any], speedup: float | None = None) -> str:
    """Deterministic Hopper NCU bottleneck diagnosis tag for multi-turn feedback."""
    if not metrics or "ncu_error" in metrics:
        return "no_ncu_telemetry"
    sm_pct = _to_float(metrics.get("sm__throughput.avg.pct_of_peak_sustained_elapsed"))
    dram_pct = _to_float(metrics.get("dram__throughput.avg.pct_of_peak_sustained_elapsed"))
    tc_pct = _to_float(metrics.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"))
    occ_pct = _to_float(metrics.get("sm__warps_active.avg.pct_of_peak_sustained_active"))
    long_sb = _to_float(
        metrics.get("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio")
    )
    barrier_st = _to_float(
        metrics.get("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio")
    )
    bank_ld = _to_float(metrics.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"))
    bank_st = _to_float(metrics.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"))
    local_ld = _to_float(metrics.get("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"))
    local_st = _to_float(metrics.get("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"))
    regs = _to_float(metrics.get("launch__registers_per_thread"))
    launches = int(metrics.get("ncu_kernel_launches") or 0)

    tags: list[str] = []
    if local_ld > 0 or local_st > 0 or regs >= 200:
        tags.append(
            f"register_spilling(regs={int(regs)},local_ld={int(local_ld)},local_st={int(local_st)}):"
            " reduce tile accumulators or add __launch_bounds__/smaller BK"
        )
    if (bank_ld + bank_st) > 10000:
        tags.append(
            f"smem_bank_conflicts(ld={int(bank_ld)},st={int(bank_st)}):"
            " apply Swizzle<3,3,3> or pad SMEM stride"
        )
    if tc_pct > 0 and tc_pct < 35.0 and sm_pct < 60.0:
        tags.append(
            f"low_tensor_core_util(tc={tc_pct:.1f}%,sm={sm_pct:.1f}%):"
            " increase tile M/N, use WGMMA/TF32 MMA + 3-4 stage TMA/cp.async pipeline"
        )
    elif tc_pct == 0 and sm_pct < 40.0 and dram_pct < 50.0:
        tags.append(
            f"underutilized_sm_and_hbm(sm={sm_pct:.1f}%,dram={dram_pct:.1f}%,occ={occ_pct:.1f}%):"
            " use Split-K / persistent CTA grid or larger tile/vectorized 128b loads"
        )
    if long_sb >= 0.35:
        tags.append(
            f"memory_latency_stall(long_scoreboard={long_sb:.2f}):"
            " add multi-stage async cp.async/TMA prefetching and L2 swizzled tile order"
        )
    if barrier_st >= 0.25:
        tags.append(
            f"barrier_stall(barrier={barrier_st:.2f}):"
            " overlap producer/consumer warpgroups or reduce __syncthreads() per K-step"
        )
    if dram_pct >= 65.0 and sm_pct < 55.0:
        tags.append(
            f"memory_bandwidth_bound(dram={dram_pct:.1f}%):"
            " fuse epilogue ops into GEMM store to eliminate intermediate HBM round-trips"
        )
    if launches >= 3 and (speedup is None or speedup < 1.2):
        tags.append(
            f"multi_kernel_overhead(launches={launches}):"
            " fuse post-GEMM activations/reductions into single kernel epilogue"
        )
    if not tags:
        tags.append(
            f"balanced_or_compute_bound(sm={sm_pct:.1f}%,tc={tc_pct:.1f}%,dram={dram_pct:.1f}%,occ={occ_pct:.1f}%):"
            " tune tile shape, cluster multicast, or fuse epilogue"
        )
    return " | ".join(tags[:3])


def run_gate1_static(source_code: str) -> tuple[bool, list[str], str]:
    """Parse Python/Triton/CuTe source and flag common GPU kernel hazards."""
    warnings: list[str] = []
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, warnings, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            decs = [ast.unparse(d) for d in node.decorator_list]
            if any("triton.jit" in d for d in decs):
                body_src = ast.unparse(node)
                if "program_id(" in body_src and "int64" not in body_src and "stride" in body_src:
                    warnings.append(
                        f"{node.name}: uses tl.program_id with strides without int64 promotion"
                    )
    if "load_inline(" in source_code and "-arch=sm_90a" not in source_code and "sm_90" in source_code:
        warnings.append("load_inline mentions sm_90; prefer -arch=sm_90a for Hopper WGMMA/TMA")
    return True, warnings, ""


def compute_verifiable_reward(
    *,
    compile_ok: bool,
    correct_ok: bool,
    speedup: float | None,
) -> float:
    """Continuous verifiable reward for GRPO / agentic rollback decisions."""
    if not compile_ok or not correct_ok:
        return 0.0
    if speedup is None or speedup <= 0.0:
        return 0.25
    if speedup < 0.95:
        return round(max(0.05, 0.25 - 0.20 * (1.0 - speedup)), 4)
    gain = min(max(speedup - 1.0, 0.0), 2.0) / 2.0
    return round(0.25 + 0.75 * gain, 4)


_COMPILE_HARNESS_TEMPLATE = r"""
import json, os, sys, time
sys.path.insert(0, {halo_root!r})
import torch

t0 = time.monotonic()
stats = {{}}
try:
    {setup_and_warmup_code}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ck = locals().get("compiled_kernel")
    if ck is not None and hasattr(ck, "n_regs"):
        stats["n_regs"] = int(getattr(ck, "n_regs", 0))
        stats["n_spills"] = int(getattr(ck, "n_spills", 0))
        meta = getattr(ck, "metadata", None)
        if meta is not None:
            stats["shared_bytes"] = int(getattr(meta, "shared", 0))
            stats["num_warps"] = int(getattr(meta, "num_warps", 0))
            stats["num_stages"] = int(getattr(meta, "num_stages", 0))
    print(json.dumps({{"compile_ok": True, "compile_s": round(time.monotonic() - t0, 3), "stats": stats}}))
except Exception as exc:
    import traceback
    tb = traceback.format_exc()
    print(json.dumps({{"compile_ok": False, "compile_s": round(time.monotonic() - t0, 3), "error": f"{{type(exc).__name__}}: {{exc}}\n{{tb[-1800:]}}"}}))
    sys.exit(1)
"""


_ORACLE_AND_BENCH_TEMPLATE = r"""
import json, os, sys, time
sys.path.insert(0, {halo_root!r})
import torch

def _bench_ms(fn, warmup=15, rep=60):
    try:
        import triton.testing
        return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))
    except Exception:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(rep):
            fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end) / rep)

try:
    {verify_and_bench_code}
except Exception as exc:
    import traceback
    tb = traceback.format_exc()
    print(json.dumps({{"correct_ok": False, "error": f"{{type(exc).__name__}}: {{exc}}\n{{tb[-1800:]}}"}}))
    sys.exit(1)
"""


def _build_kernel_env(
    *,
    triton_cache_dir: str,
    torch_extensions_dir: str | None = None,
    cute_cache_dir: str | None = None,
    cutlass_path: str | None = None,
) -> dict[str, str]:
    """Prepare shared Hopper JIT/NVCC/CuTe environment variables across subprocesses."""
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = triton_cache_dir
    base_cache = Path(triton_cache_dir).parent
    ext_dir = torch_extensions_dir or str(base_cache / "torch_extensions")
    cute_dir = cute_cache_dir or str(base_cache / "cute_dsl_cache")
    Path(triton_cache_dir).mkdir(parents=True, exist_ok=True)
    Path(ext_dir).mkdir(parents=True, exist_ok=True)
    Path(cute_dir).mkdir(parents=True, exist_ok=True)

    env["TORCH_EXTENSIONS_DIR"] = ext_dir
    env["CUTE_DSL_CACHE_DIR"] = cute_dir
    env.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    env.setdefault("MAX_JOBS", "8")

    # Wire CUTLASS C++ headers (`#include <cute/tensor.hpp>`) if installed
    cpath_root = cutlass_path or env.get("CUTLASS_PATH") or "/workspace/cutlass"
    cutlass_inc = Path(cpath_root) / "include"
    if cutlass_inc.exists():
        env["CUTLASS_PATH"] = cpath_root
        existing_cpath = env.get("CPATH", "")
        inc_str = str(cutlass_inc)
        if inc_str not in existing_cpath.split(os.pathsep):
            env["CPATH"] = f"{inc_str}{os.pathsep}{existing_cpath}" if existing_cpath else inc_str
    return env


def _run_subprocess(
    code: str,
    *,
    python_bin: str,
    triton_cache_dir: str,
    timeout_s: float,
    torch_extensions_dir: str | None = None,
    cute_cache_dir: str | None = None,
    cutlass_path: str | None = None,
) -> tuple[int, str, str]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(code)
        script_path = Path(tf.name)
    env = _build_kernel_env(
        triton_cache_dir=triton_cache_dir,
        torch_extensions_dir=torch_extensions_dir,
        cute_cache_dir=cute_cache_dir,
        cutlass_path=cutlass_path,
    )
    try:
        proc = subprocess.run(
            [python_bin, str(script_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=env,
            check=False,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        out_s = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err_s = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        return 124, out_s, f"timeout after {timeout_s}s\n{err_s[-1200:]}"
    finally:
        try:
            script_path.unlink(missing_ok=True)
        except OSError:
            pass


def _last_json_line(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    return None


def _to_float(val: Any) -> float:
    try:
        return float(str(val).replace(",", "").strip())
    except (TypeError, ValueError):
        return 0.0


def _parse_ncu_raw_csv(stdout: str) -> dict[str, Any]:
    """Parse `ncu --page raw --csv` across multiple launches and select the dominant kernel."""
    lines = [line for line in stdout.splitlines() if line.strip() and not line.startswith("==")]
    header = next(
        (i for i, line in enumerate(lines) if line.lstrip().startswith(('"ID",', 'ID,'))
         and 'Kernel Name' in line),
        None,
    )
    if header is None:
        return {}
    reader = csv.DictReader(io.StringIO("\n".join(lines[header:])))
    skip_cols = {"ID", "Process ID", "Process Name", "Host Name", "Context", "Stream"}
    records: list[dict[str, str]] = []
    for row in reader:
        if not (row.get("ID") or "").strip().isdigit():
            continue
        rec: dict[str, str] = {}
        for k, v in row.items():
            if not k or v is None or not str(v).strip():
                continue
            ks = k.strip()
            if ks in skip_cols:
                continue
            rec[ks] = str(v).strip()
        if rec:
            records.append(rec)
    if not records:
        return {}

    def _rank_key(rec: dict[str, str]) -> tuple[float, int]:
        dur = _to_float(rec.get("gpu__time_duration.sum"))
        kname = rec.get("Kernel Name", "").lower()
        is_helper = any(tok in kname for tok in ("fill_functor", "vectorized_elementwise_kernel", "direct_copy"))
        return (dur, 0 if is_helper else 1)

    ranked = sorted(records, key=_rank_key, reverse=True)
    best = dict(ranked[0])
    top_kernels = []
    for rec in ranked[:5]:
        top_kernels.append({
            "kernel": rec.get("Kernel Name", "")[:400],
            "duration": rec.get("gpu__time_duration.sum", ""),
            "sm_pct": rec.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", ""),
            "tc_pct": rec.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active", ""),
            "dram_pct": rec.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", ""),
            "occ_pct": rec.get("sm__warps_active.avg.pct_of_peak_sustained_active", ""),
            "regs": rec.get("launch__registers_per_thread", ""),
            "smem_dyn": rec.get("launch__shared_mem_per_block_dynamic", ""),
            "smem_static": rec.get("launch__shared_mem_per_block_static", ""),
            "grid": rec.get("launch__grid_size", rec.get("Grid Size", "")),
            "block": rec.get("launch__block_size", rec.get("Block Size", "")),
        })
    best["ncu_kernel_name"] = best.get("Kernel Name", "")[:400]
    best["ncu_kernel_launches"] = len(records)
    best["ncu_top_kernels"] = top_kernels
    return best


def _run_ncu_profile(
    code: str,
    *,
    python_bin: str,
    triton_cache_dir: str,
    torch_extensions_dir: str | None = None,
    cute_cache_dir: str | None = None,
    cutlass_path: str | None = None,
    ncu_bin: str = "ncu",
    ncu_kernel_regex: str | None = None,
    ncu_metrics: str = DEFAULT_NCU_METRICS,
    timeout_s: float = 120.0,
    ncu_range: str | None = None,
    ncu_launch_count: int = 16,
) -> dict[str, Any]:
    """Run `ncu` hardware-counter profiling with automatic fallback to core metrics on unsupported metric names."""
    env = _build_kernel_env(
        triton_cache_dir=triton_cache_dir,
        torch_extensions_dir=torch_extensions_dir,
        cute_cache_dir=cute_cache_dir,
        cutlass_path=cutlass_path,
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        script_path = Path(f.name)

    def _exec_ncu(metrics_csv: str) -> tuple[int, str, str]:
        cmd = [
            ncu_bin,
            "--clock-control",
            "none",
            "--launch-count",
            str(ncu_launch_count),
            "--metrics",
            metrics_csv,
            "--page",
            "raw",
            "--csv",
        ]
        if ncu_range:
            cmd.extend(["--nvtx", "--nvtx-include", f"{ncu_range}/"])
        if ncu_kernel_regex:
            cmd.extend(["--kernel-name", f"regex:{ncu_kernel_regex}"])
        cmd.extend([python_bin, str(script_path)])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=env,
            check=False,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""

    try:
        rc, out, err = _exec_ncu(ncu_metrics)
        if rc != 0 and ncu_metrics != CORE_NCU_METRICS:
            # Retry with core metrics if an extended Hopper counter name is rejected
            rc2, out2, err2 = _exec_ncu(CORE_NCU_METRICS)
            if rc2 == 0:
                parsed = _parse_ncu_raw_csv(out2)
                if parsed:
                    parsed["ncu_metric_fallback"] = True
                    return parsed
            err_tail = (err or out or err2 or out2 or f"rc={rc}")[-1500:]
            return {"ncu_error": err_tail}
        if rc != 0:
            err_tail = (err or out or f"rc={rc}")[-1500:]
            return {"ncu_error": err_tail}
        metrics = _parse_ncu_raw_csv(out)
        if not metrics and ncu_metrics != CORE_NCU_METRICS:
            rc2, out2, _ = _exec_ncu(CORE_NCU_METRICS)
            if rc2 == 0:
                metrics = _parse_ncu_raw_csv(out2)
                if metrics:
                    metrics["ncu_metric_fallback"] = True
        return metrics or {"ncu_error": f"No hardware-counter records for selected launch; tail={(err or out)[-600:]}"}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ncu_error": str(exc)[:1500]}
    finally:
        try:
            script_path.unlink(missing_ok=True)
        except OSError:
            pass


def _run_nsys_summary(
    code: str,
    *,
    python_bin: str,
    triton_cache_dir: str,
    torch_extensions_dir: str | None = None,
    cute_cache_dir: str | None = None,
    cutlass_path: str | None = None,
    nsys_bin: str = "nsys",
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Run lightweight `nsys profile --stats=true` to summarize CUDA kernel launches & API overhead."""
    env = _build_kernel_env(
        triton_cache_dir=triton_cache_dir,
        torch_extensions_dir=torch_extensions_dir,
        cute_cache_dir=cute_cache_dir,
        cutlass_path=cutlass_path,
    )
    with tempfile.TemporaryDirectory(prefix="halo_nsys_") as td:
        td_path = Path(td)
        script_path = td_path / "profile_nsys.py"
        script_path.write_text(code, encoding="utf-8")
        out_base = td_path / "trace"
        cmd = [
            nsys_bin,
            "profile",
            "--trace=cuda,nvtx",
            "--stats=true",
            "--force-overwrite=true",
            "-o",
            str(out_base),
            python_bin,
            str(script_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                return {"nsys_error": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-1000:]}
            out = proc.stdout or ""
            sections: dict[str, list[str]] = {}
            cur = None
            for line in out.splitlines():
                if "cuda_gpu_kern_sum" in line or "CUDA GPU Kernel Summary" in line:
                    cur = "gpu_kern_sum"
                    sections[cur] = []
                elif "cuda_api_sum" in line or "CUDA API Summary" in line:
                    cur = "cuda_api_sum"
                    sections[cur] = []
                elif "nvtx_sum" in line or "NVTX Range Summary" in line:
                    cur = "nvtx_sum"
                    sections[cur] = []
                elif cur is not None:
                    if line.strip().startswith("Processing") or (not line.strip() and len(sections[cur]) > 3):
                        cur = None
                    elif len(sections[cur]) < 10:
                        sections[cur].append(line.rstrip())
            return sections or {"nsys_tail": out[-600:]}
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"nsys_error": str(exc)[:1000]}


def verify_kernel_candidate(
    *,
    candidate_source: str,
    setup_and_warmup_code: str,
    verify_and_bench_code: str,
    halo_root: str,
    python_bin: str = sys.executable,
    triton_cache_dir: str = "/mnt/halo/triton_cache",
    torch_extensions_dir: str | None = None,
    cute_cache_dir: str | None = None,
    cutlass_path: str | None = None,
    compile_timeout_s: float = 180.0,
    bench_timeout_s: float = 120.0,
    enable_ncu: bool = False,
    ncu_if_speedup_below: float | None = None,
    ncu_bin: str = "ncu",
    ncu_kernel_regex: str | None = None,
    ncu_metrics: str = DEFAULT_NCU_METRICS,
    ncu_profile_code: str | None = None,
    ncu_range: str | None = None,
    enable_nsys: bool = False,
    nsys_bin: str = "nsys",
) -> GateResult:
    """Execute all 4 gates in isolated subprocesses with shared compile cache & rich NVCC/NCU telemetry."""
    res = GateResult()
    res.backend, res.uses_custom_kernel = detect_custom_kernel_backend(candidate_source)

    # Gate 1: Static / AST check
    ok1, warns1, err1 = run_gate1_static(candidate_source)
    res.gate1_static_ok = ok1
    res.gate1_warnings = warns1
    if not ok1:
        res.verdict = "static_error"
        res.error_detail = err1
        return res

    # Gate 2: Separate JIT / NVCC / CuTe compile subprocess
    compile_script = _COMPILE_HARNESS_TEMPLATE.format(
        halo_root=halo_root,
        setup_and_warmup_code=textwrap.indent(setup_and_warmup_code.strip(), "    ").lstrip(),
    )
    rc2, out2, err2 = _run_subprocess(
        compile_script,
        python_bin=python_bin,
        triton_cache_dir=triton_cache_dir,
        torch_extensions_dir=torch_extensions_dir,
        cute_cache_dir=cute_cache_dir,
        cutlass_path=cutlass_path,
        timeout_s=compile_timeout_s,
    )
    j2 = _last_json_line(out2) or {}
    res.gate2_compile_ok = rc2 == 0 and bool(j2.get("compile_ok"))
    res.gate2_compile_s = float(j2.get("compile_s", 0.0))
    stats = dict(j2.get("stats") or {})
    ptxas = parse_ptxas_stats(err2 + "\n" + out2)
    if ptxas:
        stats.update(ptxas)
    res.gate2_kernel_stats = stats
    if not res.gate2_compile_ok:
        res.verdict = "compile_error"
        res.error_detail = parse_nvcc_diagnostics(
            stdout=out2, stderr=err2, json_error=str(j2.get("error") or ""), max_chars=4000
        )
        return res

    # Gate 3 & 4: Fresh warm-cache subprocess for oracle + warm benchmark
    bench_script = _ORACLE_AND_BENCH_TEMPLATE.format(
        halo_root=halo_root,
        verify_and_bench_code=textwrap.indent(verify_and_bench_code.strip(), "    ").lstrip(),
    )
    rc3, out3, err3 = _run_subprocess(
        bench_script,
        python_bin=python_bin,
        triton_cache_dir=triton_cache_dir,
        torch_extensions_dir=torch_extensions_dir,
        cute_cache_dir=cute_cache_dir,
        cutlass_path=cutlass_path,
        timeout_s=bench_timeout_s,
    )
    j3 = _last_json_line(out3) or {}
    res.gate3_correct_ok = rc3 == 0 and bool(j3.get("correct_ok"))
    res.gate3_max_abs_err = j3.get("max_abs_err")
    res.gate3_edge_cases_passed = int(j3.get("edge_passed", 0))
    res.gate3_edge_cases_total = int(j3.get("edge_total", 0))
    res.gate3_perturbation_ok = j3.get("perturbation_ok")
    res.gate3_perturbation_findings = j3.get("perturbation_findings")
    if not res.gate3_correct_ok:
        res.verdict = "numerical_error"
        if j3.get("perturbation_findings"):
            res.error_detail = f"perturbation_gate failed: {json.dumps(j3['perturbation_findings'])[:3500]}"
        elif j3.get("error") or err3:
            res.error_detail = parse_nvcc_diagnostics(
                stdout=out3, stderr=err3, json_error=str(j3.get("error") or ""), max_chars=4000
            )
        else:
            res.error_detail = (
                f"Passed {res.gate3_edge_cases_passed}/{res.gate3_edge_cases_total} numerical cases "
                f"(max_abs_err={res.gate3_max_abs_err})"
            )
        return res

    res.gate4_baseline_ms = j3.get("baseline_ms")
    res.gate4_candidate_ms = j3.get("candidate_ms")
    if res.gate4_baseline_ms and res.gate4_candidate_ms and res.gate4_candidate_ms > 0:
        res.gate4_speedup = round(float(res.gate4_baseline_ms) / float(res.gate4_candidate_ms), 4)
    res.gate4_achieved_gbps = j3.get("achieved_gbps")
    res.gate4_profiler_top_ops = j3.get("profiler_top_ops")
    res.backend, res.uses_custom_kernel = detect_custom_kernel_backend(
        candidate_source, res.gate4_profiler_top_ops
    )
    should_profile = (
        ncu_if_speedup_below is None
        or res.gate4_speedup is None
        or res.gate4_speedup < ncu_if_speedup_below
    )
    if (enable_ncu or enable_nsys) and should_profile:
        profile_script = compile_script
        if ncu_profile_code is not None:
            profile_script = _COMPILE_HARNESS_TEMPLATE.format(
                halo_root=halo_root,
                setup_and_warmup_code=textwrap.indent(ncu_profile_code.strip(), "    ").lstrip(),
            )
        if enable_ncu:
            ncu_m = _run_ncu_profile(
                profile_script,
                python_bin=python_bin,
                triton_cache_dir=triton_cache_dir,
                torch_extensions_dir=torch_extensions_dir,
                cute_cache_dir=cute_cache_dir,
                cutlass_path=cutlass_path,
                ncu_bin=ncu_bin,
                ncu_kernel_regex=ncu_kernel_regex,
                ncu_metrics=ncu_metrics,
                timeout_s=bench_timeout_s,
                ncu_range=ncu_range,
            )
            if isinstance(ncu_m, dict) and "ncu_error" not in ncu_m:
                ncu_m["bottleneck_diagnosis"] = diagnose_ncu_bottleneck(ncu_m, res.gate4_speedup)
            res.gate4_ncu_metrics = ncu_m
        if enable_nsys:
            res.gate4_nsys_summary = _run_nsys_summary(
                profile_script,
                python_bin=python_bin,
                triton_cache_dir=triton_cache_dir,
                torch_extensions_dir=torch_extensions_dir,
                cute_cache_dir=cute_cache_dir,
                cutlass_path=cutlass_path,
                nsys_bin=nsys_bin,
                timeout_s=bench_timeout_s,
            )
    res.reward = compute_verifiable_reward(
        compile_ok=res.gate2_compile_ok,
        correct_ok=res.gate3_correct_ok,
        speedup=res.gate4_speedup,
    )
    res.verdict = "verified_speedup" if (res.gate4_speedup or 0) >= 1.05 else "verified_correct"
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="4-Gate GPU Kernel Verifier CLI (self-test)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        ok, warns, err = run_gate1_static("def f(x):\n    return x + 1\n")
        sample_ptxas = (
            "ptxas info    : Compiling entry function '_Z10gemm_cutePfS_S_iii' for 'sm_90a'\n"
            "ptxas info    : Used 128 registers, 98304 bytes smem, 384 bytes cmem[0]\n"
            "ptxas info    : 0 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
        )
        print(
            json.dumps(
                {
                    "static_ok": ok,
                    "warnings": warns,
                    "err": err,
                    "ptxas": parse_ptxas_stats(sample_ptxas),
                    "backend_cute_cpp": detect_custom_kernel_backend("#include <cute/tensor.hpp>\nload_inline(__global__ void k(){})"),
                    "backend_cute_dsl": detect_custom_kernel_backend("import cutlass.cute as cute\n@cute.kernel\ndef k(): pass"),
                    "backend_fallback": detect_custom_kernel_backend("class ModelNew(nn.Module):\n def forward(self, a, b): return torch.matmul(a, b)"),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
