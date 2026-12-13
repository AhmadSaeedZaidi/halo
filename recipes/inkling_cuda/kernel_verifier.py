# ruff: noqa: E501
"""4-Gate GPU Kernel Verifier & Profiler Harness (Compile -> Oracle -> Warm Profile -> Reward).

Serves TWO purposes in the Inkling-2-Mini CUDA/Triton Kernel Agent:
  1. Deterministic GRPO / RL reward verifier on Modal H100/H200.
  2. Tool backend for the multi-turn Profiler-Driven Recursive Optimization Agent Loop.

The 4 Strict Gates (with compilation strictly separated from warm execution):
  - Gate 1 (Static/AST, CPU): `ast.parse` + Triton/Python static hygiene checks
    (e.g. `tl.program_id` 64-bit cast hygiene, syntax validity).
  - Gate 2 (Separate JIT Compile Subprocess, GPU): Runs a compile-only warmup subprocess
    populating persistent `TRITON_CACHE_DIR` and extracts compiled Triton metadata
    (`n_regs`, `n_spills`, `shared`, `num_warps`, `num_stages`) when available.
  - Gate 3 (Numerical & Edge-Case Oracle Subprocess, GPU): Runs forward (+ optional backward)
    against an FP32 reference across standard + edge-case shapes/dtypes; hard 0.0 reward on
    any NaN/Inf mismatch or `max_abs_err > tol`.
  - Gate 4 (Warm-Cache Profiler Subprocess, GPU): Measures warm latency via CUDA events /
    `triton.testing.do_bench` (and optional `torch.profiler` breakdown), computes exact
    speedup (`baseline_ms / candidate_ms`), achieved HBM GB/s, and continuous verifiable reward:
        reward = 0.0                                         if not (compile_ok and correct_ok)
        reward = 0.25 + 0.75 * clamp((speedup - 1.0)/2.0, 0, 1)  if correct_ok
    (plus -0.10 penalty if speedup < 0.95 to discourage regressions).
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_NCU_METRICS = ",".join(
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
    reward: float = 0.0
    verdict: str = "pending"
    error_detail: str = ""


def run_gate1_static(source_code: str) -> tuple[bool, list[str], str]:
    """Parse Python/Triton source and flag common GPU kernel hazards."""
    warnings: list[str] = []
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, warnings, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    # Check for Triton kernels with potential 32-bit program_id overflow
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            decs = [ast.unparse(d) for d in node.decorator_list]
            if any("triton.jit" in d for d in decs):
                body_src = ast.unparse(node)
                if "program_id(" in body_src and "int64" not in body_src and "stride" in body_src:
                    warnings.append(
                        f"{node.name}: uses tl.program_id with strides without int64 promotion"
                    )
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
        # Correct but regressed performance -> small positive floor minus regression penalty
        return round(max(0.05, 0.25 - 0.20 * (1.0 - speedup)), 4)
    # 1.0x -> 0.25, 2.0x -> 0.625, >=3.0x -> 1.00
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
    # Best-effort Triton compiled-kernel metadata extraction if `compiled_kernel` is bound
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
    print(json.dumps({{"compile_ok": False, "compile_s": round(time.monotonic() - t0, 3), "error": f"{{type(exc).__name__}}: {{exc}}"}}))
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
    print(json.dumps({{"correct_ok": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}))
    sys.exit(1)
"""


def _run_subprocess(
    code: str,
    *,
    python_bin: str,
    triton_cache_dir: str,
    timeout_s: float,
) -> tuple[int, str, str]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(code)
        script_path = Path(tf.name)
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = triton_cache_dir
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
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout_s}s"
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
    skip_cols = {"ID", "Process ID", "Process Name", "Host Name", "Context", "Stream", "Block Size", "Grid Size"}
    records: list[dict[str, str]] = []
    for row in reader:
        # Skip units row (where ID is blank)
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

    # Rank launches by GPU duration (descending); fall back to first non-helper launch if duration missing
    def _rank_key(rec: dict[str, str]) -> tuple[float, int]:
        dur = _to_float(rec.get("gpu__time_duration.sum"))
        kname = rec.get("Kernel Name", "").lower()
        is_helper = any(tok in kname for tok in ("fill_functor", "vectorized_elementwise_kernel", "direct_copy"))
        return (dur, 0 if is_helper else 1)

    ranked = sorted(records, key=_rank_key, reverse=True)
    best = dict(ranked[0])
    top_kernels = []
    for rec in ranked[:3]:
        top_kernels.append({
            "kernel": rec.get("Kernel Name", "")[:120],
            "duration": rec.get("gpu__time_duration.sum", ""),
            "sm_pct": rec.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", ""),
            "dram_pct": rec.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", ""),
            "occ_pct": rec.get("sm__warps_active.avg.pct_of_peak_sustained_active", ""),
            "regs": rec.get("launch__registers_per_thread", ""),
            "smem_dyn": rec.get("launch__shared_mem_per_block_dynamic", ""),
        })
    best["ncu_kernel_name"] = best.get("Kernel Name", "")[:160]
    best["ncu_kernel_launches"] = len(records)
    best["ncu_top_kernels"] = top_kernels
    return best


def _run_ncu_profile(
    code: str,
    *,
    python_bin: str,
    triton_cache_dir: str,
    ncu_bin: str = "ncu",
    ncu_kernel_regex: str | None = None,
    ncu_metrics: str = DEFAULT_NCU_METRICS,
    timeout_s: float = 120.0,
    ncu_range: str | None = None,
    ncu_launch_count: int = 16,
) -> dict[str, Any]:
    """Run `ncu` hardware-counter profiling across up to `ncu_launch_count` launches in the NVTX range."""
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = triton_cache_dir
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        script_path = Path(f.name)
    cmd = [
        ncu_bin,
        "--clock-control",
        "none",
        "--launch-count",
        str(ncu_launch_count),
        "--metrics",
        ncu_metrics,
        "--page",
        "raw",
        "--csv",
    ]
    if ncu_range:
        cmd.extend(["--nvtx", "--nvtx-include", f"{ncu_range}/"])
    if ncu_kernel_regex:
        cmd.extend(["--kernel-name", f"regex:{ncu_kernel_regex}"])
    cmd.extend([python_bin, str(script_path)])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-300:]
            return {"ncu_error": err_tail}
        metrics = _parse_ncu_raw_csv(proc.stdout or "")
        return metrics or {"ncu_error": "No hardware-counter records for the selected launch"}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ncu_error": str(exc)[:300]}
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
    nsys_bin: str = "nsys",
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Run lightweight `nsys profile --stats=true` to summarize CUDA kernel launches & API overhead."""
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = triton_cache_dir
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
                timeout=timeout_s,
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                return {"nsys_error": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-300:]}
            out = proc.stdout or ""
            # Extract compact cuda_gpu_kern_sum + cuda_api_sum snippets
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
                    elif len(sections[cur]) < 8:
                        sections[cur].append(line.rstrip())
            return sections or {"nsys_tail": out[-400:]}
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"nsys_error": str(exc)[:300]}


def verify_kernel_candidate(
    *,
    candidate_source: str,
    setup_and_warmup_code: str,
    verify_and_bench_code: str,
    halo_root: str,
    python_bin: str = sys.executable,
    triton_cache_dir: str = "/mnt/halo/triton_cache",
    compile_timeout_s: float = 120.0,
    bench_timeout_s: float = 90.0,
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
    """Execute all 4 gates in isolated subprocesses with compile/warm separation."""
    res = GateResult()

    # Gate 1: Static / AST check
    ok1, warns1, err1 = run_gate1_static(candidate_source)
    res.gate1_static_ok = ok1
    res.gate1_warnings = warns1
    if not ok1:
        res.verdict = "static_error"
        res.error_detail = err1
        return res

    # Gate 2: Separate JIT compile subprocess
    compile_script = _COMPILE_HARNESS_TEMPLATE.format(
        halo_root=halo_root,
        setup_and_warmup_code=textwrap.indent(setup_and_warmup_code.strip(), "    ").lstrip(),
    )
    rc2, out2, err2 = _run_subprocess(
        compile_script,
        python_bin=python_bin,
        triton_cache_dir=triton_cache_dir,
        timeout_s=compile_timeout_s,
    )
    j2 = _last_json_line(out2) or {}
    res.gate2_compile_ok = rc2 == 0 and bool(j2.get("compile_ok"))
    res.gate2_compile_s = float(j2.get("compile_s", 0.0))
    res.gate2_kernel_stats = j2.get("stats") or {}
    if not res.gate2_compile_ok:
        res.verdict = "compile_error"
        res.error_detail = str(j2.get("error") or err2[-400:])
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
        res.error_detail = str(
            j3.get("error") or j3.get("perturbation_findings") or err3[-400:]
            or f"Passed {res.gate3_edge_cases_passed}/{res.gate3_edge_cases_total} numerical cases"
        )
        return res

    res.gate4_baseline_ms = j3.get("baseline_ms")
    res.gate4_candidate_ms = j3.get("candidate_ms")
    if res.gate4_baseline_ms and res.gate4_candidate_ms and res.gate4_candidate_ms > 0:
        res.gate4_speedup = round(float(res.gate4_baseline_ms) / float(res.gate4_candidate_ms), 4)
    res.gate4_achieved_gbps = j3.get("achieved_gbps")
    res.gate4_profiler_top_ops = j3.get("profiler_top_ops")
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
            res.gate4_ncu_metrics = _run_ncu_profile(
                profile_script,
                python_bin=python_bin,
                triton_cache_dir=triton_cache_dir,
                ncu_bin=ncu_bin,
                ncu_kernel_regex=ncu_kernel_regex,
                ncu_metrics=ncu_metrics,
                timeout_s=bench_timeout_s,
                ncu_range=ncu_range,
            )
        if enable_nsys:
            res.gate4_nsys_summary = _run_nsys_summary(
                profile_script,
                python_bin=python_bin,
                triton_cache_dir=triton_cache_dir,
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
        r_fast = compute_verifiable_reward(compile_ok=True, correct_ok=True, speedup=2.5)
        r_slow = compute_verifiable_reward(compile_ok=True, correct_ok=True, speedup=0.8)
        r_bad = compute_verifiable_reward(compile_ok=True, correct_ok=False, speedup=3.0)
        print(
            json.dumps(
                {
                    "static_ok": ok,
                    "warnings": warns,
                    "err": err,
                    "reward_2.5x": r_fast,
                    "reward_0.8x": r_slow,
                    "reward_incorrect": r_bad,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
