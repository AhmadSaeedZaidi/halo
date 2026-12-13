# ruff: noqa: E501
"""KernelBench (Level 1 + Level 2) Real-Benchmark Evaluator for Inkling-2-Mini.

Evaluates Base vs SFT vs SFT+SDPG/RL apples-to-apples on the canonical external
ScalingIntelligence/KernelBench benchmark (zero train/eval leakage):
  - Pins exact KernelBench Git commit SHA in the eval manifest.
  - Evaluates a stratified 40-task subset (20 Level-1 + 20 Level-2) with
    identical seed, verifier build, and GPU SKU.
  - Wraps each KernelBench PyTorch reference module into a synthetic repo tree
    (`ref_model.py`, `kernel_candidate.py`, `repo_tree.txt`) and runs either
    single-shot or our multi-turn `agentic_opt_loop.py` + `kernel_verifier.py`
    (with optional `--enable-ncu` for Modal `ncu.2025` hardware counters).
  - Computes standard KernelBench metrics:
      compile@k, correct@k, fast_1, fast_1.2, mean_speedup, geomean_speedup,
      speedup_correct_only, round_gain, rollback_rate, ncu_gain.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from kernel_verifier import GateResult, verify_kernel_candidate

_TENSOR_CORE_OP_RE = re.compile(
    r"\b(?:nn\.(?:Linear|Bilinear|Conv[123]d|ConvTranspose[123]d|MultiheadAttention|LSTM|GRU|RNN)"
    r"|F\.(?:linear|bilinear|conv[123]d|conv_transpose[123]d|scaled_dot_product_attention)"
    r"|torch\.(?:matmul|mm|bmm|addmm|baddbmm|einsum|tensordot|mv|addr))\b|@"
)


def task_uses_tensor_cores(source_code: str) -> bool:
    """Return True if the PyTorch reference uses matmul/conv/attention ops affected by TF32."""
    return bool(_TENSOR_CORE_OP_RE.search(source_code or ""))


def ast_sha256(source_code: str) -> str:
    """Deterministic SHA-256 of normalized Python AST (ignores whitespace/comments/line numbers)."""
    dumped = ast.dump(ast.parse(source_code), include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def _env_allow_tf32() -> bool:
    return os.environ.get("INKLING_ALLOW_TF32", "1").strip().lower() not in ("0", "false", "no")

# Stratified 40-task KernelBench eval set (20 L1 + 20 L2, fixed IDs)
STRATIFIED_L1_IDS: tuple[int, ...] = (
    1, 3, 6, 7, 9, 14, 18, 22, 23, 25,
    26, 29, 33, 36, 40, 42, 47, 50, 53, 68,
)
STRATIFIED_L2_IDS: tuple[int, ...] = (
    1, 6, 12, 18, 23, 29, 34, 41, 47, 53,
    58, 63, 69, 74, 81, 86, 90, 93, 96, 99,
)

KERNELBENCH_REPO_URL = "https://github.com/ScalingIntelligence/KernelBench.git"


@dataclass
class KernelBenchTask:
    task_id: str
    level: int
    problem_num: int
    file_path: str
    sha256: str
    source_code: str


def ensure_kernelbench_checkout(repo_dir: Path, commit_sha: str | None = None) -> str:
    """Shallow-clone KernelBench if absent and return pinned HEAD commit SHA."""
    if not (repo_dir / ".git").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", KERNELBENCH_REPO_URL, str(repo_dir)],
            check=True,
        )
    if commit_sha:
        git = ["git", "-c", "safe.directory=*", "-C", str(repo_dir)]
        available = subprocess.run(
            [*git, "cat-file", "-e", f"{commit_sha}^{{commit}}"], capture_output=True,
        )
        if available.returncode:
            subprocess.run([*git, "fetch", "--depth", "1", "origin", commit_sha], check=True)
        subprocess.run([*git, "checkout", "--detach", commit_sha], check=True)
    proc = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def load_stratified_tasks(
    repo_dir: Path,
    l1_ids: tuple[int, ...] = STRATIFIED_L1_IDS,
    l2_ids: tuple[int, ...] = STRATIFIED_L2_IDS,
) -> list[KernelBenchTask]:
    """Load the stratified L1 + L2 KernelBench tasks with content SHA256 hashes."""
    tasks: list[KernelBenchTask] = []
    for level, ids in ((1, l1_ids), (2, l2_ids)):
        level_dir = repo_dir / "KernelBench" / f"level{level}"
        if not level_dir.exists():
            raise FileNotFoundError(f"KernelBench level directory not found: {level_dir}")
        by_num: dict[int, Path] = {}
        for p in sorted(level_dir.glob("*.py")):
            prefix = p.name.split("_", 1)[0]
            if prefix.isdigit():
                by_num[int(prefix)] = p
        for num in ids:
            if num not in by_num:
                raise FileNotFoundError(f"KernelBench L{level} problem {num} missing in {level_dir}")
            p = by_num[num]
            src = p.read_text(encoding="utf-8")
            sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
            tasks.append(
                KernelBenchTask(
                    task_id=f"L{level}_{p.stem}",
                    level=level,
                    problem_num=num,
                    file_path=str(p.relative_to(repo_dir)),
                    sha256=sha,
                    source_code=src,
                )
            )
    return tasks


def build_task_tree_card(task: KernelBenchTask, *, allow_tf32: bool | None = None) -> str:
    """Build a synthetic repo call-graph tree card matching agentic_opt_loop.py."""
    tf32 = _env_allow_tf32() if allow_tf32 is None else bool(allow_tf32)
    uses_tc = task_uses_tensor_cores(task.source_code)
    if tf32 and uses_tc:
        tol_desc = (
            "fp32 Tensor Core op (TF32-vs-TF32 enabled) -> rtol=atol=1e-2; "
            "fp16/bf16 -> 1e-2; every live parameter & buffer must also pass perturbation_gate."
        )
    elif tf32:
        tol_desc = (
            "non-matmul/conv fp32 op -> strict rtol=atol=1e-4; "
            "fp16/bf16 -> 1e-2; every live parameter & buffer must also pass perturbation_gate."
        )
    else:
        tol_desc = (
            "strict IEEE fp32 -> rtol=atol=1e-4 (set input_precision='ieee' in Triton tl.dot); "
            "fp16/bf16 -> 1e-2; every live parameter & buffer must also pass perturbation_gate."
        )
    return (
        f"KERNELBENCH TASK: {task.task_id} (Level {task.level})\n"
        f"├── ref_model.py  [PyTorch eager reference: Model, get_inputs(), get_init_inputs()]\n"
        f"└── kernel_candidate.py  [Target: ModelNew(nn.Module) drop-in replacement using Triton/CUDA]\n"
        f"CONTRACT:\n"
        f"  - ModelNew(*get_init_inputs()) must accept exact *get_inputs() tensors on CUDA.\n"
        f"  - Output shape, dtype, and numerical values must match Model within tolerance:\n"
        f"    {tol_desc}\n"
        f"  - Objective: maximize warm CUDA speedup vs eager PyTorch Model while passing 4-Gate Verifier."
    )


def verify_kernelbench_candidate(
    task: KernelBenchTask,
    candidate_code: str,
    *,
    python_bin: str = sys.executable,
    triton_cache_dir: str = "/mnt/halo/triton_cache",
    enable_ncu: bool = False,
    ncu_if_speedup_below: float | None = None,
    ncu_bin: str = "ncu",
    enable_nsys: bool = False,
    nsys_bin: str = "nsys",
    tolerance: float | None = None,
    perturbation_check: bool = True,
    measure_performance: bool = True,
) -> GateResult:
    """Run our 4-Gate Verifier (+ optional ncu/nsys) on a KernelBench ModelNew candidate.

    tolerance: when None (the default) the Gate-3 oracle uses an op-aware tolerance:
        - When INKLING_ALLOW_TF32=1 (default on Hopper): Tensor Core ops (matmul/conv)
          run TF32-vs-TF32 at rtol=atol=1e-2, while non-matmul/conv FP32 ops stay at
          strict 1e-4; fp16/bf16 use 1e-2.
        - When INKLING_ALLOW_TF32=0: all FP32 ops run strict IEEE FP32 at 1e-4.
        Pass a float to force a fixed value.

    perturbation_check: when True (the default) the oracle additionally runs
        perturbation_gate.perturbation_check, which fails any candidate that
        ignores or mis-scales a live parameter or buffer. See perturbation_gate.py.
    """
    uses_tc = task_uses_tensor_cores(task.source_code)
    with tempfile.TemporaryDirectory(prefix=f"kb_{task.task_id}_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "ref_model.py").write_text(task.source_code, encoding="utf-8")
        (tmp_dir / "kernel_candidate.py").write_text(candidate_code, encoding="utf-8")
        (tmp_dir / "perturbation_gate.py").write_text(
            (Path(__file__).parent / "perturbation_gate.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        setup_and_warmup = (
            "import os, torch\n"
            "import ref_model, kernel_candidate\n"
            "_ALLOW_TF32 = os.environ.get('INKLING_ALLOW_TF32', '1').strip().lower() not in ('0', 'false', 'no')\n"
            "torch.backends.cuda.matmul.allow_tf32 = _ALLOW_TF32\n"
            "torch.backends.cudnn.allow_tf32 = _ALLOW_TF32\n"
            "torch.manual_seed(42)\n"
            "init_inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref_model.get_init_inputs()]\n"
            "ref = ref_model.Model(*init_inputs).cuda().eval()\n"
            "cand = kernel_candidate.ModelNew(*init_inputs).cuda().eval()\n"
            "cand.load_state_dict(ref.state_dict(), strict=True)\n"
            "inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref_model.get_inputs()]\n"
            "with torch.no_grad():\n"
            "    _warm_inputs = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]\n"
            "    _ = cand(*_warm_inputs)\n"
        )
        profile_code = setup_and_warmup + (
            "torch.cuda.synchronize()\n"
            "_prof_inputs = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]\n"
            "with torch.no_grad(), torch.cuda.nvtx.range('inkling_candidate'):\n"
            "    cand(*_prof_inputs)\n"
            "    torch.cuda.synchronize()\n"
        )
        verify_and_bench = (
            "import os, torch\n"
            "import ref_model, kernel_candidate\n"
            "from statistics import median\n"
            "_ALLOW_TF32 = os.environ.get('INKLING_ALLOW_TF32', '1').strip().lower() not in ('0', 'false', 'no')\n"
            "_USES_TC = " + repr(uses_tc) + "\n"
            "torch.backends.cuda.matmul.allow_tf32 = _ALLOW_TF32\n"
            "torch.backends.cudnn.allow_tf32 = _ALLOW_TF32\n"
            "# Op-aware precision oracle: TF32-vs-TF32 (1e-2) only for matmul/conv ops when _ALLOW_TF32=True;\n"
            "# non-Tensor-Core FP32 ops and INKLING_ALLOW_TF32=0 stay at strict IEEE 1e-4.\n"
            "_FP32_TOL = 1e-2 if (_ALLOW_TF32 and _USES_TC) else 1e-4\n"
            "_TOL = {torch.float32: _FP32_TOL, torch.float16: 1e-2, torch.bfloat16: 1e-2}\n"
            "_FORCED_TOL = " + repr(tolerance) + "\n"
            "def _tol_for(dtype):\n"
            "    if _FORCED_TOL is not None:\n"
            "        return _FORCED_TOL\n"
            "    return _TOL.get(dtype, 1e-4)\n"
            "torch.manual_seed(42)\n"
            "init_inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref_model.get_init_inputs()]\n"
            "ref = ref_model.Model(*init_inputs).cuda().eval()\n"
            "cand = kernel_candidate.ModelNew(*init_inputs).cuda().eval()\n"
            "cand.load_state_dict(ref.state_dict(), strict=True)\n"
            "max_err = 0.0\n"
            "edge_passed = 0\n"
            "edge_total = 3\n"
            "for seed in (42, 43, 44):\n"
            "    torch.manual_seed(seed)\n"
            "    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref_model.get_inputs()]\n"
            "    with torch.no_grad():\n"
            "        ref_inputs = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]\n"
            "        y_ref = ref(*ref_inputs)\n"
            "        y_cand = cand(*inputs)\n"
            "    if y_cand.shape != y_ref.shape or y_cand.dtype != y_ref.dtype:\n"
            "        raise RuntimeError(f'output contract mismatch: {y_cand.shape}/{y_cand.dtype} vs {y_ref.shape}/{y_ref.dtype}')\n"
            "    if not torch.isfinite(y_cand).all() or not torch.isfinite(y_ref).all():\n"
            "        raise RuntimeError('NaN/Inf in reference or candidate output')\n"
            "    if any(isinstance(a, torch.Tensor) and not torch.equal(a, b) for a, b in zip(ref_inputs, inputs)):\n"
            "        raise RuntimeError('candidate input mutation differs from the reference')\n"
            "    err = (y_ref.float() - y_cand.float()).abs().max().item()\n"
            "    max_err = max(max_err, err)\n"
            "    _t = _tol_for(y_ref.dtype)\n"
            "    if torch.allclose(y_ref.float(), y_cand.float(), rtol=_t, atol=_t):\n"
            "        edge_passed += 1\n"
            "correct_ok = (edge_passed == edge_total)\n"
            "max_abs_err = max_err\n"
            "perturbation_ok = True\n"
            "perturbation_findings = []\n"
            "if correct_ok and " + repr(perturbation_check) + ":\n"
            "    import perturbation_gate\n"
            "    torch.manual_seed(42)\n"
            "    _ins = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref_model.get_inputs()]\n"
            "    _pc = perturbation_gate.perturbation_check(ref, cand, tuple(_ins), tolerance=_tol_for(y_ref.dtype))\n"
            "    perturbation_ok = bool(_pc['ok'])\n"
            "    perturbation_findings = _pc['findings']\n"
            "    correct_ok = correct_ok and perturbation_ok\n"
            "baseline_ms = None\n"
            "candidate_ms = None\n"
            "profiler_top_ops = None\n"
            "if correct_ok and " + repr(measure_performance) + ":\n"
            "    import triton.testing as tt\n"
            "    torch.manual_seed(42)\n"
            "    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref_model.get_inputs()]\n"
            "    with torch.no_grad():\n"
            "        models = {'reference': ref, 'candidate': cand}\n"
            "        samples = {name: [] for name in models}\n"
            "        for repeat in range(3):\n"
            "            order = tuple(models) if repeat % 2 == 0 else tuple(reversed(models))\n"
            "            for name in order:\n"
            "                model = models[name]\n"
            "                values = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]\n"
            "                samples[name].append(float(tt.do_bench(lambda: model(*values), warmup=25, rep=100)))\n"
            "        baseline_ms = median(samples['reference'])\n"
            "        candidate_ms = median(samples['candidate'])\n"
            "        try:\n"
            "            _p_in = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]\n"
            "            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:\n"
            "                cand(*_p_in)\n"
            "                torch.cuda.synchronize()\n"
            "            evts = [e for e in prof.key_averages() if getattr(e, 'device_time_total', getattr(e, 'cuda_time_total', 0)) > 0]\n"
            "            evts.sort(key=lambda e: getattr(e, 'device_time_total', getattr(e, 'cuda_time_total', 0)), reverse=True)\n"
            "            profiler_top_ops = [\n"
            "                {\n"
            "                    'name': e.key[:100],\n"
            "                    'calls': int(e.count),\n"
            "                    'cuda_us': round(float(getattr(e, 'device_time_total', getattr(e, 'cuda_time_total', 0))), 2),\n"
            "                }\n"
            "                for e in evts[:5]\n"
            "            ]\n"
            "        except Exception:\n"
            "            profiler_top_ops = None\n"
            "print(json.dumps({\n"
            "    'correct_ok': bool(correct_ok),\n"
            "    'max_abs_err': float(max_abs_err),\n"
            "    'edge_passed': int(edge_passed),\n"
            "    'edge_total': int(edge_total),\n"
            "    'perturbation_ok': bool(perturbation_ok),\n"
            "    'perturbation_findings': perturbation_findings,\n"
            "    'baseline_ms': baseline_ms,\n"
            "    'candidate_ms': candidate_ms,\n"
            "    'profiler_top_ops': profiler_top_ops,\n"
            "}))\n"
        )
        return verify_kernel_candidate(
            candidate_source=candidate_code,
            setup_and_warmup_code=setup_and_warmup,
            verify_and_bench_code=verify_and_bench,
            halo_root=str(tmp_dir),
            python_bin=python_bin,
            triton_cache_dir=triton_cache_dir,
            enable_ncu=enable_ncu,
            ncu_if_speedup_below=ncu_if_speedup_below,
            ncu_bin=ncu_bin,
            ncu_profile_code=profile_code,
            ncu_range="inkling_candidate",
            enable_nsys=enable_nsys,
            nsys_bin=nsys_bin,
        )


def aggregate_kernelbench_metrics(task_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute canonical KernelBench fast_p + multi-turn metrics across evaluated tasks."""
    n = len(task_results)
    if n == 0:
        return {"num_tasks": 0}
    compiled = sum(1 for r in task_results if r.get("compile_ok"))
    correct = sum(1 for r in task_results if r.get("correct_ok"))
    fast_1 = sum(1 for r in task_results if r.get("correct_ok") and (r.get("best_speedup") or 0.0) > 1.0)
    fast_1_2 = sum(1 for r in task_results if r.get("correct_ok") and (r.get("best_speedup") or 0.0) >= 1.2)
    correct_speedups = [float(r["best_speedup"]) for r in task_results if r.get("correct_ok") and r.get("best_speedup")]
    all_speedups = [float(r["best_speedup"]) if (r.get("correct_ok") and r.get("best_speedup")) else 0.0 for r in task_results]
    geomean = (
        math.exp(sum(math.log(max(s, 1e-6)) for s in correct_speedups) / len(correct_speedups))
        if correct_speedups
        else 0.0
    )
    return {
        "num_tasks": n,
        "compile_at_k": round(compiled / n, 4),
        "correct_at_k": round(correct / n, 4),
        "fast_1": round(fast_1 / n, 4),
        "fast_1_2": round(fast_1_2 / n, 4),
        "mean_speedup": round(sum(all_speedups) / n, 4),
        "speedup_correct_only": round(sum(correct_speedups) / len(correct_speedups), 4) if correct_speedups else 0.0,
        "geomean_speedup_correct": round(geomean, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KernelBench L1/L2 manifest builder & evaluator")
    parser.add_argument("--repo-dir", type=Path, required=True, help="Path to ScalingIntelligence/KernelBench clone")
    parser.add_argument("--commit-sha", type=str, default=None, help="Optional pinned commit SHA")
    parser.add_argument("--write-manifest", type=Path, default=None, help="Write pinned 40-task eval manifest JSON")
    args = parser.parse_args()

    sha = ensure_kernelbench_checkout(args.repo_dir, args.commit_sha)
    tasks = load_stratified_tasks(args.repo_dir)
    manifest = {
        "benchmark": "ScalingIntelligence/KernelBench",
        "commit_sha": sha,
        "num_tasks": len(tasks),
        "l1_ids": list(STRATIFIED_L1_IDS),
        "l2_ids": list(STRATIFIED_L2_IDS),
        "tasks": [
            {
                **{k: v for k, v in asdict(t).items() if k != "source_code"},
                "ast_sha256": ast_sha256(t.source_code),
                "uses_tensor_cores": task_uses_tensor_cores(t.source_code),
            }
            for t in tasks
        ],
    }
    if args.write_manifest:
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"commit_sha": sha, "num_tasks": len(tasks)}, indent=2))


if __name__ == "__main__":
    main()
