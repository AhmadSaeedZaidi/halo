"""Forensic Custom-Kernel vs PyTorch-Delegation Audit for KernelBench Reports.

Audits Stage 5 / Round 5 evaluation directories (`report.json` + `attempts.jsonl`)
using AST inspection of `ModelNew` and runtime `profiler_top_ops` telemetry to classify
each passing task honestly as:
  - `pure_custom`: Custom kernel (Triton / CuTe DSL / CuTe C++ / inline CUDA) performs
    the core computation without delegating GEMM/Conv/Attention to PyTorch/cuBLAS/cuDNN.
  - `hybrid_torch_plus_custom`: Delegates GEMM/Conv/Attention to PyTorch/cuBLAS/cuDNN
    AND launches a custom kernel (e.g., fused epilogue/activation/reduction).
  - `pytorch_delegation`: No custom kernel launched; pure PyTorch/cuBLAS/cuDNN wrapper.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


_TC_TASK_RE = re.compile(
    r"\b(?:nn\.(?:Linear|Bilinear|Conv[123]d|ConvTranspose[123]d|MultiheadAttention|LSTM|GRU|RNN)"
    r"|F\.(?:linear|bilinear|conv[123]d|conv_transpose[123]d|scaled_dot_product_attention)"
    r"|torch\.(?:matmul|mm|bmm|addmm|baddbmm|einsum|tensordot|mv|addr))\b|@"
)

_TORCH_TC_CALLS = {
    "matmul", "mm", "bmm", "addmm", "baddbmm", "einsum", "tensordot", "mv", "addr",
    "linear", "bilinear", "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "scaled_dot_product_attention",
}

_TORCH_TC_MODULES = {
    "Linear", "Bilinear", "Conv1d", "Conv2d", "Conv3d",
    "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
    "MultiheadAttention", "LSTM", "GRU", "RNN",
}


def classify_candidate_code(code: str, profiler_top_ops: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Static AST + runtime profiler classification of a ModelNew implementation."""
    src = code or ""
    has_cute_dsl = bool(re.search(r"\b(?:import\s+cutlass\.cute|from\s+cutlass\b|@cute\.kernel|@cute\.jit)\b", src))
    has_cute_cpp = bool(re.search(r"#include\s*<cute/", src) or re.search(r"\bcute::(?:make_tensor|make_layout|gemm|copy)\b", src))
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

    delegates_tc_in_forward = False
    calls_triton_grid = bool(re.search(r"\[[^\]]+\]\s*\(", src))
    calls_torch_tc_names: list[str] = []

    try:
        tree = ast.parse(src)
        model_cls = next(
            (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelNew"),
            None,
        )
        tc_self_attrs: set[str] = set()
        if model_cls is not None:
            for node in ast.walk(model_cls):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    fn_name = _call_tail(node.value.func)
                    if fn_name in _TORCH_TC_MODULES:
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                tc_self_attrs.add(tgt.attr)
            fwd = next(
                (n for n in model_cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"),
                None,
            )
            if fwd is not None:
                for node in ast.walk(fwd):
                    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                        delegates_tc_in_forward = True
                        calls_torch_tc_names.append("@")
                    elif isinstance(node, ast.Call):
                        tail = _call_tail(node.func)
                        if tail in _TORCH_TC_CALLS:
                            delegates_tc_in_forward = True
                            calls_torch_tc_names.append(tail)
                        elif (
                            isinstance(node.func, ast.Attribute)
                            and isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "self"
                            and node.func.attr in tc_self_attrs
                        ):
                            delegates_tc_in_forward = True
                            calls_torch_tc_names.append(f"self.{node.func.attr}")
    except SyntaxError:
        pass

    # Runtime profiler cross-check
    top_op_names = [str(op.get("name", "")) for op in (profiler_top_ops or [])]
    runtime_has_cublas_cudnn = any(
        any(tok in n.lower() for tok in ("cublas", "nvjet_", "cudnn", "cutlass_80", "sm80_xmma", "sm90_xmma", "aten::mm", "aten::addmm", "aten::bmm", "aten::convolution"))
        for n in top_op_names
    )
    runtime_has_custom_triton = any("triton" in n.lower() for n in top_op_names)
    uses_torch_compile = bool(re.search(r"\btorch\.compile\s*\(", src))

    # Determine honest execution mode (prefer runtime profiler evidence over unexecuted CPU else-branches)
    if backend == "pytorch_fallback":
        mode = "torch_compile" if uses_torch_compile else "pytorch_delegation"
    elif backend == "triton" and not calls_triton_grid and not runtime_has_custom_triton:
        mode = "torch_compile" if uses_torch_compile else "pytorch_delegation"
        backend = "pytorch_fallback"
    elif profiler_top_ops:
        mode = "hybrid_torch_plus_custom" if runtime_has_cublas_cudnn else "pure_custom"
    elif delegates_tc_in_forward:
        mode = "hybrid_torch_plus_custom"
    else:
        mode = "pure_custom"

    return {
        "backend": backend,
        "mode": mode,
        "delegates_tc_in_forward": delegates_tc_in_forward,
        "torch_tc_calls": sorted(set(calls_torch_tc_names)),
        "runtime_has_cublas_cudnn": runtime_has_cublas_cudnn,
        "top_op_0": top_op_names[0][:100] if top_op_names else "",
    }


def _call_tail(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def load_tc_map(manifest_path: Path | None, kb_repo: Path | None) -> dict[str, bool]:
    tc_map: dict[str, bool] = {}
    if manifest_path and manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = data["tasks"] if isinstance(data, dict) and "tasks" in data else data
        for r in rows:
            tid = r["task_id"]
            if "uses_tensor_cores" in r:
                tc_map[tid] = bool(r["uses_tensor_cores"])
            elif kb_repo and r.get("file_path"):
                p = kb_repo / r["file_path"]
                if p.exists():
                    tc_map[tid] = bool(_TC_TASK_RE.search(p.read_text(encoding="utf-8")))
    return tc_map


def audit_eval_dir(eval_dir: Path, tc_map: dict[str, bool]) -> dict[str, Any]:
    report_path = eval_dir / "report.json"
    attempts_path = eval_dir / "attempts.jsonl"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    # Index attempts by (task_id, turn) to recover best_code and profiler_top_ops
    attempt_map: dict[tuple[str, int], dict[str, Any]] = {}
    if attempts_path.exists():
        for raw in attempts_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            attempt_map[(row["task_id"], int(row["turn"]))] = row

    per_task: list[dict[str, Any]] = []
    for t in report.get("tasks", []):
        tid = t["task_id"]
        is_tc = tc_map.get(tid, any(k in tid.lower() for k in ("matmul", "matvec", "gemm", "linear", "conv", "bmm")))
        best_turn = t.get("best_turn") or t.get("solved_turn") or t.get("turns_used") or 1
        att = attempt_map.get((tid, int(best_turn)), {})
        code = t.get("best_code") or att.get("candidate_code") or ""
        gate = att.get("gate") or {}
        prof_ops = gate.get("gate4_profiler_top_ops") or (gate.get("gate4_ncu_metrics") or {}).get("profiler_top_ops")
        cls = classify_candidate_code(code, prof_ops) if t.get("correct_ok") else {
            "backend": "failed",
            "mode": "failed",
            "delegates_tc_in_forward": False,
            "torch_tc_calls": [],
            "runtime_has_cublas_cudnn": False,
            "top_op_0": "",
        }
        per_task.append({
            "task_id": tid,
            "is_tc": is_tc,
            "correct_ok": bool(t.get("correct_ok")),
            "best_speedup": t.get("best_speedup"),
            "best_turn": best_turn,
            **cls,
        })

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        ok = [r for r in rows if r["correct_ok"]]
        backends = Counter(r["backend"] for r in ok)
        modes = Counter(r["mode"] for r in ok)
        pure_custom_fast1 = sum(1 for r in ok if r["mode"] == "pure_custom" and (r["best_speedup"] or 0.0) > 1.0)
        any_fast1 = sum(1 for r in ok if (r["best_speedup"] or 0.0) > 1.0)
        mean_sp = round(sum((r["best_speedup"] or 0.0) for r in ok) / n, 4) if n else 0.0
        pure_sp = [r["best_speedup"] for r in ok if r["mode"] == "pure_custom" and r["best_speedup"]]
        return {
            "total": n,
            "correct": len(ok),
            "fast_1_all": any_fast1,
            "fast_1_pure_custom": pure_custom_fast1,
            "mean_speedup_all": mean_sp,
            "mean_speedup_pure_custom_only": round(sum(pure_sp) / len(pure_sp), 4) if pure_sp else 0.0,
            "backends": dict(backends),
            "modes": dict(modes),
        }

    return {
        "eval_dir": str(eval_dir),
        "checkpoint_id": report.get("checkpoint_id", eval_dir.name),
        "all_40": summarize(per_task),
        "gemm_tc": summarize([r for r in per_task if r["is_tc"]]),
        "non_gemm": summarize([r for r in per_task if not r["is_tc"]]),
        "tasks": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_dirs", nargs="+", type=Path, help="Evaluation output directories containing report.json")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional holdout_manifest.json")
    parser.add_argument("--kernelbench-repo", type=Path, default=None, help="Optional KernelBench clone path")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    tc_map = load_tc_map(args.manifest, args.kernelbench_repo)
    results = [audit_eval_dir(d, tc_map) for d in args.eval_dirs]

    print("| Checkpoint | Slice | Correct | fast_1 (All) | fast_1 (Pure Custom) | Modes | Backends |")
    print("|---|---|---:|---:|---:|---|---|")
    for res in results:
        for label, key in (("All 40", "all_40"), ("GEMM/TC", "gemm_tc"), ("Non-GEMM", "non_gemm")):
            s = res[key]
            print(
                f"| {res['checkpoint_id']} | {label} | {s['correct']}/{s['total']} | "
                f"{s['fast_1_all']}/{s['total']} | {s['fast_1_pure_custom']}/{s['total']} | "
                f"{s['modes']} | {s['backends']} |"
            )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
