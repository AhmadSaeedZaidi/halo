"""Round 5 P3 Smoke Gate, Disk-Safe Merge, & P5 Final 40-Task Eval + Strict FP32 + Custom-Kernel Audit.

Modes:
  --mode merge      : Merge base + LoRA adapter chain disk-safely into /workspace/merged/<name>
  --mode smoke_gate : Fast 1-turn Smoke Gate (10 non-GEMM + 8 GEMM zero-leakage tasks) on merged SDFT-v5
  --mode final_eval : Full 40-task 3-turn Attempt-Ledger + NCU holdout eval (`max_tokens=6144`),
                      Strict IEEE FP32 Audit (`INKLING_ALLOW_TF32=0`), 16-GEMM breakdown,
                      custom-kernel purity audit, `final_v5_comparison_report.json`, and HF upload.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

WORKSPACE = Path(os.environ.get("HALO_WORKSPACE", "/workspace"))
REPO_DIR = Path(os.environ.get("HALO_REPO_DIR", str(WORKSPACE / "halo-private")))
RECIPE_DIR = REPO_DIR / "recipes" / "inkling_cuda"
EVALS_DIR = WORKSPACE / "evals"
KB_DIR = WORKSPACE / "KernelBench"
MERGED_DIR = WORKSPACE / "merged"

for p in (str(RECIPE_DIR), str(REPO_DIR), str(WORKSPACE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from audit_custom_kernels import audit_eval_dir, load_tc_map  # noqa: E402
from eval_batched import (  # noqa: E402
    build_attempt_ledger_prompt,
    extract_candidate,
    format_ledger_entry,
    initial_prompt,
)
from eval_kernelbench import (  # noqa: E402
    STRATIFIED_L1_IDS,
    STRATIFIED_L2_IDS,
    KernelBenchTask,
    aggregate_kernelbench_metrics,
    ast_sha256,
    load_stratified_tasks,
    task_uses_tensor_cores,
    verify_kernelbench_candidate,
)
from kernel_verifier import GateResult  # noqa: E402
from run_brev_strict_pipeline import (  # noqa: E402
    batched_hf_generate,
    clear_cuda_memory,
    load_hf_for_generation,
    log,
    log_disk_usage,
    merge_adapters_disk_safe,
    upload_file_to_hf,
    upload_folder_to_hf,
)

# Zero-leakage Smoke Gate slice (disjoint from stratified 40-task holdout)
SMOKE_NON_GEMM_SPECS: tuple[tuple[int, int], ...] = (
    (1, 19),  # ReLU
    (1, 20),  # LeakyReLU
    (1, 21),  # Sigmoid
    (1, 24),  # LogSoftmax
    (1, 30),  # Softsign
    (1, 35),  # GroupNorm
    (1, 38),  # L1Norm
    (1, 41),  # MaxPooling1D
    (1, 46),  # AveragePooling3D
    (1, 95),  # CrossEntropyLoss
)
SMOKE_GEMM_SPECS: tuple[tuple[int, int], ...] = (
    (1, 4),   # Matrix_vector_multiplication
    (1, 11),  # 4D_tensor_matrix_multiplication
    (2, 22),  # Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish
    (2, 30),  # Gemm_GroupNorm_Hardtanh
    (2, 37),  # Matmul_Swish_Sum_GroupNorm
    (2, 45),  # Gemm_Sigmoid_LogSumExp
    (2, 64),  # Gemm_LogSumExp_LeakyReLU_LeakyReLU_GELU_GELU
    (2, 80),  # Gemm_Max_Subtract_GELU
)


def _gate_from_dict(d: dict[str, Any]) -> GateResult:
    valid = {f.name for f in dataclasses.fields(GateResult)}
    return GateResult(**{k: v for k, v in d.items() if k in valid})


def _load_zero_leakage_tasks(
    kb_dir: Path,
    specs: list[tuple[int, int]],
    manifest_path: Path,
) -> list[KernelBenchTask]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = raw["tasks"] if isinstance(raw, dict) and "tasks" in raw else raw
    h_ids = {r["task_id"].rstrip("_") for r in rows}
    h_asts = {r["ast_sha256"] for r in rows if r.get("ast_sha256")}
    tasks: list[KernelBenchTask] = []
    for level, num in specs:
        if (level == 1 and num in STRATIFIED_L1_IDS) or (level == 2 and num in STRATIFIED_L2_IDS):
            raise ValueError(f"Smoke spec L{level}_{num} collides with holdout!")
        matches = sorted((kb_dir / "KernelBench" / f"level{level}").glob(f"{num}_*.py"))
        if not matches:
            log(f"WARN: task L{level}_{num} missing; skipping")
            continue
        p = matches[0]
        src = p.read_text(encoding="utf-8")
        tid = f"L{level}_{p.stem}"
        if tid.rstrip("_") in h_ids or ast_sha256(src) in h_asts:
            raise ValueError(f"HOLDOUT LEAKAGE detected in smoke task {tid}!")
        tasks.append(
            KernelBenchTask(
                task_id=tid,
                level=level,
                problem_num=num,
                file_path=str(p.relative_to(kb_dir)),
                sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
                source_code=src,
            )
        )
    return tasks


def mode_merge(args: argparse.Namespace) -> None:
    out_dir = Path(args.merge_out)
    adapters = [Path(a) for a in args.adapters]
    if MERGED_DIR.exists():
        for child in list(MERGED_DIR.iterdir()):
            if child.resolve() != out_dir.resolve():
                log(f"Freeing /dev/shm: removing {child} before merging {out_dir.name} ...")
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    if out_dir.exists() and args.force:
        shutil.rmtree(out_dir)
    merge_adapters_disk_safe(args.base_model, adapters, out_dir)
    log_disk_usage(f"post_merge_{out_dir.name}")


def mode_smoke_gate(args: argparse.Namespace) -> None:
    log(f"=== P3 SMOKE GATE ({args.model_path}) ===")
    non_gemm_tasks = _load_zero_leakage_tasks(args.kb_dir, list(SMOKE_NON_GEMM_SPECS), args.holdout_manifest)
    gemm_tasks = _load_zero_leakage_tasks(args.kb_dir, list(SMOKE_GEMM_SPECS), args.holdout_manifest)
    all_tasks = non_gemm_tasks + gemm_tasks
    gemm_ids = {t.task_id for t in gemm_tasks}

    model, tok = load_hf_for_generation(args.model_path)
    try:
        gens = batched_hf_generate(
            model,
            tok,
            [initial_prompt(t) for t in all_tasks],
            max_new_tokens=args.max_tokens,
            max_prompt_tokens=args.max_prompt_tokens,
            batch_size=min(args.batch_size, len(all_tasks)),
            do_sample=False,
            reasoning_effort="low",
            seed=42,
            tail_extra_tokens=args.tail_extra_tokens,
            tail_max_rounds=args.tail_max_rounds,
        )
    finally:
        del model, tok
        clear_cuda_memory()

    out_dir = EVALS_DIR / args.eval_name
    out_dir.mkdir(parents=True, exist_ok=True)
    triton_cache = str(out_dir / "triton-cache")

    non_gemm_rows: list[dict[str, Any]] = []
    gemm_rows: list[dict[str, Any]] = []
    for t, g in zip(all_tasks, gens, strict=True):
        code = extract_candidate(g.get("answer") or "") or extract_candidate(g.get("raw_text") or "")
        if code:
            gate = verify_kernelbench_candidate(
                t,
                code,
                measure_performance=True,
                enable_ncu=False,
                triton_cache_dir=triton_cache,
            )
            row = {
                "task_id": t.task_id,
                "level": t.level,
                "is_gemm": t.task_id in gemm_ids,
                "compile_ok": gate.gate2_compile_ok,
                "correct_ok": gate.gate3_correct_ok,
                "best_speedup": gate.gate4_speedup if gate.gate3_correct_ok else None,
                "backend": getattr(gate, "backend", None),
                "verdict": gate.verdict,
                "truncated": bool(g.get("truncated")),
                "error_detail": (gate.error_detail or "")[:400],
            }
        else:
            row = {
                "task_id": t.task_id,
                "level": t.level,
                "is_gemm": t.task_id in gemm_ids,
                "compile_ok": False,
                "correct_ok": False,
                "best_speedup": None,
                "backend": "none",
                "verdict": "no_complete_implementation",
                "truncated": bool(g.get("truncated")),
                "error_detail": "",
            }
        if t.task_id in gemm_ids:
            gemm_rows.append(row)
        else:
            non_gemm_rows.append(row)
        log(
            f"  [Smoke] {t.task_id} ({'GEMM' if row['is_gemm'] else 'non-GEMM'}): "
            f"backend={row['backend']} compile={row['compile_ok']} correct={row['correct_ok']} "
            f"sp={row['best_speedup']} verdict={row['verdict']}"
        )

    ng_metrics = aggregate_kernelbench_metrics(non_gemm_rows)
    gm_metrics = aggregate_kernelbench_metrics(gemm_rows)
    cute_used = sum(1 for r in gemm_rows if r["backend"] in ("cute_cpp", "cute_dsl", "cuda_inline"))
    cute_compiled = sum(
        1 for r in gemm_rows if r["backend"] in ("cute_cpp", "cute_dsl", "cuda_inline") and r["compile_ok"]
    )
    gate_pass = (
        ng_metrics["correct_at_k"] >= 0.90
        and gm_metrics["compile_at_k"] >= 0.60
    )
    summary = {
        "model_path": str(args.model_path),
        "non_gemm_metrics": ng_metrics,
        "gemm_metrics": gm_metrics,
        "gemm_cute_or_cuda_used": cute_used,
        "gemm_cute_or_cuda_compiled": cute_compiled,
        "smoke_gate_passed": gate_pass,
        "non_gemm_rows": non_gemm_rows,
        "gemm_rows": gemm_rows,
    }
    report_path = out_dir / "smoke_gate_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    upload_file_to_hf(report_path, f"evals/ft-inkling/{args.eval_name}/smoke_gate_report.json")
    log(
        f"SMOKE GATE RESULT: pass={gate_pass} | non_gemm={json.dumps(ng_metrics)} | "
        f"gemm={json.dumps(gm_metrics)} | cute_used={cute_used}/{len(gemm_rows)} compiled={cute_compiled}"
    )
    if args.fail_on_gate and not gate_pass:
        log("FAIL: --fail-on-gate enabled and Smoke Gate did not pass; exiting with code 2.")
        sys.exit(2)


def run_attempt_ledger_holdout_eval(
    model_path: str | Path,
    eval_name: str,
    *,
    turns: int = 3,
    max_new_tokens: int = 6144,
    max_prompt_tokens: int = 6144,
    tail_extra_tokens: int = 2048,
    tail_max_rounds: int = 2,
    optimize_threshold: float = 1.3,
    enable_ncu: bool = True,
    batch_size: int = 40,
    reasoning_effort: str = "low",
    only_task_ids: list[str] | None = None,
    merge_base_report: Path | None = None,
) -> dict[str, Any]:
    out_dir = EVALS_DIR / eval_name
    report_path = out_dir / "report.json"
    if report_path.exists():
        log(f"Eval report already exists at {report_path}; loading cached summary.")
        return json.loads(report_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    all_tasks = load_stratified_tasks(KB_DIR)
    if only_task_ids:
        prefixes = [p.strip() for p in only_task_ids if p.strip()]
        tasks = [
            t for t in all_tasks
            if any(t.task_id == p or t.task_id.startswith(p + "_") for p in prefixes)
        ]
        log(f"[{eval_name}] Filtered to {len(tasks)}/{len(all_tasks)} tasks matching {prefixes}")
    else:
        tasks = all_tasks
    ledgers: dict[str, list[str]] = {t.task_id: [] for t in tasks}
    prompts: dict[str, list[dict[str, str]]] = {t.task_id: initial_prompt(t) for t in tasks}
    scores: dict[str, dict[str, Any]] = {
        t.task_id: {
            "task_id": t.task_id,
            "level": t.level,
            "uses_tensor_cores": task_uses_tensor_cores(t.source_code),
            "compile_ok": False,
            "correct_ok": False,
            "best_speedup": None,
            "best_turn": None,
            "solved_turn": None,
            "best_verdict": None,
            "best_backend": None,
            "best_code": "",
            "turns_used": 0,
            "rolled_back": False,
            "improved_speedup": False,
            "truncated_turns": 0,
            "tail_extended_turns": 0,
            "perturbation_failures": 0,
            "turn_speedups": [],
        }
        for t in tasks
    }

    attempts_path = out_dir / "attempts.jsonl"
    triton_cache = str(WORKSPACE / "triton-cache-eval" / eval_name)
    outputs_root = os.environ.get("HALO_OUTPUTS_DIR", "").strip()
    if outputs_root and not attempts_path.exists():
        bucket_attempts = Path(outputs_root) / "evals" / "ft-inkling" / eval_name / "attempts.jsonl"
        if bucket_attempts.exists():
            shutil.copy2(bucket_attempts, attempts_path)
            log(f"[{eval_name}] Restored cached attempts.jsonl from {bucket_attempts} for crash-resume.")
    existing_by_turn: dict[int, dict[str, dict[str, Any]]] = {}
    if attempts_path.exists():
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            t_num = int(rec.get("turn", 0))
            tid = rec.get("task_id")
            if t_num >= 1 and tid:
                existing_by_turn.setdefault(t_num, {})[tid] = rec

    def _apply_turn(
        task: KernelBenchTask,
        turn: int,
        code: str | None,
        truncated: bool,
        gate: GateResult | None,
    ) -> None:
        score = scores[task.task_id]
        score["turns_used"] = turn
        if truncated:
            score["truncated_turns"] += 1
        if code and gate is not None:
            score["compile_ok"] |= gate.gate2_compile_ok
            if getattr(gate, "gate3_perturbation_ok", True) is False:
                score["perturbation_failures"] += 1
            if gate.gate3_correct_ok:
                cand_sp = float(gate.gate4_speedup) if gate.gate4_speedup is not None else 0.0
                score["turn_speedups"].append({"turn": turn, "speedup": cand_sp})
                prev_best = score.get("best_speedup")
                if not score["correct_ok"]:
                    score["correct_ok"] = True
                    score["solved_turn"] = turn
                    score["best_speedup"] = cand_sp
                    score["best_turn"] = turn
                    score["best_verdict"] = gate.verdict
                    score["best_backend"] = getattr(gate, "backend", None)
                    score["best_code"] = code
                elif cand_sp > (prev_best or 0.0):
                    score["best_speedup"] = cand_sp
                    score["best_turn"] = turn
                    score["best_verdict"] = gate.verdict
                    score["best_backend"] = getattr(gate, "backend", None)
                    score["best_code"] = code
                    score["improved_speedup"] = True
                    score["rolled_back"] = False
                else:
                    score["rolled_back"] = True
            elif score["correct_ok"]:
                score["rolled_back"] = True
            ledgers[task.task_id].append(format_ledger_entry(turn, gate))
            prompts[task.task_id] = build_attempt_ledger_prompt(
                task,
                ledger_lines=ledgers[task.task_id],
                latest_code=code,
                latest_gate=gate,
                best_code=score["best_code"] if score["correct_ok"] else None,
                best_speedup=score["best_speedup"] if score["correct_ok"] else None,
                optimize_threshold=optimize_threshold,
            )
        else:
            if score["correct_ok"]:
                score["rolled_back"] = True
            ledgers[task.task_id].append(f"Turn {turn}: verdict=no_complete_implementation truncated={truncated}")
            prompts[task.task_id] = build_attempt_ledger_prompt(
                task,
                ledger_lines=ledgers[task.task_id],
                latest_code="",
                latest_gate=None,
                best_code=score["best_code"] if score["correct_ok"] else None,
                best_speedup=score["best_speedup"] if score["correct_ok"] else None,
                optimize_threshold=optimize_threshold,
            )

    log(f"=== ROUND 5 EVAL: {eval_name} ({model_path}) | {len(tasks)} tasks, {turns} turns, max_tokens={max_new_tokens}, NCU={enable_ncu} ===")
    rounds: list[dict[str, Any]] = []
    completed_records: list[dict[str, Any]] = []
    start_turn = 1

    # Replay any already-complete turns on crash resume
    for turn in range(1, turns + 1):
        active = [
            t
            for t in tasks
            if (not scores[t.task_id]["correct_ok"])
            or ((scores[t.task_id].get("best_speedup") or 0.0) < optimize_threshold)
        ]
        if not active:
            start_turn = turns + 1
            break
        turn_map = existing_by_turn.get(turn, {})
        if all(t.task_id in turn_map for t in active):
            n_trunc = 0
            for t in active:
                rec = turn_map[t.task_id]
                completed_records.append(rec)
                code = rec.get("candidate_code")
                trunc = bool(rec.get("truncated"))
                if trunc:
                    n_trunc += 1
                gd = rec.get("gate") or {}
                gate_obj = _gate_from_dict(gd) if (code and "gate2_compile_ok" in gd) else None
                _apply_turn(t, turn, code, trunc, gate_obj)
            metrics = aggregate_kernelbench_metrics(list(scores.values()))
            rounds.append({"turn": turn, "active_tasks": len(active), "truncated": n_trunc, "metrics": metrics})
            log(f"[{eval_name}] Resumed completed Turn {turn}: {json.dumps(metrics)}")
            start_turn = turn + 1
        else:
            break

    with attempts_path.open("w", encoding="utf-8") as af:
        for rec in completed_records:
            af.write(json.dumps(rec) + "\n")
        af.flush()

        for turn in range(start_turn, turns + 1):
            active = [
                t
                for t in tasks
                if (not scores[t.task_id]["correct_ok"])
                or ((scores[t.task_id].get("best_speedup") or 0.0) < optimize_threshold)
            ]
            if not active:
                break
            log(f"[{eval_name}] Turn {turn}/{turns}: generating for {len(active)} active tasks ...")
            model, tok = load_hf_for_generation(model_path)
            try:
                gens = batched_hf_generate(
                    model,
                    tok,
                    [prompts[t.task_id] for t in active],
                    max_new_tokens=max_new_tokens,
                    max_prompt_tokens=max_prompt_tokens,
                    batch_size=batch_size,
                    do_sample=False,
                    reasoning_effort=reasoning_effort,
                    seed=42 + turn,
                    tail_extra_tokens=tail_extra_tokens,
                    tail_max_rounds=tail_max_rounds,
                )
            finally:
                del model, tok
                clear_cuda_memory()

            log(f"[{eval_name}] Turn {turn}/{turns}: verifying {len(active)} candidates on H200 ...")
            n_trunc = 0
            run_ncu_this_turn = enable_ncu and (turn < turns)
            for t, gen in zip(active, gens, strict=True):
                code = extract_candidate(gen.get("answer") or "") or extract_candidate(gen.get("raw_text") or "")
                trunc = bool(gen.get("truncated"))
                if trunc:
                    n_trunc += 1
                if gen.get("tail_extended"):
                    scores[t.task_id]["tail_extended_turns"] += 1
                gate: GateResult | None = None
                if code:
                    gate = verify_kernelbench_candidate(
                        t,
                        code,
                        measure_performance=True,
                        enable_ncu=run_ncu_this_turn,
                        ncu_if_speedup_below=optimize_threshold,
                        triton_cache_dir=triton_cache,
                    )
                _apply_turn(t, turn, code, trunc, gate)
                rec = {
                    "turn": turn,
                    "task_id": t.task_id,
                    "level": t.level,
                    "truncated": trunc,
                    "tail_extended": bool(gen.get("tail_extended")),
                    "tail_rounds_used": int(gen.get("tail_rounds_used") or 0),
                    "gen_tokens": gen.get("gen_tokens"),
                    "candidate_code": code,
                    "reasoning_content": gen.get("reasoning_content") or "",
                    "raw_response": gen.get("raw_text") or "",
                    "gate": dataclasses.asdict(gate) if gate is not None else {"verdict": "no_complete_implementation"},
                }
                af.write(json.dumps(rec) + "\n")
                af.flush()

            metrics = aggregate_kernelbench_metrics(list(scores.values()))
            rounds.append({"turn": turn, "active_tasks": len(active), "truncated": n_trunc, "metrics": metrics})
            log(f"[{eval_name}] Turn {turn} metrics: {json.dumps(metrics)} (truncated={n_trunc}/{len(active)})")
            upload_file_to_hf(attempts_path, f"evals/ft-inkling/{eval_name}/attempts.jsonl")

    # If running a targeted subset (e.g. Base's 7 truncated Conv tasks) and merging into a full 40-task report:
    final_task_scores: dict[str, dict[str, Any]] = {}
    if merge_base_report is not None and merge_base_report.exists():
        base_rep = json.loads(merge_base_report.read_text(encoding="utf-8"))
        for row in base_rep.get("tasks", []):
            row_copy = dict(row)
            row_copy.setdefault("uses_tensor_cores", False)
            row_copy.setdefault("tail_extended_turns", 0)
            final_task_scores[row["task_id"]] = row_copy
        for t in all_tasks:
            if t.task_id in final_task_scores:
                final_task_scores[t.task_id]["uses_tensor_cores"] = task_uses_tensor_cores(t.source_code)
        for tid, sc in scores.items():
            final_task_scores[tid] = sc
        log(
            f"[{eval_name}] Merged {len(scores)} re-evaluated tasks into {len(final_task_scores)}-task "
            f"base report from {merge_base_report}"
        )
    else:
        final_task_scores = scores

    final_metrics = aggregate_kernelbench_metrics(list(final_task_scores.values()))
    gemm_rows = [s for s in final_task_scores.values() if s.get("uses_tensor_cores")]
    non_gemm_rows = [s for s in final_task_scores.values() if not s.get("uses_tensor_cores")]
    conv_rows = [s for s in final_task_scores.values() if "conv" in s["task_id"].lower()]
    diag = {
        "gemm_total": len(gemm_rows),
        "gemm_metrics": aggregate_kernelbench_metrics(gemm_rows),
        "non_gemm_total": len(non_gemm_rows),
        "non_gemm_metrics": aggregate_kernelbench_metrics(non_gemm_rows),
        "conv_total": len(conv_rows),
        "conv_passed": sum(1 for r in conv_rows if r["correct_ok"]),
        "improved_speedup_tasks": sum(1 for r in final_task_scores.values() if r.get("improved_speedup")),
        "rolled_back_tasks": sum(1 for r in final_task_scores.values() if r.get("rolled_back")),
        "perturbation_failures_total": sum(int(r.get("perturbation_failures") or 0) for r in final_task_scores.values()),
        "truncated_turns_total": sum(int(r.get("truncated_turns") or 0) for r in final_task_scores.values()),
        "tail_extended_turns_total": sum(int(r.get("tail_extended_turns") or 0) for r in final_task_scores.values()),
    }
    report = {
        "eval_name": eval_name,
        "model_path": str(model_path),
        "oracle_id": "h200-r5-hopper-cute-v1",
        "allow_tf32": os.environ.get("INKLING_ALLOW_TF32", "1"),
        "turns": turns,
        "max_new_tokens": max_new_tokens,
        "tail_extra_tokens": tail_extra_tokens,
        "tail_max_rounds": tail_max_rounds,
        "optimize_threshold": optimize_threshold,
        "merged_from_base_report": str(merge_base_report) if merge_base_report else None,
        "rerun_task_ids": sorted(scores.keys()) if only_task_ids else None,
        "final_metrics": final_metrics,
        "diagnostics": diag,
        "rounds": rounds,
        "tasks": list(final_task_scores.values()),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"[{eval_name}] FINAL: {json.dumps(final_metrics)} | diag={json.dumps(diag)}")
    upload_folder_to_hf(out_dir, f"evals/ft-inkling/{eval_name}")
    return report


def run_strict_fp32_for_v5(eval_name: str) -> dict[str, Any]:
    """Run strict IEEE FP32 audit (`INKLING_ALLOW_TF32=0`, 1e-4 everywhere) on `eval_name`
    and merge with Stage 5's `strict_fp32_audit.json` into `strict_fp32_audit_v5.json`."""
    base_audit_path = EVALS_DIR / "strict_fp32_audit.json"
    merged_audit_path = EVALS_DIR / "strict_fp32_audit_v5.json"
    if base_audit_path.exists():
        payload = json.loads(base_audit_path.read_text(encoding="utf-8"))
    else:
        payload = {"allow_tf32": "0", "tolerance": 1e-4, "models": {}}

    rp = EVALS_DIR / eval_name / "report.json"
    rep = json.loads(rp.read_text(encoding="utf-8"))
    tasks = {t.task_id: t for t in load_stratified_tasks(KB_DIR)}
    prev_tf32 = os.environ.get("INKLING_ALLOW_TF32")
    os.environ["INKLING_ALLOW_TF32"] = "0"
    audited_tasks: list[dict[str, Any]] = []
    try:
        for t_row in rep["tasks"]:
            code = t_row.get("best_code") or ""
            if not code or not t_row.get("correct_ok"):
                audited_tasks.append({
                    "task_id": t_row["task_id"],
                    "level": t_row["level"],
                    "compile_ok": bool(t_row.get("compile_ok")),
                    "correct_ok": False,
                    "best_speedup": None,
                    "verdict": "not_passing_in_tf32_eval",
                })
                continue
            gate = verify_kernelbench_candidate(
                tasks[t_row["task_id"]],
                code,
                measure_performance=True,
                enable_ncu=False,
                triton_cache_dir=str(EVALS_DIR / "triton-cache-strict-fp32-v5"),
            )
            audited_tasks.append({
                "task_id": t_row["task_id"],
                "level": t_row["level"],
                "compile_ok": gate.gate2_compile_ok,
                "correct_ok": gate.gate3_correct_ok,
                "best_speedup": gate.gate4_speedup if gate.gate3_correct_ok else None,
                "max_abs_err": gate.gate3_max_abs_err,
                "perturbation_ok": getattr(gate, "gate3_perturbation_ok", True),
                "verdict": gate.verdict,
            })
    finally:
        if prev_tf32 is None:
            os.environ.pop("INKLING_ALLOW_TF32", None)
        else:
            os.environ["INKLING_ALLOW_TF32"] = prev_tf32

    metrics = aggregate_kernelbench_metrics(audited_tasks)
    payload.setdefault("models", {})[eval_name] = {"metrics": metrics, "tasks": audited_tasks}
    merged_audit_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"  [Strict FP32 Audit] {eval_name}: {json.dumps(metrics)}")
    upload_file_to_hf(merged_audit_path, "evals/ft-inkling/strict_fp32_audit_v5.json")
    return payload


def mode_final_eval(args: argparse.Namespace) -> None:
    os.environ["INKLING_ALLOW_TF32"] = "1"
    only_ids = [s.strip() for s in args.only_task_ids.split(",") if s.strip()] if args.only_task_ids else None
    rep = run_attempt_ledger_holdout_eval(
        args.model_path,
        args.eval_name,
        turns=3,
        max_new_tokens=args.max_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        tail_extra_tokens=args.tail_extra_tokens,
        tail_max_rounds=args.tail_max_rounds,
        optimize_threshold=1.3,
        enable_ncu=True,
        batch_size=args.batch_size,
        only_task_ids=only_ids,
        merge_base_report=args.merge_base_report,
    )
    if args.skip_strict_fp32:
        merged_audit_path = EVALS_DIR / "strict_fp32_audit_v5.json"
        base_audit_path = EVALS_DIR / "strict_fp32_audit.json"
        if merged_audit_path.exists():
            audit = json.loads(merged_audit_path.read_text(encoding="utf-8"))
        elif base_audit_path.exists():
            audit = json.loads(base_audit_path.read_text(encoding="utf-8"))
        else:
            audit = {"allow_tf32": "0", "tolerance": 1e-4, "models": {}}
    else:
        audit = run_strict_fp32_for_v5(args.eval_name)

    # Custom-kernel purity audit across all available Stage 5 + Round 5 models
    all_names_list = [
        "eval_base_strict",
        "eval_base_6144_tail",
        "eval_grpo_v3_strict",
        "eval_sft_v3_strict",
        "eval_grpo_v4_strict",
        "eval_sdft_v5_cute",
        "eval_grpo_v5_gemm_cute",
    ]
    if args.eval_name not in all_names_list:
        all_names_list.append(args.eval_name)
    all_names = tuple(all_names_list)
    summary: dict[str, Any] = {
        "oracle_id": "h200-r5-hopper-cute-v1",
        "models": {},
        "strict_fp32_audit": {},
        "custom_kernel_audit": {},
    }
    tc_map = load_tc_map(args.holdout_manifest if args.holdout_manifest.exists() else None, args.kb_dir)
    for name in all_names:
        ed = EVALS_DIR / name
        rp = ed / "report.json"
        if rp.exists():
            r = json.loads(rp.read_text(encoding="utf-8"))
            summary["models"][name] = {
                "final_metrics": r.get("final_metrics"),
                "diagnostics": r.get("diagnostics"),
                "turn1_metrics": r["rounds"][0]["metrics"] if r.get("rounds") else None,
            }
            summary["custom_kernel_audit"][name] = audit_eval_dir(ed, tc_map)
        if name in audit.get("models", {}):
            summary["strict_fp32_audit"][name] = audit["models"][name]["metrics"]

    comp_path = EVALS_DIR / "final_v5_comparison_report.json"
    comp_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    upload_file_to_hf(comp_path, "evals/ft-inkling/final_v5_comparison_report.json")
    log("=== ROUND 5 P5 COMPLETE ===")
    log(json.dumps({
        "models": {k: v["final_metrics"] for k, v in summary["models"].items()},
        "strict_fp32_audit": summary["strict_fp32_audit"],
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["merge", "smoke_gate", "final_eval"], required=True)
    parser.add_argument("--model-path", type=Path, default=MERGED_DIR / "inkling2-mini-grpo-v5-gemm-cute")
    parser.add_argument("--eval-name", type=str, default="eval_grpo_v5_gemm_cute")
    parser.add_argument("--kb-dir", type=Path, default=KB_DIR)
    parser.add_argument("--holdout-manifest", type=Path, default=WORKSPACE / "datasets" / "holdout_40_manifest.json")
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--max-prompt-tokens", type=int, default=6144)
    parser.add_argument("--tail-extra-tokens", type=int, default=2048)
    parser.add_argument("--tail-max-rounds", type=int, default=2)
    parser.add_argument("--only-task-ids", type=str, default="")
    parser.add_argument("--merge-base-report", type=Path, default=None)
    parser.add_argument("--skip-strict-fp32", action="store_true")
    parser.add_argument("--fail-on-gate", action="store_true")
    parser.add_argument("--batch-size", type=int, default=40)
    # Merge-mode arguments
    parser.add_argument("--base-model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapters", nargs="*", default=[])
    parser.add_argument("--merge-out", type=Path, default=MERGED_DIR / "inkling2-mini-cute-sdft-v5")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode == "merge":
        mode_merge(args)
    elif args.mode == "smoke_gate":
        mode_smoke_gate(args)
    elif args.mode == "final_eval":
        mode_final_eval(args)


if __name__ == "__main__":
    main()
