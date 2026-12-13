"""Batch Inkling generation through a local vLLM server and score candidates separately.

Round 5 Hopper CuTe / NVCC / NCU Upgrade:
  - Fixed `_HIGH_SIGNAL_NCU_KEYS` covering Hopper Tensor Core, bank conflict, local spill,
    barrier/scoreboard stall, SMEM static/dynamic, grid/block launch, and `bottleneck_diagnosis`.
  - Untruncated NVCC/ptxas/CuTe C++/MLIR error diagnostics (up to 4,000 chars) + `-Xptxas=-v`
    register/spill/SMEM telemetry forwarded in feedback.
  - Kevin-32B Thought-Masked Attempt Ledger (`build_attempt_ledger_prompt`): replaces `del history[1:]`
    so every prior turn's backend/verdict/speedup/error/bottleneck stays visible in a compact
    single-user-turn prompt without overflowing context or losing the best passing kernel.
  - Default `--max-tokens 6144` (configurable) to accommodate complete Hopper CuTe C++ / DSL kernels.
"""

import argparse
import ast
import hashlib
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

from eval_kernelbench import (
    aggregate_kernelbench_metrics,
    build_task_tree_card,
    ensure_kernelbench_checkout,
    load_stratified_tasks,
    verify_kernelbench_candidate,
)


KERNELBENCH_SHA = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
CODE_BLOCK = re.compile(r"(?ms)^```(?:python|py)[ \t]*\n(.*?)^```[ \t]*(?:\n|\Z)")
_INKLING_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|\Z)", re.DOTALL)
_INKLING_TEXT_RE = re.compile(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|\Z)", re.DOTALL)
_INKLING_SPECIAL_RE = re.compile(
    r"<\|(?:message_model|message_user|message_system|message_tool|"
    r"content_thinking|content_text|end_message|content_model_end_sampling|endoftext)\|>"
)

_HIGH_SIGNAL_NCU_KEYS = (
    "ncu_kernel_name",
    "ncu_kernel_launches",
    "ncu_top_kernels",
    "bottleneck_diagnosis",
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
    "ncu_error",
)


def parse_inkling_raw_output(raw_text: str) -> dict[str, str]:
    """Split raw Inkling-2-Mini generation (decoded with skip_special_tokens=False) into
    structured ``reasoning_content`` and ``content`` strings so Offline GRPO reconstructs the
    exact sampled token stream."""
    if not raw_text:
        return {"reasoning_content": "", "content": "", "raw_text": ""}
    if "<|content_thinking|>" in raw_text or "<|content_text|>" in raw_text:
        thinking_parts = [m.strip() for m in _INKLING_THINK_RE.findall(raw_text) if m.strip()]
        text_parts = [m.strip() for m in _INKLING_TEXT_RE.findall(raw_text) if m.strip()]
        reasoning = "\n".join(thinking_parts)
        content = "\n".join(text_parts)
        if not content:
            cleaned = _INKLING_SPECIAL_RE.sub("", raw_text).strip()
            if reasoning and cleaned.startswith(reasoning):
                cleaned = cleaned[len(reasoning):].strip()
            content = cleaned
        return {"reasoning_content": reasoning, "content": content, "raw_text": raw_text}
    cleaned = _INKLING_SPECIAL_RE.sub("", raw_text).strip()
    return {"reasoning_content": "", "content": cleaned, "raw_text": raw_text}


def request(endpoint, route, payload):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(endpoint + route, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        content = response.read()
    return json.loads(content) if route == "/v1/chat/completions" else {}


def extract_candidate(answer):
    for code in sorted(CODE_BLOCK.findall(answer), key=len, reverse=True):
        try:
            nodes = ast.parse(code).body
        except SyntaxError:
            continue
        if any(isinstance(node, ast.ClassDef) and node.name == "ModelNew" for node in nodes):
            return code
    return ""


def initial_prompt_text(task) -> str:
    return (
        build_task_tree_card(task)
        + "\nReturn one complete Python block defining ModelNew (using Triton, CuTe Python DSL "
        + "`cutlass.cute`, or inline CUDA/CuTe C++ via `load_inline` with `-arch=sm_90a`). "
        + "Preserve all parameters and buffers, handle the input contract, and use explicit arithmetic precision.\n\n"
        + "Reference implementation:\n"
        + "```python\n" + task.source_code.rstrip() + "\n```"
    )


def initial_prompt(task):
    return [{"role": "user", "content": initial_prompt_text(task)}]


def _compact_gate_details(gate, optimize_threshold: float = 1.3) -> dict:
    """Build structured NVCC/ptxas/NCU/verifier JSON summary without cutting off root errors."""
    kstats = getattr(gate, "gate2_kernel_stats", None) or {}
    if not gate.gate3_correct_ok:
        details = {
            "verdict": gate.verdict,
            "backend": getattr(gate, "backend", "unknown"),
            "compile_s": round(float(getattr(gate, "gate2_compile_s", 0.0) or 0.0), 2),
            "error": (gate.error_detail or "")[:4000],
            "max_abs_err": gate.gate3_max_abs_err,
            "correctness_cases": [gate.gate3_edge_cases_passed, gate.gate3_edge_cases_total],
            "perturbation_ok": getattr(gate, "gate3_perturbation_ok", True),
        }
        if kstats:
            details["compiler_stats"] = kstats
        pert_findings = getattr(gate, "gate3_perturbation_findings", None) or []
        if pert_findings:
            details["perturbation_findings"] = pert_findings[:6]
        return details

    ncu_raw = gate.gate4_ncu_metrics or {}
    ncu_compact = {k: ncu_raw[k] for k in _HIGH_SIGNAL_NCU_KEYS if k in ncu_raw}
    details = {
        "verdict": gate.verdict,
        "backend": getattr(gate, "backend", "unknown"),
        "uses_custom_kernel": bool(getattr(gate, "uses_custom_kernel", True)),
        "baseline_ms": round(float(gate.gate4_baseline_ms), 4) if gate.gate4_baseline_ms is not None else None,
        "candidate_ms": round(float(gate.gate4_candidate_ms), 4) if gate.gate4_candidate_ms is not None else None,
        "speedup": round(float(gate.gate4_speedup), 3) if gate.gate4_speedup is not None else None,
        "target_speedup": optimize_threshold,
        "max_abs_err": gate.gate3_max_abs_err,
    }
    if kstats:
        details["compiler_stats"] = kstats
    prof_ops = getattr(gate, "gate4_profiler_top_ops", None) or ncu_raw.get("profiler_top_ops")
    if prof_ops:
        details["profiler_top_ops"] = prof_ops[:5]
    if ncu_compact:
        details["ncu_metrics"] = ncu_compact
    nsys_summary = getattr(gate, "gate4_nsys_summary", None)
    if isinstance(nsys_summary, dict) and nsys_summary:
        details["nsys_summary"] = {k: (v[:5] if isinstance(v, list) else v) for k, v in nsys_summary.items()}
    elif isinstance(nsys_summary, list) and nsys_summary:
        details["nsys_summary"] = nsys_summary[:5]
    return details


def format_ledger_entry(turn: int, gate) -> str:
    """One compact summary line per completed attempt for the Kevin-32B Attempt Ledger."""
    backend = getattr(gate, "backend", "unknown")
    verdict = getattr(gate, "verdict", "unknown")
    kstats = getattr(gate, "gate2_kernel_stats", None) or {}
    regs = kstats.get("ptxas_registers", kstats.get("n_regs"))
    spills = kstats.get("ptxas_spill_stores", kstats.get("n_spills"))
    reg_str = f" regs={regs}" if regs is not None else ""
    spill_str = f" spills={spills}B" if spills else ""
    if gate.gate3_correct_ok:
        sp = f"{float(gate.gate4_speedup):.3f}x" if gate.gate4_speedup is not None else "n/a"
        ncu_raw = gate.gate4_ncu_metrics or {}
        diag = ncu_raw.get("bottleneck_diagnosis", "")
        diag_str = f" | diag={diag[:140]}" if diag else ""
        err_str = f"{float(gate.gate3_max_abs_err):.2e}" if gate.gate3_max_abs_err is not None else "n/a"
        return f"- Turn {turn}: PASS ({backend}) speedup={sp} err={err_str}{reg_str}{spill_str}{diag_str}"
    err_one_line = " ".join((gate.error_detail or verdict).splitlines()[:2])[:220]
    return f"- Turn {turn}: FAIL ({backend}, {verdict}){reg_str}{spill_str} | {err_one_line}"


def build_attempt_ledger_prompt(
    task,
    *,
    ledger_lines: list[str],
    latest_code: str,
    latest_gate,
    best_code: str | None = None,
    best_speedup: float | None = None,
    optimize_threshold: float = 1.3,
) -> list[dict[str, str]]:
    """Kevin-32B thought-masked Attempt Ledger rendered as a single clean user message.

    Keeps full multi-turn memory (every prior attempt summary + best passing code if latest
    regressed + latest attempt code + untruncated NVCC/NCU/verifier feedback) while remaining
    100% aligned with `self_distill.py` and `grpo/offline.py`.
    """
    sections = [
        initial_prompt_text(task),
        "\n### ATTEMPT LEDGER (prior turns, reasoning omitted)\n" + "\n".join(ledger_lines),
    ]
    if best_code and best_code.strip() != latest_code.strip() and best_speedup is not None:
        sections.append(
            f"\n### BEST PASSING IMPLEMENTATION SO FAR (speedup={best_speedup:.3f}x)\n"
            + "```python\n" + best_code.rstrip() + "\n```"
        )
    if latest_code:
        sections.append(
            "\n### LATEST ATTEMPT IMPLEMENTATION\n"
            + "```python\n" + latest_code.rstrip() + "\n```"
        )
    if latest_gate is None:
        sections.append(
            "\n### LATEST VERIFIER FEEDBACK\n"
            "No complete Python block defining `ModelNew` was found. Return one complete Python block defining ModelNew."
        )
    else:
        details = _compact_gate_details(latest_gate, optimize_threshold=optimize_threshold)
        if not latest_gate.gate3_correct_ok:
            sections.append(
                "\n### LATEST VERIFIER / COMPILER FAILURE\n"
                + json.dumps(details, indent=2)
                + "\nRepair the root cause above (fix compiler/CuTe/CUDA/Triton errors, numerical precision, or "
                + "parameter/buffer preservation; if a backend repeatedly fails to compile or underperforms, you may "
                + "switch between CuTe Python DSL, inline CUDA/CuTe C++ with `-arch=sm_90a`, and Triton). "
                + "Return the complete Python implementation defining ModelNew."
            )
        else:
            sections.append(
                "\n### LATEST VERIFIER & HOPPER NCU PROFILER RESULT (correct, below target speedup)\n"
                + json.dumps(details, indent=2)
                + "\nEliminate the dominant bottleneck identified in `ncu_metrics` / `bottleneck_diagnosis` / "
                + "`profiler_top_ops` (e.g., use Hopper WGMMA/TF32 Tensor Cores, fuse epilogue/reduction ops into "
                + "the GEMM store, eliminate SMEM bank conflicts with Swizzle, reduce register spills, tune tile "
                + "sizes / Split-K / async TMA or cp.async staging) while preserving exact correctness and all "
                + "parameters/buffers. Return the complete Python implementation defining ModelNew."
            )
    return [{"role": "user", "content": "\n".join(sections)}]


def format_feedback(gate, optimize_threshold: float = 1.3, best_passing_speedup: float | None = None):
    """Backward-compatible single-turn feedback message helper."""
    details = _compact_gate_details(gate, optimize_threshold=optimize_threshold)
    if not gate.gate3_correct_ok:
        note = ""
        if best_passing_speedup is not None:
            note = (
                f"\nNote: an earlier attempt already passed at {best_passing_speedup:.2f}x speedup; "
                "fix this regression while keeping or improving speedup."
            )
        return {
            "role": "user",
            "content": (
                "Observed verifier failure:\n"
                + json.dumps(details)
                + note
                + "\nRepair the root cause (preserve all parameters/buffers, input contract, and numerical "
                "accuracy) and return the entire Python implementation defining ModelNew."
            ),
        }
    return {
        "role": "user",
        "content": (
            "Observed verifier and profiler result (correct, but below target speedup):\n"
            + json.dumps(details)
            + "\nEliminate the dominant bottleneck shown in the profiler telemetry while preserving exact "
            "correctness and all parameters/buffers. Return the entire Python implementation defining ModelNew."
        ),
    }


def feedback(gate, optimize_threshold: float = 1.3):
    return format_feedback(gate, optimize_threshold=optimize_threshold)


def generate(args, messages):
    payload = {
        "model": args.model, "messages": messages, "max_tokens": args.max_tokens,
        "temperature": 0.0, "seed": args.seed,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    key_material = json.dumps({"checkpoint": args.checkpoint_id, "payload": payload}, sort_keys=True)
    key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
    path = args.output / "generations" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    started = time.monotonic()
    response = request(args.endpoint, "/v1/chat/completions", payload)
    choice = response["choices"][0]
    record = {
        "checkpoint": args.checkpoint_id,
        "prompt_sha256": key,
        "answer": choice["message"].get("content") or "",
        "reasoning_content": choice["message"].get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": response.get("usage", {}),
        "seconds": time.monotonic() - started,
    }
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(record) + "\n", encoding="utf-8")
    partial.replace(path)
    return record


def evaluate(args, tasks):
    histories = {task.task_id: initial_prompt(task) for task in tasks}
    ledgers: dict[str, list[str]] = {task.task_id: [] for task in tasks}
    scores = {
        task.task_id: {
            "task_id": task.task_id,
            "level": task.level,
            "compile_ok": False,
            "correct_ok": False,
            "best_speedup": None,
            "best_turn": None,
            "solved_turn": None,
            "best_verdict": None,
            "best_backend": None,
            "best_uses_custom_kernel": False,
            "turns_used": 0,
            "rolled_back": False,
            "improved_speedup": False,
            "turn_speedups": [],
        }
        for task in tasks
    }
    rounds = []
    with (args.output / "attempts.jsonl").open("w", encoding="utf-8") as attempts:
        for turn in range(1, args.turns + 1):
            active = [
                task for task in tasks
                if (not scores[task.task_id]["correct_ok"])
                or (
                    not args.correctness_only
                    and (scores[task.task_id].get("best_speedup") or 0.0) < args.optimize_threshold
                )
            ]
            if not active:
                break
            start = time.monotonic()
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                results = list(executor.map(lambda task: generate(args, histories[task.task_id]), active))
            generation_seconds = time.monotonic() - start
            if args.sleep_engine:
                request(args.endpoint, "/sleep?level=1", {})
            try:
                for task, result in zip(active, results, strict=True):
                    code = extract_candidate(result["answer"])
                    score = scores[task.task_id]
                    score["turns_used"] = turn
                    if code:
                        gate = verify_kernelbench_candidate(
                            task,
                            code,
                            measure_performance=not args.correctness_only,
                            enable_ncu=args.enable_ncu and (turn < args.turns),
                            ncu_if_speedup_below=args.optimize_threshold,
                            enable_nsys=args.enable_nsys and (turn < args.turns),
                            triton_cache_dir=str(args.output / "triton-cache"),
                        )
                        score["compile_ok"] |= gate.gate2_compile_ok
                        if gate.gate3_correct_ok:
                            cand_speedup = float(gate.gate4_speedup) if gate.gate4_speedup is not None else 0.0
                            score["turn_speedups"].append({"turn": turn, "speedup": cand_speedup, "backend": gate.backend})
                            prev_best = score.get("best_speedup")
                            if not score["correct_ok"]:
                                score["correct_ok"] = True
                                score["solved_turn"] = turn
                                score["best_speedup"] = cand_speedup
                                score["best_turn"] = turn
                                score["best_verdict"] = gate.verdict
                                score["best_backend"] = gate.backend
                                score["best_uses_custom_kernel"] = gate.uses_custom_kernel
                                score["best_code"] = code
                            elif cand_speedup > (prev_best or 0.0):
                                score["best_speedup"] = cand_speedup
                                score["best_turn"] = turn
                                score["best_verdict"] = gate.verdict
                                score["best_backend"] = gate.backend
                                score["best_uses_custom_kernel"] = gate.uses_custom_kernel
                                score["best_code"] = code
                                score["improved_speedup"] = True
                                score["rolled_back"] = False
                            else:
                                score["rolled_back"] = True
                        elif score["correct_ok"]:
                            score["rolled_back"] = True
                        ledgers[task.task_id].append(format_ledger_entry(turn, gate))
                        histories[task.task_id] = build_attempt_ledger_prompt(
                            task,
                            ledger_lines=ledgers[task.task_id],
                            latest_code=code,
                            latest_gate=gate,
                            best_code=score.get("best_code") if score["correct_ok"] else None,
                            best_speedup=score.get("best_speedup") if score["correct_ok"] else None,
                            optimize_threshold=args.optimize_threshold,
                        )
                        verdict = asdict(gate)
                    else:
                        verdict = {"verdict": "no_complete_implementation"}
                        if score["correct_ok"]:
                            score["rolled_back"] = True
                        ledgers[task.task_id].append(f"- Turn {turn}: FAIL (no complete ModelNew Python block)")
                        histories[task.task_id] = build_attempt_ledger_prompt(
                            task,
                            ledger_lines=ledgers[task.task_id],
                            latest_code=(result["answer"] or "")[:2000],
                            latest_gate=None,
                            best_code=score.get("best_code") if score["correct_ok"] else None,
                            best_speedup=score.get("best_speedup") if score["correct_ok"] else None,
                            optimize_threshold=args.optimize_threshold,
                        )
                    attempts.write(json.dumps({"task_id": task.task_id, "turn": turn, **result,
                                               "candidate_code": code, "gate": verdict}) + "\n")
                    attempts.flush()
            finally:
                if args.sleep_engine:
                    request(args.endpoint, "/wake_up", {})
            rounds.append({"turn": turn, "requests": len(active), "generation_seconds": generation_seconds,
                           "total_seconds": time.monotonic() - start,
                           "metrics": aggregate_kernelbench_metrics(list(scores.values()))})
    return {"checkpoint_id": args.checkpoint_id, "rounds": rounds, "tasks": list(scores.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True, help="Name served by vLLM")
    parser.add_argument("--checkpoint-id", required=True, help="Immutable checkpoint identifier for generation caching")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", default=16, type=int)
    parser.add_argument("--turns", default=3, type=int)
    parser.add_argument("--max-tokens", default=6144, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--sleep-engine", action="store_true")
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--enable-ncu", action="store_true", help="Run NCU on slow passing attempts before the final turn")
    parser.add_argument("--enable-nsys", action="store_true", help="Run nsys summary on slow passing attempts before the final turn")
    parser.add_argument("--optimize-threshold", default=1.3, type=float, help="Continue optimization turns when best speedup is below this threshold")
    args = parser.parse_args()
    if urlparse(args.endpoint).hostname not in {"127.0.0.1", "::1", "localhost"}:
        parser.error("--endpoint must be a loopback vLLM server")
    if min(args.concurrency, args.turns, args.max_tokens) < 1:
        parser.error("concurrency, turns, and max-tokens must be positive")
    (args.output / "generations").mkdir(parents=True, exist_ok=True)
    revision = ensure_kernelbench_checkout(args.repo_dir, KERNELBENCH_SHA)
    report = evaluate(args, load_stratified_tasks(args.repo_dir))
    report["kernelbench_revision"] = revision
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
