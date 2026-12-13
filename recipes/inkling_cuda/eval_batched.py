"""Batch Inkling generation through a local vLLM server and score candidates separately."""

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
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic",
    "smsp__sass_average_branch_targets_threads_uniform.pct",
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


def initial_prompt(task):
    return [{
        "role": "user",
        "content": (
            build_task_tree_card(task)
            + "\nReturn one complete Python block. Preserve parameters and buffers, handle the input contract, "
            + "and use explicit arithmetic precision.\n\nReference implementation:\n"
            + chr(96) * 3 + "python\n" + task.source_code.rstrip() + "\n" + chr(96) * 3
        ),
    }]


def format_feedback(gate, optimize_threshold: float = 1.3, best_passing_speedup: float | None = None):
    """Build structured repair feedback (on failure) or profiler-guided optimization feedback
    (on slow-but-correct passes)."""
    if not gate.gate3_correct_ok:
        details = {
            "verdict": gate.verdict,
            "error": (gate.error_detail or "")[:1200],
            "max_abs_err": gate.gate3_max_abs_err,
            "correctness_cases": [gate.gate3_edge_cases_passed, gate.gate3_edge_cases_total],
            "perturbation_ok": getattr(gate, "gate3_perturbation_ok", True),
        }
        pert_findings = getattr(gate, "gate3_perturbation_findings", None) or []
        if pert_findings:
            details["perturbation_findings"] = pert_findings[:4]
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

    ncu_raw = gate.gate4_ncu_metrics or {}
    ncu_compact = {k: ncu_raw[k] for k in _HIGH_SIGNAL_NCU_KEYS if k in ncu_raw}
    details = {
        "verdict": gate.verdict,
        "baseline_ms": round(float(gate.gate4_baseline_ms), 4) if gate.gate4_baseline_ms is not None else None,
        "candidate_ms": round(float(gate.gate4_candidate_ms), 4) if gate.gate4_candidate_ms is not None else None,
        "speedup": round(float(gate.gate4_speedup), 3) if gate.gate4_speedup is not None else None,
        "target_speedup": optimize_threshold,
        "max_abs_err": gate.gate3_max_abs_err,
    }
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
    return {
        "role": "user",
        "content": (
            "Observed verifier and profiler result (correct, but below target speedup):\n"
            + json.dumps(details)
            + "\nEliminate the dominant bottleneck shown in the profiler telemetry (e.g., fuse operators, "
            "improve memory coalescing/tiling/occupancy, reduce launch overhead, or tune Triton/CUDA block "
            "sizes and Tensor Core usage) while preserving exact correctness and all parameters/buffers. "
            "Return the entire Python implementation defining ModelNew."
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
                    history = histories[task.task_id]
                    del history[1:]
                    score = scores[task.task_id]
                    score["turns_used"] = turn
                    if code:
                        history.append({"role": "assistant", "content": "```python\n" + code.rstrip() + "\n```"})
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
                            score["turn_speedups"].append({"turn": turn, "speedup": cand_speedup})
                            prev_best = score.get("best_speedup")
                            if not score["correct_ok"]:
                                score["correct_ok"] = True
                                score["solved_turn"] = turn
                                score["best_speedup"] = cand_speedup
                                score["best_turn"] = turn
                                score["best_verdict"] = gate.verdict
                                score["best_code"] = code
                            elif cand_speedup > (prev_best or 0.0):
                                score["best_speedup"] = cand_speedup
                                score["best_turn"] = turn
                                score["best_verdict"] = gate.verdict
                                score["best_code"] = code
                                score["improved_speedup"] = True
                                score["rolled_back"] = False
                            else:
                                score["rolled_back"] = True
                        elif score["correct_ok"]:
                            score["rolled_back"] = True
                        history.append(
                            format_feedback(
                                gate,
                                optimize_threshold=args.optimize_threshold,
                                best_passing_speedup=score.get("best_speedup") if score["correct_ok"] else None,
                            )
                        )
                        verdict = asdict(gate)
                    else:
                        history.append({"role": "assistant", "content": (result["answer"] or "")[:2000]})
                        verdict = {"verdict": "no_complete_implementation"}
                        if score["correct_ok"]:
                            score["rolled_back"] = True
                        history.append({"role": "user", "content": "Return one complete Python block defining ModelNew."})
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
    parser.add_argument("--max-tokens", default=4096, type=int)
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
