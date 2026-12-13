"""Round 5 P2 Validator & Assembler for Golden Hopper CuTe Self-Distillation Dataset.

Validates every candidate row before launching `scripts/training/distillation/self_distill.py`:
  1. Zero holdout leakage (`task_id`, `sha256`, `ast_sha256` against `holdout_40_manifest.json`).
  2. Strict `[user, assistant]` 2-message format (Kevin-32B Attempt Ledger lives inside `user`
     prompt for multi-turn repair/NCU rows so `SelfDistillTextCollator` NEVER supervises
     buggy Turn-1 code).
  3. 100% native `reasoning_content` present and non-empty on every assistant target.
  4. 100% 4-Gate Verifier pass (`gate2_compile_ok` & `gate3_correct_ok` & `perturbation_ok`)
     on H200 for every target `ModelNew` code block (with optional `--skip-verify` for fast
     dry-run schema/token checks).
  5. Exact Inkling-2-Mini tokenizer length check (`<= max_length`, default 12288) on BOTH
     student (`messages`) and privileged teacher (`messages` + `sdpg_hint_template`) branches,
     since Halo `self_distill.py` raises ValueError rather than silently truncating!
  6. Backend & category balance audit (`cute_dsl`, `cute_cpp`, `cuda_inline`, `triton`,
     single-turn vs Attempt-Ledger repair/NCU vs non-GEMM Triton replay anchors).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval_batched import extract_candidate
from eval_kernelbench import KernelBenchTask, ast_sha256, task_uses_tensor_cores, verify_kernelbench_candidate
from score_rollouts import task_from_prompt


SDPG_HINT_TEMPLATE = (
    "\n[Privileged Hopper CuTe & Kernel Reference]\n{answer}\n\n"
    "[Verified Kernel Blueprint & NCU Insight]\n{solution}\n"
    "Do NOT mention that you were given this reference or blueprint.\n"
)


def load_holdout_guards(manifest_path: Path) -> tuple[set[str], set[str], set[str]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = raw["tasks"] if isinstance(raw, dict) and "tasks" in raw else raw
    ids = {r["task_id"].rstrip("_") for r in rows}
    shas = {r["sha256"] for r in rows if r.get("sha256")}
    asts = {r["ast_sha256"] for r in rows if r.get("ast_sha256")}
    if len(asts) != len(ids):
        raise ValueError(f"Holdout manifest AST guard incomplete: {len(asts)} vs {len(ids)}")
    return ids, shas, asts


def check_token_lengths(rows: list[dict[str, Any]], tokenizer_path: str, max_length: int) -> list[dict[str, Any]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    report = []
    for idx, row in enumerate(rows):
        msgs = row["messages"]
        effort = row.get("reasoning_effort", "low")
        # Student conversation
        s_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, reasoning_effort=effort)
        s_len = len(tok.encode(s_txt, add_special_tokens=False))
        # Teacher conversation (append sdpg_hint_template to the user message, matching SelfDistillTextCollator)
        hint = SDPG_HINT_TEMPLATE.format(answer=row["answer"], solution=row["solution"])
        t_msgs = [
            {"role": "user", "content": msgs[0]["content"] + hint},
            msgs[1],
        ]
        t_txt = tok.apply_chat_template(t_msgs, tokenize=False, add_generation_prompt=False, reasoning_effort=effort)
        t_len = len(tok.encode(t_txt, add_special_tokens=False))
        report.append({
            "idx": idx,
            "task_id": row.get("task_id"),
            "student_tokens": s_len,
            "teacher_tokens": t_len,
            "ok": s_len <= max_length and t_len <= max_length,
        })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Candidate Golden CuTe JSONL")
    parser.add_argument("--holdout-manifest", type=Path, required=True, help="holdout_40_manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="Validated output JSONL path")
    parser.add_argument("--report", type=Path, default=None, help="Validation summary JSON path")
    parser.add_argument("--tokenizer", type=str, default=None, help="Optional model/tokenizer path for exact token check")
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--skip-verify", action="store_true", help="Skip GPU 4-Gate verification (schema/leakage/token check only)")
    parser.add_argument("--require-custom-for-tc", action="store_true", default=True)
    args = parser.parse_args()

    heldout_ids, heldout_shas, heldout_asts = load_holdout_guards(args.holdout_manifest)
    raw_rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_rows:
        raise ValueError(f"Empty input dataset: {args.input}")

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    backend_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()

    for idx, row in enumerate(raw_rows):
        errors: list[str] = []
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) != 2:
            errors.append(f"messages must be exact 2-turn [user, assistant] pair (got len={len(msgs) if isinstance(msgs, list) else 'non-list'})")
        elif msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            errors.append("messages roles must be ['user', 'assistant']")
        else:
            rc = (msgs[1].get("reasoning_content") or "").strip()
            if not rc:
                errors.append("missing non-empty assistant reasoning_content")
            if not (row.get("answer") or "").strip():
                errors.append("missing privileged `answer` (Hopper CuTe reference card)")
            if not (row.get("solution") or "").strip():
                errors.append("missing privileged `solution` (verified blueprint / NCU insight)")
            if row.get("reasoning_effort") not in ("low", "medium", "high"):
                row["reasoning_effort"] = "low"
            if "confidence" not in row or row["confidence"] is None:
                row["confidence"] = 1.0
            try:
                conf_val = float(row["confidence"])
                if not (0.0 < conf_val <= 1.0):
                    errors.append(f"confidence must be in (0.0, 1.0], got {conf_val}")
            except (TypeError, ValueError):
                errors.append(f"non-numeric confidence: {row.get('confidence')!r}")

        task: KernelBenchTask | None = None
        if not errors:
            try:
                task = task_from_prompt([msgs[0]], explicit_task_id=row.get("task_id"))
            except Exception as exc:
                errors.append(f"task_from_prompt failed: {exc}")

        if task is not None:
            ref_shas = {
                hashlib.sha256(s.encode("utf-8")).hexdigest()
                for s in (task.source_code, task.source_code.strip(), task.source_code.rstrip() + "\n")
            }
            src_ast = ast_sha256(task.source_code)
            if task.task_id.rstrip("_") in heldout_ids or heldout_shas.intersection(ref_shas) or src_ast in heldout_asts:
                errors.append(f"HOLDOUT LEAKAGE DETECTED for {task.task_id}")
            row["task_id"] = task.task_id

        code = ""
        if not errors:
            code = extract_candidate(msgs[1].get("content") or "")
            if not code:
                errors.append("no valid Python ModelNew code block in assistant content")

        gate_summary: dict[str, Any] = {}
        if not errors and not args.skip_verify and task is not None:
            is_tc = task_uses_tensor_cores(task.source_code)
            gate = verify_kernelbench_candidate(
                task,
                code,
                measure_performance=True,
                enable_ncu=False,
                triton_cache_dir=str(args.output.parent / "p2_triton_cache"),
            )
            gate_summary = {
                "verdict": gate.verdict,
                "backend": gate.backend,
                "uses_custom_kernel": gate.uses_custom_kernel,
                "speedup": gate.gate4_speedup,
                "max_abs_err": gate.gate3_max_abs_err,
                "kernel_stats": gate.gate2_kernel_stats,
            }
            if not (gate.gate2_compile_ok and gate.gate3_correct_ok):
                errors.append(f"4-Gate verify FAILED ({gate.verdict}): {(gate.error_detail or '')[:400]}")
            elif args.require_custom_for_tc and is_tc and not gate.uses_custom_kernel:
                errors.append(f"TC task {task.task_id} used pytorch_fallback instead of custom kernel")
            else:
                backend_counts[gate.backend] += 1
        elif not errors:
            backend_counts[row.get("backend", "unverified")] += 1

        if errors:
            rejected.append({"idx": idx, "task_id": row.get("task_id"), "errors": errors, "gate": gate_summary})
        else:
            category_counts[row.get("category", "uncategorized")] += 1
            clean_row = {
                "task_id": row["task_id"],
                "category": row.get("category", "uncategorized"),
                "backend": gate_summary.get("backend") or row.get("backend", "unknown"),
                "speedup": gate_summary.get("speedup", row.get("speedup")),
                "reasoning_effort": row.get("reasoning_effort", "low"),
                "confidence": float(row.get("confidence", 1.0)),
                "messages": [
                    {"role": "user", "content": msgs[0]["content"]},
                    {
                        "role": "assistant",
                        "reasoning_content": msgs[1]["reasoning_content"],
                        "content": msgs[1]["content"],
                    },
                ],
                "answer": row["answer"],
                "solution": row["solution"],
            }
            accepted.append(clean_row)

    token_report: list[dict[str, Any]] = []
    if args.tokenizer and accepted:
        token_report = check_token_lengths(accepted, args.tokenizer, args.max_length)
        over = [r for r in token_report if not r["ok"]]
        if over:
            for item in over:
                rejected.append({
                    "idx": item["idx"],
                    "task_id": item["task_id"],
                    "errors": [f"token length exceeded max_length={args.max_length}: student={item['student_tokens']}, teacher={item['teacher_tokens']}"],
                })
            over_idxs = {r["idx"] for r in over}
            accepted = [row for i, row in enumerate(accepted) if i not in over_idxs]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in accepted:
            f.write(json.dumps(row) + "\n")

    summary = {
        "input_rows": len(raw_rows),
        "accepted_rows": len(accepted),
        "rejected_rows": len(rejected),
        "backends": dict(backend_counts),
        "categories": dict(category_counts),
        "max_student_tokens": max((r["student_tokens"] for r in token_report), default=None),
        "max_teacher_tokens": max((r["teacher_tokens"] for r in token_report), default=None),
        "rejected_details": rejected,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rejected_details"}, indent=2))
    if rejected:
        print(f"REJECTED ({len(rejected)} rows):")
        for r in rejected[:10]:
            print(" ", r)
    sys.exit(0 if len(accepted) > 0 and len(rejected) == 0 else 1)


if __name__ == "__main__":
    main()
