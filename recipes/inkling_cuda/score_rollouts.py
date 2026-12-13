"""Re-score offline GRPO candidates with the current KernelBench oracle."""

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import asdict
from pathlib import Path

from eval_batched import CODE_BLOCK, extract_candidate
from eval_kernelbench import KernelBenchTask, ast_sha256, verify_kernelbench_candidate


TASK_ID = re.compile(r"\bL([1-4])_(\d+)_[A-Za-z0-9_]+\b")


def task_from_prompt(prompt, *, explicit_task_id: str | None = None):
    """Extract the task ID and PyTorch reference block from prompt[0] (multi-turn safe)."""
    if not prompt:
        raise ValueError("Empty prompt")
    first_text = prompt[0]["content"] if isinstance(prompt[0], dict) else str(prompt[0])
    match = TASK_ID.search(explicit_task_id or "") or TASK_ID.search(first_text)
    references = [
        part for part in CODE_BLOCK.findall(first_text)
        if "class Model(" in part and "def get_inputs(" in part
    ]
    if not match or len(references) != 1:
        raise ValueError(
            f"Expected one task ID and one runnable reference block in prompt[0] "
            f"(matched_id={bool(match)}, num_refs={len(references)})"
        )
    reference = references[0]
    digest = hashlib.sha256(reference.encode("utf-8")).hexdigest()
    return KernelBenchTask(match.group(), int(match[1]), int(match[2]), "", digest, reference)


def collect(args):
    holdout = json.loads(args.holdout_manifest.read_text(encoding="utf-8"))
    if isinstance(holdout, dict):
        holdout = holdout["tasks"]
    heldout_ids = {row["task_id"].rstrip("_") for row in holdout}
    heldout_hashes = {row["sha256"] for row in holdout}
    heldout_ast_hashes = set()
    for row in holdout:
        if row.get("ast_sha256"):
            heldout_ast_hashes.add(row["ast_sha256"])
        elif row.get("source_code"):
            heldout_ast_hashes.add(ast_sha256(row["source_code"]))
    if len(heldout_ast_hashes) != len(heldout_ids):
        raise ValueError(
            f"Holdout manifest AST leakage guard incomplete: {len(heldout_ast_hashes)} AST hashes "
            f"for {len(heldout_ids)} holdout tasks. Regenerate manifest with updated eval_kernelbench.py."
        )

    tasks, unique_codes, groups = {}, set(), []
    for line, raw in enumerate(args.groups.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        task = task_from_prompt(row["prompt"], explicit_task_id=row.get("task_id"))
        reference_hashes = {
            hashlib.sha256(source.encode("utf-8")).hexdigest()
            for source in (task.source_code, task.source_code.strip(), task.source_code.rstrip() + "\n")
        }
        source_ast_hash = ast_sha256(task.source_code)
        if (task.task_id.rstrip("_") in heldout_ids
                or heldout_hashes.intersection(reference_hashes)
                or source_ast_hash in heldout_ast_hashes):
            raise ValueError(f"Holdout task in training input at line {line}: {task.task_id}")
        tasks[(task.task_id, task.sha256)] = task
        candidates = []
        seen = set()
        for completion in row["completions"]:
            messages = [{"role": "assistant", "content": completion}] if isinstance(completion, str) else completion
            code = extract_candidate(messages[-1].get("content") or "")
            key = hashlib.sha256(code.encode("utf-8")).hexdigest() if code else None
            dedup_key = key or (messages[-1].get("content") or "")
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            candidates.append((messages, code, key))
            if key:
                unique_codes.add((task.sha256, key))
        meta = {
            "reasoning_effort": row.get("reasoning_effort", "low"),
            "task_id": task.task_id,
            "source": row.get("source"),
            "turn": row.get("turn", 1),
            "turn1_reward": row.get("turn1_reward"),
        }
        groups.append((row["prompt"], task, candidates, meta))
    return tasks, groups, unique_codes


def score_groups(groups, args):
    cache = args.output / "scores"
    cache.mkdir(parents=True, exist_ok=True)
    tf32_flag = os.environ.get("INKLING_ALLOW_TF32", "1").strip().lower() not in ("0", "false", "no")
    written = 0
    skipped_spread = 0
    skipped_turn2_reg = 0
    with (args.output / "rescored_grpo.jsonl").open("w", encoding="utf-8") as dataset:
        for prompt, task, candidates, meta in groups:
            completions, rewards = [], []
            for messages, code, digest in candidates:
                reward = 0.0
                if digest:
                    stem = hashlib.sha256(
                        f"{args.oracle_id}:tf32={int(tf32_flag)}:{task.sha256}:{digest}:{args.correctness_only}".encode(),
                    ).hexdigest()
                    receipt = cache / f"{stem}.json"
                    if receipt.exists():
                        gate = json.loads(receipt.read_text(encoding="utf-8"))
                    else:
                        gate = asdict(verify_kernelbench_candidate(
                            task, code, measure_performance=not args.correctness_only,
                            triton_cache_dir=str(args.output / "triton-cache"),
                        ))
                        receipt.write_text(json.dumps(gate) + "\n", encoding="utf-8")
                    if gate["gate3_correct_ok"]:
                        reward = 1.0 if args.correctness_only else float(gate["reward"])
                    if not math.isfinite(reward):
                        raise ValueError("Verifier returned a nonfinite reward")
                completions.append(messages)
                rewards.append(reward)
            if len(rewards) < 2 or (max(rewards) - min(rewards)) < args.min_reward_spread:
                skipped_spread += 1
                continue
            turn1_r = meta.get("turn1_reward")
            if args.require_turn2_improvement and meta.get("turn", 1) >= 2 and turn1_r is not None:
                if max(rewards) <= float(turn1_r) + 0.02:
                    skipped_turn2_reg += 1
                    continue
            out_row = {
                "prompt": prompt,
                "completions": completions,
                "rewards": rewards,
                "reasoning_effort": meta["reasoning_effort"],
                "task_id": meta["task_id"],
            }
            if meta.get("source"):
                out_row["source"] = meta["source"]
            if meta.get("turn") is not None:
                out_row["turn"] = meta["turn"]
            dataset.write(json.dumps(out_row) + "\n")
            dataset.flush()
            written += 1
    print(
        f"Emitted {written} groups (skipped_spread={skipped_spread}, skipped_turn2_no_gain={skipped_turn2_reg}, "
        f"min_spread={args.min_reward_spread}, tf32={tf32_flag})"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--oracle-id", help="Verifier revision, GPU SKU, and precision policy")
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--min-reward-spread", type=float, default=0.05)
    parser.add_argument("--require-turn2-improvement", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only and not args.oracle_id:
        parser.error("--oracle-id is required to score and cache results")
    tasks, groups, unique_codes = collect(args)
    print(f"{len(groups)} groups, {len(tasks)} distinct task references, {len(unique_codes)} distinct runnable candidates")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "training_tasks.json").write_text(json.dumps(
        [asdict(task) for task in tasks.values()], indent=2,
    ) + "\n", encoding="utf-8")
    if not args.audit_only:
        score_groups(groups, args)


if __name__ == "__main__":
    main()
