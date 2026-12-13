"""Re-score offline GRPO candidates with the current KernelBench oracle."""

import argparse
import ast
import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

from eval_batched import CODE_BLOCK, extract_candidate
from eval_kernelbench import KernelBenchTask, verify_kernelbench_candidate


TASK_ID = re.compile(r"\bL([1-4])_(\d+)_[A-Za-z0-9_]+\b")


def task_from_prompt(prompt):
    text = "\n".join(message["content"] for message in prompt)
    match = TASK_ID.search(text)
    references = [part for part in CODE_BLOCK.findall(text)
                  if "class Model(" in part and "def get_inputs(" in part]
    if not match or len(references) != 1:
        raise ValueError("Expected one task ID and one runnable reference block")
    reference = references[0]
    digest = hashlib.sha256(reference.encode("utf-8")).hexdigest()
    return KernelBenchTask(match.group(), int(match[1]), int(match[2]), "", digest, reference)


def collect(args):
    holdout = json.loads(args.holdout_manifest.read_text(encoding="utf-8"))
    if isinstance(holdout, dict):
        holdout = holdout["tasks"]
    heldout_ids = {row["task_id"].rstrip("_") for row in holdout}
    heldout_hashes = {row["sha256"] for row in holdout}
    heldout_syntax = {
        ast.dump(ast.parse(row["source_code"]), include_attributes=False)
        for row in holdout if row.get("source_code")
    }
    tasks, unique_codes, groups = {}, set(), []
    for line, raw in enumerate(args.groups.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(raw)
        task = task_from_prompt(row["prompt"])
        reference_hashes = {
            hashlib.sha256(source.encode("utf-8")).hexdigest()
            for source in (task.source_code, task.source_code.strip(), task.source_code.rstrip() + "\n")
        }
        source_syntax = ast.dump(ast.parse(task.source_code), include_attributes=False)
        if (task.task_id.rstrip("_") in heldout_ids
                or heldout_hashes.intersection(reference_hashes)
                or source_syntax in heldout_syntax):
            raise ValueError(f"Holdout task in training input at line {line}: {task.task_id}")
        tasks[(task.task_id, task.sha256)] = task
        candidates = []
        seen = set()
        for completion in row["completions"]:
            messages = [{"role": "assistant", "content": completion}] if isinstance(completion, str) else completion
            code = extract_candidate(messages[-1]["content"])
            key = hashlib.sha256(code.encode("utf-8")).hexdigest() if code else None
            dedup_key = key or messages[-1]["content"]
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            candidates.append((messages, code, key))
            if key:
                unique_codes.add((task.sha256, key))
        groups.append((row["prompt"], task, candidates))
    return tasks, groups, unique_codes


def score_groups(groups, args):
    cache = args.output / "scores"
    cache.mkdir(parents=True, exist_ok=True)
    written = 0
    with (args.output / "rescored_grpo.jsonl").open("w", encoding="utf-8") as dataset:
        for prompt, task, candidates in groups:
            completions, rewards = [], []
            for messages, code, digest in candidates:
                reward = 0.0
                if digest:
                    stem = hashlib.sha256(
                        f"{args.oracle_id}:{task.sha256}:{digest}:{args.correctness_only}".encode(),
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
            if len(set(rewards)) > 1:
                dataset.write(json.dumps({"prompt": prompt, "completions": completions, "rewards": rewards}) + "\n")
                dataset.flush()
                written += 1
    print(f"Emitted {written} groups with fresh, nonconstant rewards")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--oracle-id", help="Verifier revision, GPU SKU, and precision policy")
    parser.add_argument("--correctness-only", action="store_true")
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
