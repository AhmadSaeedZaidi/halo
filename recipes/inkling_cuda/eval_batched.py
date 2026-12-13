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


def feedback(gate):
    details = {
        "verdict": gate.verdict,
        "error": gate.error_detail,
        "max_abs_err": gate.gate3_max_abs_err,
        "correctness_cases": [gate.gate3_edge_cases_passed, gate.gate3_edge_cases_total],
    }
    return {
        "role": "user",
        "content": "Observed verifier result:\n" + json.dumps(details)
        + "\nRepair the cause and return the entire Python implementation.",
    }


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
        task.task_id: {"task_id": task.task_id, "level": task.level,
                       "compile_ok": False, "correct_ok": False}
        for task in tasks
    }
    rounds = []
    with (args.output / "attempts.jsonl").open("w", encoding="utf-8") as attempts:
        for turn in range(1, args.turns + 1):
            active = [task for task in tasks if not scores[task.task_id]["correct_ok"]]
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
                    history.append({"role": "assistant", "content": result["answer"]})
                    if code:
                        gate = verify_kernelbench_candidate(
                            task, code, measure_performance=not args.correctness_only,
                            triton_cache_dir=str(args.output / "triton-cache"),
                        )
                        score = scores[task.task_id]
                        score["compile_ok"] |= gate.gate2_compile_ok
                        score["correct_ok"] = gate.gate3_correct_ok
                        if gate.gate3_correct_ok:
                            score.update(best_speedup=gate.gate4_speedup, solved_turn=turn)
                        history.append(feedback(gate))
                        verdict = asdict(gate)
                    else:
                        verdict = {"verdict": "no_complete_implementation"}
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
    parser.add_argument("--max-tokens", default=3072, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--sleep-engine", action="store_true")
    parser.add_argument("--correctness-only", action="store_true")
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
