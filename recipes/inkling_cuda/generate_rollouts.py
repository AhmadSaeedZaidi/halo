"""Generate fresh offline-GRPO groups from the training task manifest using batched vLLM."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from eval_batched import initial_prompt, request
from eval_kernelbench import KernelBenchTask


def generate(args, task):
    prompt = initial_prompt(task)
    query = {
        "model": args.model, "messages": prompt, "n": args.samples,
        "temperature": args.temperature, "top_p": 0.95, "max_tokens": args.max_tokens,
        "seed": args.seed, "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    key = hashlib.sha256(json.dumps([args.checkpoint_id, query], sort_keys=True).encode()).hexdigest()
    path = args.output / "groups" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = request(args.endpoint, "/v1/chat/completions", query)
    choices = result.get("choices", [])
    if len(choices) != args.samples:
        raise RuntimeError(f"{task.task_id}: expected {args.samples} samples, got {len(choices)}")
    completions = []
    for choice in choices:
        msg = {"role": "assistant", "content": choice["message"].get("content") or ""}
        if choice["message"].get("reasoning_content"):
            msg["reasoning_content"] = choice["message"]["reasoning_content"]
        completions.append([msg])
    group = {
        "task_id": task.task_id,
        "source": "vllm_rollout",
        "turn": 1,
        "reasoning_effort": "low",
        "prompt": prompt,
        "completions": completions,
        "finish_reasons": [choice.get("finish_reason") for choice in choices],
    }
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(group) + "\n", encoding="utf-8")
    partial.replace(path)
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--samples", default=4, type=int)
    parser.add_argument("--concurrency", default=8, type=int)
    parser.add_argument("--temperature", default=0.7, type=float)
    parser.add_argument("--max-tokens", default=4096, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    if urlparse(args.endpoint).hostname not in {"127.0.0.1", "::1", "localhost"}:
        parser.error("--endpoint must be a loopback vLLM server")
    if args.samples < 2 or args.concurrency < 1 or args.temperature <= 0 or args.max_tokens < 1:
        parser.error("Provide at least two samples, positive temperature, and valid batch/token limits")
    tasks = [KernelBenchTask(**row) for row in json.loads(args.tasks.read_text(encoding="utf-8"))]
    (args.output / "groups").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        with (args.output / "generated_groups.jsonl").open("w", encoding="utf-8") as out:
            for group in executor.map(lambda task: generate(args, task), tasks):
                out.write(json.dumps(group) + "\n")
                out.flush()
    print(f"Generated {len(tasks)} groups with {args.samples} completions per task")


if __name__ == "__main__":
    main()
