"""Round 5 P4: 3-Turn Hopper GEMM + CuTe Multi-Turn RLVR Rollout Collector & DatasetDict Builder.

Generates fresh on-policy multi-turn rollouts from merged `inkling2-mini-cute-sdft-v5` using
Halo's exact `inkling2_relative_flex` in-process HF generation (identical chat template,
`reasoning_effort="low"`, `skip_special_tokens=False` -> `parse_inkling_raw_output()`),
scores every unique candidate with our upgraded 4-Gate Verifier + Hopper NCU + `-Xptxas=-v` +
`compute_gemm_cute_reward`, constructs Kevin-32B Attempt-Ledger Turn 2 & Turn 3 prompts for
failing/slow GEMMs, and emits a zero-leakage task-grouped HF `DatasetDict` for
`scripts/training/grpo/offline.py recipes/inkling_cuda/inkling2_mini_grpo_v5_gemm_cute_h200.yaml`.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

WORKSPACE = Path(os.environ.get("HALO_WORKSPACE", "/workspace"))
REPO_DIR = Path(os.environ.get("HALO_REPO_DIR", str(WORKSPACE / "halo-private")))
RECIPE_DIR = REPO_DIR / "recipes" / "inkling_cuda"
for p in (str(RECIPE_DIR), str(REPO_DIR), str(WORKSPACE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datasets import Dataset, DatasetDict
from eval_batched import (
    build_attempt_ledger_prompt,
    extract_candidate,
    format_ledger_entry,
    initial_prompt,
)
from eval_kernelbench import (
    STRATIFIED_L1_IDS,
    STRATIFIED_L2_IDS,
    KernelBenchTask,
    ast_sha256,
    task_uses_tensor_cores,
    verify_kernelbench_candidate,
)
from kernel_verifier import GateResult
from run_brev_strict_pipeline import (
    batched_hf_generate,
    clear_cuda_memory,
    load_hf_for_generation,
    log,
    upload_file_to_hf,
)
from score_rollouts import compute_gemm_cute_reward


# Curated non-holdout KernelBench GEMM / linear-fusion train tasks (verified zero overlap with holdout 40)
# First 6 cover diverse L1 GEMM geometries (standard, 3D/4D batched, transposed, diagonal, symmetric)
TRAIN_L1_GEMM_IDS: tuple[int, ...] = (2, 8, 10, 11, 12, 16, 4, 13, 15, 17)
TRAIN_L2_GEMM_IDS: tuple[int, ...] = (
    9, 14, 22, 28, 30, 33, 37, 39, 40, 45,
    51, 55, 56, 59, 62, 64, 66, 68, 70, 75,
    76, 80, 84, 88, 94, 95, 97, 98,
)
# Non-GEMM Triton replay anchors (zero holdout overlap; high-spread fast anchors first)
TRAIN_NON_GEMM_ANCHORS: tuple[tuple[int, int], ...] = (
    (1, 41),  # MaxPooling1D (~32s verify, high speedup variance)
    (1, 24),  # LogSoftmax
    (1, 30),  # Softsign
    (1, 35),  # GroupNorm
    (1, 38),  # L1Norm
    (1, 19),  # ReLU
    (1, 20),  # LeakyReLU
    (1, 21),  # Sigmoid
)


def _load_holdout_guards(manifest_path: Path) -> tuple[set[str], set[str], set[str]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = raw["tasks"] if isinstance(raw, dict) and "tasks" in raw else raw
    ids = {r["task_id"].rstrip("_") for r in rows}
    shas = {r["sha256"] for r in rows if r.get("sha256")}
    asts = {r["ast_sha256"] for r in rows if r.get("ast_sha256")}
    if len(asts) != len(ids):
        raise ValueError(f"Holdout AST guard incomplete: {len(asts)} vs {len(ids)}")
    return ids, shas, asts


def _load_tasks_by_spec(
    kb_dir: Path,
    specs: list[tuple[int, int]],
    heldout_ids: set[str],
    heldout_shas: set[str],
    heldout_asts: set[str],
) -> list[KernelBenchTask]:
    tasks: list[KernelBenchTask] = []
    for level, num in specs:
        if (level == 1 and num in STRATIFIED_L1_IDS) or (level == 2 and num in STRATIFIED_L2_IDS):
            raise ValueError(f"Spec L{level}_{num} collides with stratified holdout IDs!")
        level_dir = kb_dir / "KernelBench" / f"level{level}"
        matches = sorted(level_dir.glob(f"{num}_*.py"))
        if not matches:
            log(f"WARN: KernelBench L{level} #{num} not found in {level_dir}; skipping")
            continue
        p = matches[0]
        src = p.read_text(encoding="utf-8")
        sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        tid = f"L{level}_{p.stem}"
        ast_h = ast_sha256(src)
        if tid.rstrip("_") in heldout_ids or sha in heldout_shas or ast_h in heldout_asts:
            raise ValueError(f"HOLDOUT LEAKAGE DETECTED while loading {tid}!")
        tasks.append(
            KernelBenchTask(
                task_id=tid,
                level=level,
                problem_num=num,
                file_path=str(p.relative_to(kb_dir)),
                sha256=sha,
                source_code=src,
            )
        )
    return tasks


def _gate_from_dict(d: dict[str, Any]) -> GateResult:
    valid = {f.name for f in dataclasses.fields(GateResult)}
    return GateResult(**{k: v for k, v in d.items() if k in valid})


def _verify_cached(
    task: KernelBenchTask,
    code: str,
    cache_dir: Path,
    oracle_id: str,
    *,
    enable_ncu: bool,
    ncu_if_speedup_below: float,
    triton_cache_dir: str,
) -> GateResult:
    code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    key = hashlib.sha256(f"{oracle_id}:ncu={int(enable_ncu)}:{task.sha256}:{code_sha}".encode()).hexdigest()
    path = cache_dir / f"{key}.json"
    if path.exists():
        return _gate_from_dict(json.loads(path.read_text(encoding="utf-8")))
    gate = verify_kernelbench_candidate(
        task,
        code,
        measure_performance=True,
        enable_ncu=enable_ncu,
        ncu_if_speedup_below=ncu_if_speedup_below,
        triton_cache_dir=triton_cache_dir,
    )
    path.write_text(json.dumps(dataclasses.asdict(gate)) + "\n", encoding="utf-8")
    return gate


def _assistant_msg(gen: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "role": "assistant",
            "reasoning_content": gen.get("reasoning_content") or "",
            "content": gen.get("answer") or "",
        }
    ]


def _dedup_and_score_group(
    task: KernelBenchTask,
    prompt: list[dict[str, str]],
    gens: list[dict[str, Any]],
    *,
    cache_dir: Path,
    oracle_id: str,
    enable_ncu: bool,
    optimize_threshold: float,
    triton_cache_dir: str,
) -> tuple[list[list[dict[str, str]]], list[float], list[tuple[str, GateResult | None, float]]]:
    is_tc = task_uses_tensor_cores(task.source_code)
    seen: set[str] = set()
    completions: list[list[dict[str, str]]] = []
    rewards: list[float] = []
    scored_items: list[tuple[str, GateResult | None, float]] = []

    for gen in gens:
        code = extract_candidate(gen.get("answer") or "") or extract_candidate(gen.get("raw_text") or "")
        dedup_key = hashlib.sha256(code.encode("utf-8")).hexdigest() if code else hashlib.sha256((gen.get("answer") or gen.get("raw_text") or "").encode("utf-8")).hexdigest()
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        gate: GateResult | None = None
        if code:
            gate = _verify_cached(
                task,
                code,
                cache_dir,
                oracle_id,
                enable_ncu=enable_ncu and is_tc,
                ncu_if_speedup_below=optimize_threshold,
                triton_cache_dir=triton_cache_dir,
            )
            rew = compute_gemm_cute_reward(dataclasses.asdict(gate), is_tc_task=is_tc)
        else:
            rew = 0.0
        completions.append(_assistant_msg(gen))
        rewards.append(float(rew))
        scored_items.append((code, gate, float(rew)))
    return completions, rewards, scored_items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help="Merged SDFT-v5 checkpoint directory")
    parser.add_argument("--kb-dir", type=Path, default=WORKSPACE / "KernelBench")
    parser.add_argument("--holdout-manifest", type=Path, default=WORKSPACE / "datasets" / "holdout_40_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "datasets" / "r5_gemm_rollouts")
    parser.add_argument("--dataset-out", type=Path, default=WORKSPACE / "datasets" / "inkling_gemm_cute_grpo_v5_ds")
    parser.add_argument("--oracle-id", type=str, default="h200-r5-hopper-cute-v1")
    parser.add_argument("--num-l1-gemms", type=int, default=10, help="Number of L1 GEMM tasks")
    parser.add_argument("--num-l2-gemms", type=int, default=14, help="Number of L2 GEMM tasks alongside L1 GEMMs")
    parser.add_argument("--num-non-gemm", type=int, default=6, help="Number of non-GEMM Triton replay anchors")
    parser.add_argument("--t1-samples", type=int, default=4)
    parser.add_argument("--t2-samples", type=int, default=4)
    parser.add_argument("--t3-samples", type=int, default=4)
    parser.add_argument("--max-t2-seeds", type=int, default=20)
    parser.add_argument("--max-t3-seeds", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--max-prompt-tokens", type=int, default=6144)
    parser.add_argument("--tail-extra-tokens", type=int, default=2048)
    parser.add_argument("--tail-max-rounds", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--optimize-threshold", type=float, default=1.3)
    parser.add_argument("--min-reward-spread", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=501)
    args = parser.parse_args()

    heldout_ids, heldout_shas, heldout_asts = _load_holdout_guards(args.holdout_manifest)
    specs = (
        [(1, i) for i in TRAIN_L1_GEMM_IDS[: args.num_l1_gemms]]
        + [(2, i) for i in TRAIN_L2_GEMM_IDS[: args.num_l2_gemms]]
        + list(TRAIN_NON_GEMM_ANCHORS[: args.num_non_gemm])
    )
    tasks = _load_tasks_by_spec(args.kb_dir, specs, heldout_ids, heldout_shas, heldout_asts)
    log(
        f"Loaded {len(tasks)} zero-leakage P4 training tasks "
        f"({min(args.num_l1_gemms, len(TRAIN_L1_GEMM_IDS))} L1 GEMM, {min(args.num_l2_gemms, len(TRAIN_L2_GEMM_IDS))} L2 GEMM, "
        f"{min(args.num_non_gemm, len(TRAIN_NON_GEMM_ANCHORS))} non-GEMM anchors)."
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Keep Triton's many small cache files on fast local /tmp (never on FUSE bucket mount!)
    triton_cache = str(WORKSPACE / "r5_triton_cache")

    all_groups: list[dict[str, Any]] = []
    turn2_seeds: list[dict[str, Any]] = []

    # ---- TURN 1: Generate N samples per task ----
    t1_cache_path = args.output_dir / "turn1_gens.json"
    if t1_cache_path.exists():
        log(f"Reusing cached Turn 1 generations from {t1_cache_path}")
        t1_raw = json.loads(t1_cache_path.read_text(encoding="utf-8"))
    else:
        model, tok = load_hf_for_generation(args.model_path)
        convs = [initial_prompt(t) for t in tasks for _ in range(args.t1_samples)]
        log(f"Turn 1: generating {len(convs)} samples ({len(tasks)} tasks x {args.t1_samples}) ...")
        flat_gens = batched_hf_generate(
            model,
            tok,
            convs,
            max_new_tokens=args.max_tokens,
            max_prompt_tokens=args.max_prompt_tokens,
            batch_size=args.batch_size,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            reasoning_effort="low",
            seed=args.seed,
            tail_extra_tokens=args.tail_extra_tokens,
            tail_max_rounds=args.tail_max_rounds,
        )
        del model, tok
        clear_cuda_memory()
        t1_raw = {
            t.task_id: flat_gens[i * args.t1_samples : (i + 1) * args.t1_samples]
            for i, t in enumerate(tasks)
        }
        t1_cache_path.write_text(json.dumps(t1_raw), encoding="utf-8")

    # Verify Turn 1 on free H200 (with Hopper NCU on slow passing GEMMs!)
    log("Turn 1: verifying unique candidates with 4-Gate Verifier + Hopper NCU ...")
    t1_backends: Counter[str] = Counter()
    t1_pass = 0
    t1_total = 0
    for t in tasks:
        p1 = initial_prompt(t)
        comps, rews, items = _dedup_and_score_group(
            t,
            p1,
            t1_raw[t.task_id],
            cache_dir=cache_dir,
            oracle_id=args.oracle_id,
            enable_ncu=True,
            optimize_threshold=args.optimize_threshold,
            triton_cache_dir=triton_cache,
        )
        for _c, _g, _r in items:
            t1_total += 1
            t1_backends[str(getattr(_g, "backend", "none") if _g is not None else "none")] += 1
            if _g is not None and _g.gate3_correct_ok:
                t1_pass += 1
        if len(rews) >= 2 and (max(rews) - min(rews)) >= args.min_reward_spread:
            all_groups.append({
                "task_id": t.task_id,
                "turn": 1,
                "source": "r5_turn1",
                "reasoning_effort": "low",
                "prompt": p1,
                "completions": comps,
                "rewards": rews,
            })
        # Pick up to 2 high-leverage Turn 2 states for GEMM tasks (1 NVCC/correctness failure + 1 slow NCU pass)
        if task_uses_tensor_cores(t.source_code):
            best_pass = max(
                ((c, g, r) for c, g, r in items if g is not None and g.gate3_correct_ok),
                key=lambda x: (x[1].gate4_speedup or 0.0),
                default=None,
            )
            fail_item = next(((c, g, r) for c, g, r in items if c and g is not None and not g.gate3_correct_ok), None)
            if fail_item is not None:
                c, g, r = fail_item
                ledger = [format_ledger_entry(1, g)]
                p2 = build_attempt_ledger_prompt(
                    t,
                    ledger_lines=ledger,
                    latest_code=c,
                    latest_gate=g,
                    best_code=best_pass[0] if best_pass else None,
                    best_speedup=best_pass[1].gate4_speedup if best_pass else None,
                    optimize_threshold=args.optimize_threshold,
                )
                turn2_seeds.append({
                    "task": t,
                    "kind": "repair",
                    "prompt": p2,
                    "ledger": ledger,
                    "prev_reward": r,
                    "best_code": best_pass[0] if best_pass else None,
                    "best_speedup": best_pass[1].gate4_speedup if best_pass else None,
                })
            if best_pass is not None and (best_pass[1].gate4_speedup or 0.0) < args.optimize_threshold:
                c, g, r = best_pass
                ledger = [format_ledger_entry(1, g)]
                p2 = build_attempt_ledger_prompt(
                    t,
                    ledger_lines=ledger,
                    latest_code=c,
                    latest_gate=g,
                    best_code=c,
                    best_speedup=g.gate4_speedup,
                    optimize_threshold=args.optimize_threshold,
                )
                turn2_seeds.append({
                    "task": t,
                    "kind": "ncu_opt",
                    "prompt": p2,
                    "ledger": ledger,
                    "prev_reward": r,
                    "best_code": c,
                    "best_speedup": g.gate4_speedup,
                })

    # Prioritize repair seeds (no pass yet first) + slowest NCU optimization seeds within --max-t2-seeds cap
    repair_t2 = [s for s in turn2_seeds if s["kind"] == "repair"]
    repair_t2.sort(key=lambda s: (s["best_speedup"] is not None, s["prev_reward"]))
    ncu_t2 = [s for s in turn2_seeds if s["kind"] == "ncu_opt"]
    ncu_t2.sort(key=lambda s: (s["best_speedup"] or 0.0))
    half_cap = max(1, args.max_t2_seeds // 2)
    selected_t2 = repair_t2[:half_cap] + ncu_t2[: args.max_t2_seeds - min(len(repair_t2), half_cap)]
    if len(selected_t2) < args.max_t2_seeds:
        rem = [s for s in (repair_t2[half_cap:] + ncu_t2) if s not in selected_t2]
        selected_t2.extend(rem[: args.max_t2_seeds - len(selected_t2)])
    turn2_seeds = selected_t2
    log(
        f"Turn 1 yielded {len(all_groups)} GRPO groups and {len(turn2_seeds)} capped Turn 2 Attempt-Ledger seeds "
        f"| verified={t1_pass}/{t1_total} backends={dict(t1_backends)}."
    )

    # ---- TURN 2: Attempt-Ledger Repair & NCU Optimization ----
    turn3_seeds: list[dict[str, Any]] = []
    if turn2_seeds:
        t2_cache_path = args.output_dir / "turn2_gens.json"
        if t2_cache_path.exists():
            log(f"Reusing cached Turn 2 generations from {t2_cache_path}")
            t2_raw = json.loads(t2_cache_path.read_text(encoding="utf-8"))
        else:
            model, tok = load_hf_for_generation(args.model_path)
            convs = [s["prompt"] for s in turn2_seeds for _ in range(args.t2_samples)]
            log(f"Turn 2: generating {len(convs)} Attempt-Ledger samples ({len(turn2_seeds)} seeds x {args.t2_samples}) ...")
            flat_gens = batched_hf_generate(
                model,
                tok,
                convs,
                max_new_tokens=args.max_tokens,
                max_prompt_tokens=args.max_prompt_tokens,
                batch_size=max(8, min(args.batch_size, 40)),
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                reasoning_effort="low",
                seed=args.seed + 1000,
                tail_extra_tokens=args.tail_extra_tokens,
                tail_max_rounds=args.tail_max_rounds,
            )
            del model, tok
            clear_cuda_memory()
            t2_raw = [
                flat_gens[i * args.t2_samples : (i + 1) * args.t2_samples]
                for i in range(len(turn2_seeds))
            ]
            t2_cache_path.write_text(json.dumps(t2_raw), encoding="utf-8")

        log("Turn 2: verifying Attempt-Ledger continuations + Hopper NCU ...")
        for seed_obj, gens in zip(turn2_seeds, t2_raw, strict=True):
            t = seed_obj["task"]
            comps, rews, items = _dedup_and_score_group(
                t,
                seed_obj["prompt"],
                gens,
                cache_dir=cache_dir,
                oracle_id=args.oracle_id,
                enable_ncu=True,
                optimize_threshold=args.optimize_threshold,
                triton_cache_dir=triton_cache,
            )
            spread = (max(rews) - min(rews)) if rews else 0.0
            improved = bool(rews) and (max(rews) > seed_obj["prev_reward"] + 0.02)
            keep_t2 = len(rews) >= 2 and (
                (spread >= args.min_reward_spread and improved)
                or (seed_obj["kind"] == "ncu_opt" and spread >= 0.15 and max(rews) >= seed_obj["prev_reward"] - 0.01)
            )
            if keep_t2:
                all_groups.append({
                    "task_id": t.task_id,
                    "turn": 2,
                    "source": f"r5_turn2_{seed_obj['kind']}",
                    "reasoning_effort": "low",
                    "prompt": seed_obj["prompt"],
                    "completions": comps,
                    "rewards": rews,
                })
            # Escalate up to 1 slow-but-passing or newly-repaired state into Turn 3
            best_t2 = max(
                ((c, g, r) for c, g, r in items if g is not None and g.gate3_correct_ok),
                key=lambda x: (x[1].gate4_speedup or 0.0),
                default=None,
            )
            if best_t2 is not None and (best_t2[1].gate4_speedup or 0.0) < args.optimize_threshold:
                c, g, r = best_t2
                new_ledger = list(seed_obj["ledger"]) + [format_ledger_entry(2, g)]
                best_code = c if (g.gate4_speedup or 0.0) >= (seed_obj["best_speedup"] or 0.0) else seed_obj["best_code"]
                best_sp = max(g.gate4_speedup or 0.0, seed_obj["best_speedup"] or 0.0)
                p3 = build_attempt_ledger_prompt(
                    t,
                    ledger_lines=new_ledger,
                    latest_code=c,
                    latest_gate=g,
                    best_code=best_code,
                    best_speedup=best_sp,
                    optimize_threshold=args.optimize_threshold,
                )
                turn3_seeds.append({
                    "task": t,
                    "kind": "t3_ncu_opt",
                    "prompt": p3,
                    "prev_reward": r,
                })

    # Deduplicate Turn 3 seeds to max 1 per task and cap to --max-t3-seeds to keep runtime tight
    seen_t3_tasks: set[str] = set()
    turn3_seeds = [s for s in turn3_seeds if not (s["task"].task_id in seen_t3_tasks or seen_t3_tasks.add(s["task"].task_id))]
    turn3_seeds.sort(key=lambda s: s["prev_reward"])
    turn3_seeds = turn3_seeds[: args.max_t3_seeds]
    log(f"Turn 2 cumulative groups={len(all_groups)}; Turn 3 seeds={len(turn3_seeds)}.")

    # ---- TURN 3: Deep Hopper NCU Optimization ----
    if turn3_seeds and args.t3_samples >= 2:
        t3_cache_path = args.output_dir / "turn3_gens.json"
        if t3_cache_path.exists():
            log(f"Reusing cached Turn 3 generations from {t3_cache_path}")
            t3_raw = json.loads(t3_cache_path.read_text(encoding="utf-8"))
        else:
            model, tok = load_hf_for_generation(args.model_path)
            convs = [s["prompt"] for s in turn3_seeds for _ in range(args.t3_samples)]
            log(f"Turn 3: generating {len(convs)} samples ({len(turn3_seeds)} seeds x {args.t3_samples}) ...")
            flat_gens = batched_hf_generate(
                model,
                tok,
                convs,
                max_new_tokens=args.max_tokens,
                max_prompt_tokens=args.max_prompt_tokens,
                batch_size=max(8, min(args.batch_size, 24)),
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                reasoning_effort="low",
                seed=args.seed + 2000,
                tail_extra_tokens=args.tail_extra_tokens,
                tail_max_rounds=args.tail_max_rounds,
            )
            del model, tok
            clear_cuda_memory()
            t3_raw = [
                flat_gens[i * args.t3_samples : (i + 1) * args.t3_samples]
                for i in range(len(turn3_seeds))
            ]
            t3_cache_path.write_text(json.dumps(t3_raw), encoding="utf-8")

        for seed_obj, gens in zip(turn3_seeds, t3_raw, strict=True):
            t = seed_obj["task"]
            comps, rews, _ = _dedup_and_score_group(
                t,
                seed_obj["prompt"],
                gens,
                cache_dir=cache_dir,
                oracle_id=args.oracle_id,
                enable_ncu=False,
                optimize_threshold=args.optimize_threshold,
                triton_cache_dir=triton_cache,
            )
            spread = (max(rews) - min(rews)) if rews else 0.0
            improved = bool(rews) and (max(rews) > seed_obj["prev_reward"] + 0.02)
            keep_t3 = len(rews) >= 2 and (
                (spread >= args.min_reward_spread and improved)
                or (spread >= 0.15 and max(rews) >= seed_obj["prev_reward"] - 0.01)
            )
            if keep_t3:
                all_groups.append({
                    "task_id": t.task_id,
                    "turn": 3,
                    "source": "r5_turn3_ncu_opt",
                    "reasoning_effort": "low",
                    "prompt": seed_obj["prompt"],
                    "completions": comps,
                    "rewards": rews,
                })

    if not all_groups:
        raise RuntimeError("No valid high-spread GRPO groups produced in P4!")

    # Uniform Arrow schema normalization + final holdout leakage guard
    normalized: list[dict[str, Any]] = []
    for g in all_groups:
        tid = str(g["task_id"])
        if tid.rstrip("_") in heldout_ids:
            raise ValueError(f"Holdout task_id leaked into P4 GRPO: {tid}")
        norm_prompt = [
            {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
            for m in g["prompt"]
        ]
        p0 = norm_prompt[0]["content"] if norm_prompt else ""
        for blk in re.findall(r"(?ms)^```(?:python|py)?[ \t]*\n(.*?)^```[ \t]*(?:\n|\Z)", p0):
            try:
                blk_ast = ast_sha256(blk)
            except SyntaxError:
                blk_ast = None
            if blk_ast and blk_ast in heldout_asts:
                raise ValueError(f"Holdout AST leaked into P4 GRPO prompt: {tid}")
        norm_comps = [
            [
                {
                    "role": str(m.get("role") or "assistant"),
                    "content": str(m.get("content") or ""),
                    "reasoning_content": str(m.get("reasoning_content") or ""),
                }
                for m in comp
            ]
            for comp in g["completions"]
        ]
        normalized.append({
            "task_id": tid,
            "turn": int(g["turn"]),
            "source": str(g["source"]),
            "reasoning_effort": str(g.get("reasoning_effort") or "low"),
            "prompt": norm_prompt,
            "completions": norm_comps,
            "rewards": [float(x) for x in g["rewards"]],
        })

    # Save raw JSONL
    jsonl_path = args.output_dir / "r5_gemm_cute_grpo_groups.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for g in normalized:
            f.write(json.dumps(g) + "\n")

    # Task-grouped train/test split (zero task overlap between train and test!)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in normalized:
        by_task[g["task_id"]].append(g)
    task_ids = sorted(by_task.keys())
    rng = random.Random(args.seed)
    rng.shuffle(task_ids)
    n_test_tasks = max(2, round(0.10 * len(task_ids)))
    test_tids = set(task_ids[:n_test_tasks])
    train_rows = [row for tid in task_ids if tid not in test_tids for row in by_task[tid]]
    test_rows = [row for tid in task_ids if tid in test_tids for row in by_task[tid]]
    rng.shuffle(train_rows)

    ds = DatasetDict({
        "train": Dataset.from_list(train_rows),
        "test": Dataset.from_list(test_rows),
    })
    args.dataset_out.parent.mkdir(parents=True, exist_ok=True)
    if args.dataset_out.exists():
        shutil.rmtree(args.dataset_out)
    ds.save_to_disk(str(args.dataset_out))

    stats = {
        "total_groups": len(normalized),
        "train_groups": len(train_rows),
        "test_groups": len(test_rows),
        "unique_tasks": len(task_ids),
        "by_source": dict(Counter(g["source"] for g in normalized)),
        "by_turn": dict(Counter(g["turn"] for g in normalized)),
        "dataset_out": str(args.dataset_out),
    }
    stats_path = args.output_dir / "p4_dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    log("P4 DatasetDict saved: " + json.dumps(stats))
    upload_file_to_hf(jsonl_path, "datasets/r5_gemm_cute_grpo_groups.jsonl")
    upload_file_to_hf(stats_path, "datasets/r5_gemm_cute_grpo_stats.json")


if __name__ == "__main__":
    main()
