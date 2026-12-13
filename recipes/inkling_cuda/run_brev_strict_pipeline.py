#!/usr/bin/env python3
"""Disk-safe, resumable end-to-end multi-turn RLVR pipeline for Inkling-2-Mini on 1x H200 (Brev).

Stages:
  0 (prepare)      : Verify/build merged grpo-v3 on /dev/shm, pin KernelBench, write AST holdout manifest,
                     clean SFT v3 dataset (drop legacy propose_patch / <mm:think>, add reasoning_effort='low').
  1 (eval_grpo_v3) : 40-task 3-turn profiler-guided eval of grpo-v3 baseline (+ HF upload).
  2 (sft_v3)       : Train SFT v3 -> upload LoRA -> merge to /dev/shm (deleting old merged dir first) ->
                     run 40-task 3-turn eval of sft-v3-strict (+ HF upload) as smoke/verbosity gate.
  3 (grpo_v4_data) : Build multi-turn Offline GRPO v4 dataset (3a Tri-Arch rescore + 3b fresh Turn-1 rollouts
                     + 3c Turn-2 profiler optimization & repair rollouts) -> task-grouped train/test DatasetDict
                     -> upload JSONL + stats to HF.
  4 (grpo_v4)      : Train Offline GRPO (DAPO) v4 -> upload LoRA -> merge to /dev/shm (deleting sft-v3 merged dir).
  5 (final_evals)  : 40-task 3-turn eval of grpo-v4-strict -> strict INKLING_ALLOW_TF32=0 (1e-4) audit across
                     models -> delete merged dir -> 40-task 3-turn eval of base thinkingmachines/Inkling-2-Mini ->
                     write & upload consolidated comparison report.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Ensure recipes/inkling_cuda is importable
WORKSPACE = Path(os.environ.get("HALO_WORKSPACE", "/workspace"))
REPO_DIR = Path(os.environ.get("HALO_REPO_DIR", str(WORKSPACE / "halo-private")))
RECIPE_DIR = REPO_DIR / "recipes" / "inkling_cuda"
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import torch
from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from eval_batched import (
    KERNELBENCH_SHA,
    extract_candidate,
    format_feedback,
    initial_prompt,
    parse_inkling_raw_output,
)
from eval_kernelbench import (
    KernelBenchTask,
    aggregate_kernelbench_metrics,
    ast_sha256,
    ensure_kernelbench_checkout,
    load_stratified_tasks,
    verify_kernelbench_candidate,
)
from kernel_verifier import GateResult


def _gate_from_dict(d: dict[str, Any]) -> GateResult:
    valid = {f.name for f in dataclasses.fields(GateResult)}
    return GateResult(**{k: v for k, v in d.items() if k in valid})


def _reward_from_gate(gate) -> float:
    """Match score_rollouts.py identically: 0.0 on failure, continuous verifiable reward on pass."""
    if not gate.gate3_correct_ok:
        return 0.0
    rew = float(gate.reward)
    if not math.isfinite(rew):
        return 0.0
    return rew


def _load_holdout_manifest() -> list[dict[str, Any]]:
    raw = json.loads(HOLDOUT_MANIFEST.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return list(raw.get("tasks") or [])
    return list(raw)

BASE_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
HF_RUNS_REPO = os.environ.get("HF_RUNS_REPO", "Rolaficus/halo-runs")

KB_DIR = WORKSPACE / "KernelBench"
DATASETS_DIR = WORKSPACE / "datasets"
MERGED_DIR = WORKSPACE / "merged"
CKPTS_DIR = WORKSPACE / "checkpoints"
EVALS_DIR = WORKSPACE / "evals"
BASE_ADAPTERS_DIR = WORKSPACE / "base_adapters" / "checkpoints"

HOLDOUT_MANIFEST = DATASETS_DIR / "holdout_40_manifest.json"
SFT_RAW_PATH = DATASETS_DIR / "inkling_cuda_sft_v3_strict.jsonl"
SFT_READY_PATH = DATASETS_DIR / "inkling_cuda_sft_v3_strict_ready.jsonl"
TRIARCH_RAW_PATH = DATASETS_DIR / "inkling_cuda_offline_grpo_kb_triarch.jsonl"

MERGED_GRPO_V3 = MERGED_DIR / "inkling2-mini-grpo-v3"
MERGED_SFT_V3 = MERGED_DIR / "inkling2-mini-sft-v3-strict"
MERGED_GRPO_V4 = MERGED_DIR / "inkling2-mini-grpo-v4-strict"

SFT_CKPT_DIR = CKPTS_DIR / "inkling2-mini-cuda-sft-v3-strict"
GRPO_CKPT_DIR = CKPTS_DIR / "inkling2-mini-cuda-grpo-v4-strict"

BASE_ADAPTER_CHAIN = [
    BASE_ADAPTERS_DIR / "inkling2-mini-cuda-sft-v2" / "checkpoint-51",
    BASE_ADAPTERS_DIR / "inkling2-mini-cuda-sdpg-v2" / "checkpoint-68",
    BASE_ADAPTERS_DIR / "inkling2-mini-cuda-grpo-v2" / "checkpoint-123",
    BASE_ADAPTERS_DIR / "inkling2-mini-cuda-grpo-v3" / "checkpoint-250",
]

ORACLE_ID = "h200-tf32-pertgate-v2"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    log("RUN: " + " ".join(cmd))
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=merged_env, check=True)


def log_disk_usage(tag: str) -> None:
    for path in ("/", "/dev/shm", str(WORKSPACE)):
        if os.path.exists(path):
            usage = shutil.disk_usage(path)
            used_gb = usage.used / (1024**3)
            free_gb = usage.free / (1024**3)
            pct = 100.0 * usage.used / max(usage.total, 1)
            log(f"DISK [{tag}] {path}: {used_gb:.1f}G used, {free_gb:.1f}G free ({pct:.1f}%)")


def latest_checkpoint(ckpt_root: Path) -> Path:
    if (ckpt_root / "adapter_config.json").exists():
        return ckpt_root
    ckpts = []
    for p in ckpt_root.glob("checkpoint-*"):
        if p.is_dir() and (p / "adapter_config.json").exists():
            try:
                step = int(p.name.split("-")[-1])
            except ValueError:
                step = -1
            ckpts.append((step, p))
    if not ckpts:
        raise FileNotFoundError(f"No LoRA adapter checkpoint found in {ckpt_root}")
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def upload_folder_to_hf(local_dir: Path, path_in_repo: str) -> None:
    prefix = path_in_repo.strip("/")
    outputs_root = os.environ.get("HALO_OUTPUTS_DIR", "").strip()
    if outputs_root and Path(outputs_root).exists():
        dst_root = Path(outputs_root) / prefix
        copied = 0
        for p in sorted(local_dir.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(local_dir).parts
            if any(part in ("triton-cache", "__pycache__") for part in rel_parts):
                continue
            if p.name.endswith(".tmp"):
                continue
            dst = dst_root.joinpath(*rel_parts)
            if dst.resolve() == p.resolve():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            copied += 1
        log(f"Synced {copied} files from {local_dir} -> mounted bucket {dst_root}.")
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        log(f"WARN: HF_TOKEN unset; skipping upload of {local_dir} -> {path_in_repo}")
        return
    api = HfApi(token=token)
    add_pairs: list[tuple[Path, str]] = []
    for p in sorted(local_dir.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(local_dir).parts
        if any(part in ("triton-cache", "__pycache__") for part in rel_parts):
            continue
        if p.name.endswith(".tmp"):
            continue
        remote = f"{prefix}/" + "/".join(rel_parts)
        add_pairs.append((p, remote))
    if not add_pairs:
        log(f"WARN: No files found to upload in {local_dir}")
        return
    log(f"Uploading {len(add_pairs)} files from {local_dir} -> bucket {HF_RUNS_REPO}/{prefix} ...")
    api.batch_bucket_files(HF_RUNS_REPO, add=add_pairs)
    log(f"Uploaded {prefix} ({len(add_pairs)} files) to HF bucket {HF_RUNS_REPO}.")


def upload_file_to_hf(local_file: Path, path_in_repo: str) -> None:
    remote = path_in_repo.strip("/")
    outputs_root = os.environ.get("HALO_OUTPUTS_DIR", "").strip()
    if outputs_root and Path(outputs_root).exists():
        dst = Path(outputs_root) / remote
        if dst.resolve() != local_file.resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_file, dst)
        log(f"Synced {local_file} -> mounted bucket {dst}.")
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        log(f"WARN: HF_TOKEN unset; skipping upload of {local_file} -> {path_in_repo}")
        return
    api = HfApi(token=token)
    log(f"Uploading {local_file} -> bucket {HF_RUNS_REPO}/{remote} ...")
    api.batch_bucket_files(HF_RUNS_REPO, add=[(local_file, remote)])
    log(f"Uploaded {remote} to HF bucket {HF_RUNS_REPO}.")


def _load_model_bf16(
    model_source: str,
    device_map: str | None = "cpu",
    attn_implementation: str | None = None,
):
    kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    if device_map is not None:
        kwargs["device_map"] = device_map
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    try:
        return AutoModelForImageTextToText.from_pretrained(model_source, **kwargs)
    except Exception as exc:
        log(f"AutoModelForImageTextToText failed ({exc}); falling back to AutoModelForCausalLM")
        return AutoModelForCausalLM.from_pretrained(model_source, **kwargs)


def _save_merged_clean(model, tokenizer, out_dir: Path) -> None:
    tmp_dir = out_dir.parent / f"{out_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    log(f"Saving merged bf16 model to {tmp_dir} ...")
    try:
        model.save_pretrained(str(tmp_dir), safe_serialization=True)
    except Exception as exc:
        log(f"safe_serialization=True failed ({exc}); retrying with safe_serialization=False")
        model.save_pretrained(str(tmp_dir), safe_serialization=False)
    tokenizer.save_pretrained(str(tmp_dir))

    cfg_path = tmp_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        changed = False
        if "quantization_config" in cfg:
            cfg.pop("quantization_config", None)
            changed = True
        if isinstance(cfg.get("text_config"), dict) and "quantization_config" in cfg["text_config"]:
            cfg["text_config"].pop("quantization_config", None)
            changed = True
        if changed:
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            log("Stripped quantization_config from saved config.json")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)
    log(f"Saved merged model atomically at {out_dir}")


def merge_adapters_disk_safe(
    base_source: str | Path,
    adapters: list[Path],
    out_dir: Path,
    delete_old_merged: Path | None = None,
) -> None:
    """Load base into CPU RAM, merge LoRA adapters sequentially, delete old /dev/shm merged dir
    BEFORE writing out_dir so /dev/shm never exceeds 1 merged model (~53 GB / 99 GB)."""
    if (out_dir / "config.json").exists():
        log(f"Merged checkpoint already exists at {out_dir}; skipping merge.")
        return
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    log_disk_usage(f"before_merge_{out_dir.name}")
    log(f"Loading base model {base_source} in bf16 on CPU...")
    tok = AutoTokenizer.from_pretrained(str(base_source), trust_remote_code=True)
    model = _load_model_bf16(str(base_source), device_map="cpu")
    for ad in adapters:
        if not ad.exists():
            raise FileNotFoundError(f"Missing LoRA adapter directory: {ad}")
        log(f"Merging LoRA adapter {ad} ...")
        peft_model = PeftModel.from_pretrained(model, str(ad))
        model = peft_model.merge_and_unload()
        del peft_model
        gc.collect()

    if delete_old_merged is not None and delete_old_merged.exists() and delete_old_merged != out_dir:
        log(f"Freeing /dev/shm: removing previous merged dir {delete_old_merged} before saving {out_dir.name}...")
        shutil.rmtree(delete_old_merged)
        log_disk_usage(f"after_rm_{delete_old_merged.name}")

    _save_merged_clean(model, tok, out_dir)
    del model, tok
    gc.collect()
    log_disk_usage(f"after_merge_{out_dir.name}")


def ensure_merged_stage(target: Path) -> None:
    """Crash-resilient helper: if target merged dir is missing, reconstruct it cleanly from BASE_MODEL_ID
    (on disk, NOT /dev/shm) + adapter chain after clearing /dev/shm so safetensors mmap never pins tmpfs space."""
    if (target / "config.json").exists():
        return
    if MERGED_DIR.exists():
        for child in list(MERGED_DIR.iterdir()):
            if child != target:
                log(f"Freeing /dev/shm: removing {child} before building {target.name}...")
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    if target == MERGED_GRPO_V3:
        merge_adapters_disk_safe(BASE_MODEL_ID, BASE_ADAPTER_CHAIN, MERGED_GRPO_V3)
    elif target == MERGED_SFT_V3:
        sft_ad = latest_checkpoint(SFT_CKPT_DIR)
        merge_adapters_disk_safe(BASE_MODEL_ID, BASE_ADAPTER_CHAIN + [sft_ad], MERGED_SFT_V3)
    elif target == MERGED_GRPO_V4:
        grpo_ad = latest_checkpoint(GRPO_CKPT_DIR)
        merge_adapters_disk_safe(BASE_MODEL_ID, BASE_ADAPTER_CHAIN + [grpo_ad], MERGED_GRPO_V4)
    else:
        raise ValueError(f"Unknown merged stage target: {target}")


# ---------------------------------------------------------------------------
# Batched in-process HF generation for Inkling-2-Mini (exact template fidelity)
# ---------------------------------------------------------------------------

def load_hf_for_generation(model_path: str | Path):
    log(f"Loading HF model onto H200 for generation: {model_path}")
    attn_impl: str | None = None
    try:
        from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
        from halo.models.families.inkling2 import apply_inkling2_patches

        apply_inkling2_patches()
        attn_impl = register_inkling2_relative_flex()
        log(f"Enabled Halo Inkling-2 patches + {attn_impl} for low-VRAM prefill.")
    except Exception as exc:
        log(f"WARN: Could not enable inkling2_relative_flex ({exc}); using default attention.")
    tok = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = "<|endoftext|>"
    tok.padding_side = "left"
    tok.truncation_side = "left"
    model = _load_model_bf16(str(model_path), device_map="cuda", attn_implementation=attn_impl)
    model.eval()
    return model, tok


def clear_cuda_memory() -> None:
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
        alloc_gb = torch.cuda.memory_allocated() / (1024**3)
        resv_gb = torch.cuda.memory_reserved() / (1024**3)
        log(f"Unloaded HF model and cleared CUDA cache (allocated={alloc_gb:.2f} GiB, reserved={resv_gb:.2f} GiB).")
    else:
        log("Unloaded HF model and cleared CUDA cache.")


def batched_hf_generate(
    model,
    tok,
    conversations: list[list[dict[str, Any]]],
    *,
    max_new_tokens: int = 4096,
    max_prompt_tokens: int = 4608,
    batch_size: int = 40,
    do_sample: bool = False,
    temperature: float = 0.0,
    top_p: float = 0.95,
    reasoning_effort: str = "low",
    seed: int = 42,
    tail_extra_tokens: int = 0,
    tail_max_rounds: int = 2,
) -> list[dict[str, Any]]:
    """Run batched Inkling-2-Mini generation with exact chat_template + reasoning_effort,
    length-sorted batching, OOM-safe auto-halving, automatic tail continuation on length
    truncation, and special-token-aware decoding."""
    rendered: list[str] = []
    prompt_lens: list[int] = []
    truncated_prompts = 0
    for msgs in conversations:
        try:
            text = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
            )
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        n_toks = len(tok.encode(text, add_special_tokens=False))
        if n_toks > max_prompt_tokens:
            truncated_prompts += 1
        rendered.append(text)
        prompt_lens.append(n_toks)
    if truncated_prompts:
        log(f"WARN: {truncated_prompts}/{len(conversations)} prompts exceeded max_prompt_tokens={max_prompt_tokens}")

    eos_ids = []
    if tok.eos_token_id is not None:
        eos_ids.append(tok.eos_token_id)
    for special in ("<|content_model_end_sampling|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)
    eos_set = set(eos_ids)
    eos_arg: int | list[int] | None = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)

    total = len(rendered)
    # Always sort by prompt length so similar-length prompts batch together (avoids 1 long prompt
    # forcing eager prefill OOM across an entire Turn-2/3 batch)
    order = sorted(range(total), key=lambda i: prompt_lens[i])

    def _run_chunk(
        chunk_texts: list[str],
        chunk_seed: int,
        *,
        chunk_max_prompt: int = max_prompt_tokens,
        chunk_max_new: int = max_new_tokens,
    ) -> list[dict[str, Any]]:
        oom = False
        try:
            enc = tok(
                chunk_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=chunk_max_prompt,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(model.device)
            attention_mask = enc["attention_mask"].to(model.device)
            prompt_len = input_ids.shape[1]

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": chunk_max_new,
                "pad_token_id": tok.pad_token_id,
                "eos_token_id": eos_arg,
                "use_cache": True,
            }
            if do_sample:
                torch.manual_seed(chunk_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(chunk_seed)
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
            else:
                gen_kwargs.update(do_sample=False)

            t0 = time.monotonic()
            with torch.inference_mode():
                gen_ids = model.generate(**gen_kwargs)
            dt = time.monotonic() - t0

            chunk_out: list[dict[str, Any]] = []
            tok_counts: list[int] = []
            for j in range(len(chunk_texts)):
                new_ids = gen_ids[j][prompt_len:]
                while len(new_ids) > 0 and int(new_ids[-1]) == tok.pad_token_id:
                    new_ids = new_ids[:-1]
                gen_tokens = int(len(new_ids))
                tok_counts.append(gen_tokens)
                raw_text = tok.decode(new_ids, skip_special_tokens=False)
                parsed = parse_inkling_raw_output(raw_text)
                ended_with_eos = len(new_ids) > 0 and int(new_ids[-1]) in eos_set
                truncated = (gen_tokens >= chunk_max_new) and (not ended_with_eos)
                chunk_out.append(
                    {
                        "answer": parsed["content"],
                        "reasoning_content": parsed["reasoning_content"],
                        "raw_text": raw_text,
                        "gen_tokens": gen_tokens,
                        "truncated": truncated,
                        "tail_extended": False,
                        "tail_rounds_used": 0,
                        "finish_reason": "length" if truncated else "stop",
                        "batch_seconds": round(dt / max(len(chunk_texts), 1), 3),
                    }
                )
            tok_sorted = sorted(tok_counts)
            med_toks = tok_sorted[len(tok_sorted) // 2] if tok_sorted else 0
            n_trunc = sum(1 for r in chunk_out if r["truncated"])
            log(
                f"  Batch n={len(chunk_texts)} prompt_len={prompt_len} done in {dt:.1f}s | "
                f"gen_toks min/med/max={tok_sorted[0]}/{med_toks}/{tok_sorted[-1]} trunc={n_trunc}/{len(chunk_texts)}"
            )
            del enc, input_ids, attention_mask, gen_kwargs, gen_ids
            torch.cuda.empty_cache()
            return chunk_out
        except torch.cuda.OutOfMemoryError:
            if len(chunk_texts) <= 1:
                raise
            oom = True
        # IMPORTANT: recurse OUTSIDE the except block so Python frees the exception traceback
        # and all CUDA tensors held by model.generate()'s stack frames!
        if oom:
            enc = input_ids = attention_mask = gen_kwargs = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            mid = len(chunk_texts) // 2
            log(f"WARN: OOM at batch_size={len(chunk_texts)}; auto-halving into {mid} + {len(chunk_texts) - mid}")
            return _run_chunk(
                chunk_texts[:mid],
                chunk_seed,
                chunk_max_prompt=chunk_max_prompt,
                chunk_max_new=chunk_max_new,
            ) + _run_chunk(
                chunk_texts[mid:],
                chunk_seed + mid,
                chunk_max_prompt=chunk_max_prompt,
                chunk_max_new=chunk_max_new,
            )
        raise RuntimeError("Unreachable")

    outputs: list[dict[str, Any] | None] = [None] * total
    done = 0
    pos = 0
    while pos < total:
        # With inkling2_relative_flex, prefill memory is linear in seq len; still cap very long prompts
        cand_end = min(pos + batch_size, total)
        max_pl = min(prompt_lens[order[cand_end - 1]], max_prompt_tokens)
        if max_pl <= 2800:
            eff_bs = batch_size
        else:
            eff_bs = min(batch_size, 24)
        idxs = order[pos : pos + eff_bs]
        chunk_texts = [rendered[i] for i in idxs]
        chunk_out = _run_chunk(chunk_texts, seed + pos)
        for orig_i, rec in zip(idxs, chunk_out, strict=True):
            outputs[orig_i] = rec
        done += len(idxs)
        pos += len(idxs)
        log(f"  Generated {done}/{total}")

    # Automatic tail continuation for any outputs that hit max_new_tokens without EOS
    if tail_extra_tokens > 0 and tail_max_rounds > 0:
        for tail_round in range(1, tail_max_rounds + 1):
            trunc_idxs = [i for i, o in enumerate(outputs) if o is not None and o.get("truncated")]
            if not trunc_idxs:
                break
            log(
                f"  Tail continuation round {tail_round}/{tail_max_rounds} for "
                f"{len(trunc_idxs)}/{total} truncated outputs (+{tail_extra_tokens} max tokens)..."
            )
            cont_max_prompt = max_prompt_tokens + max_new_tokens + (tail_round - 1) * tail_extra_tokens + 256
            cont_bs = max(1, min(batch_size, 8))
            for start in range(0, len(trunc_idxs), cont_bs):
                sub_idxs = trunc_idxs[start : start + cont_bs]
                sub_texts = [rendered[i] + outputs[i]["raw_text"] for i in sub_idxs]
                cont_out = _run_chunk(
                    sub_texts,
                    seed + 10000 * tail_round + start,
                    chunk_max_prompt=cont_max_prompt,
                    chunk_max_new=tail_extra_tokens,
                )
                for orig_i, crec in zip(sub_idxs, cont_out, strict=True):
                    prev = outputs[orig_i]
                    assert prev is not None
                    full_raw = prev["raw_text"] + crec["raw_text"]
                    parsed = parse_inkling_raw_output(full_raw)
                    prev["raw_text"] = full_raw
                    prev["answer"] = parsed["content"]
                    prev["reasoning_content"] = parsed["reasoning_content"]
                    prev["gen_tokens"] = int(prev["gen_tokens"]) + int(crec["gen_tokens"])
                    prev["truncated"] = bool(crec["truncated"])
                    prev["finish_reason"] = "length" if crec["truncated"] else "stop"
                    prev["tail_extended"] = True
                    prev["tail_rounds_used"] = tail_round
                    prev["batch_seconds"] = round(
                        float(prev.get("batch_seconds", 0.0)) + float(crec.get("batch_seconds", 0.0)),
                        3,
                    )

    return [o for o in outputs if o is not None]


# ---------------------------------------------------------------------------
# Stage 0: Prepare KernelBench, Holdout Manifest (with AST hashes), SFT v3 dataset
# ---------------------------------------------------------------------------

def _extract_code_blocks_any(text: str) -> list[str]:
    return re.findall(r"(?ms)^```(?:python|py)?[ \t]*\n(.*?)^```[ \t]*(?:\n|\Z)", text or "")


def stage0_prepare() -> None:
    log("=== STAGE 0: PREPARE ===")
    ensure_merged_stage(MERGED_GRPO_V3)

    rev = ensure_kernelbench_checkout(KB_DIR, KERNELBENCH_SHA)
    log(f"KernelBench pinned at {rev}")

    # Regenerate holdout_40_manifest.json with ast_sha256 + uses_tensor_cores
    run_cmd(
        [
            sys.executable,
            str(RECIPE_DIR / "eval_kernelbench.py"),
            "--repo-dir",
            str(KB_DIR),
            "--write-manifest",
            str(HOLDOUT_MANIFEST),
        ]
    )
    manifest = _load_holdout_manifest()
    holdout_ids = {row["task_id"] for row in manifest}
    holdout_shas = {row["sha256"] for row in manifest if row.get("sha256")}
    holdout_asts = {row["ast_sha256"] for row in manifest if row.get("ast_sha256")}
    assert len(holdout_ids) == 40 and len(holdout_asts) == 40, (
        f"Expected 40 holdout tasks & AST hashes, got ids={len(holdout_ids)}, asts={len(holdout_asts)}"
    )

    # Clean SFT v3 dataset: drop legacy propose_patch / >4-msg rows & <mm:think> leaks,
    # check zero holdout leakage, attach reasoning_effort='low'
    raw_lines = [line for line in SFT_RAW_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept_rows = []
    dropped_legacy = 0
    dropped_mm_think = 0
    dropped_leak = 0
    turn_counts: dict[int, int] = {}

    for line in raw_lines:
        row = json.loads(line)
        msgs = row.get("messages") or []
        all_text = "\n".join(str(m.get("content", "")) for m in msgs)
        if len(msgs) > 4 or "propose_patch" in all_text:
            dropped_legacy += 1
            continue
        if "<mm:think>" in all_text or "</mm:think>" in all_text:
            dropped_mm_think += 1
            continue
        # Leakage check on first user prompt
        p0 = str(msgs[0].get("content", "")) if msgs else ""
        leaked = False
        for hid in holdout_ids:
            if hid in p0:
                leaked = True
                break
        if not leaked:
            for blk in _extract_code_blocks_any(p0):
                if hashlib.sha256(blk.encode("utf-8")).hexdigest() in holdout_shas:
                    leaked = True
                    break
                try:
                    blk_ast = ast_sha256(blk)
                except SyntaxError:
                    blk_ast = None
                if blk_ast and blk_ast in holdout_asts:
                    leaked = True
                    break
        if leaked:
            dropped_leak += 1
            continue
        clean_row = {"messages": msgs, "reasoning_effort": "low"}
        kept_rows.append(clean_row)
        turn_counts[len(msgs)] = turn_counts.get(len(msgs), 0) + 1

    with SFT_READY_PATH.open("w", encoding="utf-8") as f:
        for r in kept_rows:
            f.write(json.dumps(r) + "\n")

    audit = {
        "raw_rows": len(raw_lines),
        "kept_rows": len(kept_rows),
        "dropped_legacy_propose_patch": dropped_legacy,
        "dropped_mm_think": dropped_mm_think,
        "dropped_holdout_leakage": dropped_leak,
        "message_count_distribution": turn_counts,
        "holdout_manifest_count": len(manifest),
        "holdout_ast_hashes": len(holdout_asts),
    }
    (DATASETS_DIR / "sft_v3_ready_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    log(f"Prepared SFT v3 dataset: {json.dumps(audit)}")
    assert len(kept_rows) >= 350, f"Unexpectedly low SFT row count: {len(kept_rows)}"


# ---------------------------------------------------------------------------
# Multi-Turn Profiler-Guided Holdout Evaluation (HF In-Process)
# ---------------------------------------------------------------------------

def run_holdout_eval(
    model_path: str | Path,
    eval_name: str,
    *,
    turns: int = 3,
    max_new_tokens: int = 4096,
    optimize_threshold: float = 1.3,
    enable_ncu: bool = True,
    enable_nsys: bool = False,
    batch_size: int = 40,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    out_dir = EVALS_DIR / eval_name
    report_path = out_dir / "report.json"
    if report_path.exists():
        log(f"Eval report already exists at {report_path}; loading cached summary.")
        return json.loads(report_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_stratified_tasks(KB_DIR)
    histories = {t.task_id: initial_prompt(t) for t in tasks}
    scores: dict[str, dict[str, Any]] = {
        t.task_id: {
            "task_id": t.task_id,
            "level": t.level,
            "compile_ok": False,
            "correct_ok": False,
            "best_speedup": None,
            "best_turn": None,
            "solved_turn": None,
            "best_verdict": None,
            "best_code": "",
            "turns_used": 0,
            "rolled_back": False,
            "improved_speedup": False,
            "truncated_turns": 0,
            "perturbation_failures": 0,
            "turn_speedups": [],
        }
        for t in tasks
    }
    rounds = []
    attempts_path = out_dir / "attempts.jsonl"
    triton_cache = str(out_dir / "triton-cache")

    # Load any already-completed turns from attempts.jsonl so crashes/restarts never redo finished turns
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

    def _apply_turn_result(
        task: KernelBenchTask,
        turn: int,
        code: str | None,
        truncated: bool,
        gate: GateResult | None,
        raw_fallback: str = "",
    ) -> None:
        history = histories[task.task_id]
        del history[1:]
        score = scores[task.task_id]
        score["turns_used"] = turn
        if truncated:
            score["truncated_turns"] += 1
        if code and gate is not None:
            history.append({"role": "assistant", "content": "```python\n" + code.rstrip() + "\n```"})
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
                    score["best_code"] = code
                elif cand_sp > (prev_best or 0.0):
                    score["best_speedup"] = cand_sp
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
                    optimize_threshold=optimize_threshold,
                    best_passing_speedup=score.get("best_speedup") if score["correct_ok"] else None,
                )
            )
        else:
            history.append({"role": "assistant", "content": raw_fallback[:2000]})
            if score["correct_ok"]:
                score["rolled_back"] = True
            history.append({"role": "user", "content": "Return one complete Python block defining ModelNew."})

    log(f"=== EVAL: {eval_name} ({model_path}) | {len(tasks)} tasks, {turns} turns, NCU={enable_ncu} ===")

    # First replay any complete turns from attempts.jsonl and rewrite attempts.jsonl with only complete turns
    completed_records: list[dict[str, Any]] = []
    start_turn = 1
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
            for task in active:
                rec = turn_map[task.task_id]
                completed_records.append(rec)
                code = rec.get("candidate_code")
                trunc = bool(rec.get("truncated"))
                if trunc:
                    n_trunc += 1
                gate_dict = rec.get("gate") or {}
                gate_obj = _gate_from_dict(gate_dict) if (code and "gate2_compile_ok" in gate_dict) else None
                _apply_turn_result(task, turn, code, trunc, gate_obj)
            metrics = aggregate_kernelbench_metrics(list(scores.values()))
            rounds.append(
                {
                    "turn": turn,
                    "requests": len(active),
                    "truncated_requests": n_trunc,
                    "resumed_from_attempts": True,
                    "metrics": metrics,
                }
            )
            log(f"[{eval_name}] Resumed completed Turn {turn}/{turns}: {json.dumps(metrics)} (truncated={n_trunc}/{len(active)})")
            start_turn = turn + 1
        else:
            break

    with attempts_path.open("w", encoding="utf-8") as attempts_f:
        for rec in completed_records:
            attempts_f.write(json.dumps(rec) + "\n")
        attempts_f.flush()

        for turn in range(start_turn, turns + 1):
            active = [
                t
                for t in tasks
                if (not scores[t.task_id]["correct_ok"])
                or ((scores[t.task_id].get("best_speedup") or 0.0) < optimize_threshold)
            ]
            if not active:
                log(f"[{eval_name}] All tasks solved >= {optimize_threshold}x before turn {turn}.")
                break
            t_start = time.monotonic()
            log(f"[{eval_name}] Turn {turn}/{turns}: generating for {len(active)} active tasks...")
            model, tok = load_hf_for_generation(model_path)
            try:
                gens = batched_hf_generate(
                    model,
                    tok,
                    [histories[t.task_id] for t in active],
                    max_new_tokens=max_new_tokens,
                    max_prompt_tokens=6144,
                    batch_size=batch_size,
                    do_sample=False,
                    reasoning_effort=reasoning_effort,
                )
            finally:
                del model, tok
                clear_cuda_memory()
            gen_seconds = time.monotonic() - t_start

            log(f"[{eval_name}] Turn {turn}/{turns}: verifying {len(active)} candidates on H200...")
            for task, gen in zip(active, gens, strict=True):
                code = extract_candidate(gen["answer"]) or extract_candidate(gen["raw_text"])
                if code:
                    gate = verify_kernelbench_candidate(
                        task,
                        code,
                        measure_performance=True,
                        enable_ncu=enable_ncu and (turn < turns),
                        ncu_if_speedup_below=optimize_threshold,
                        enable_nsys=enable_nsys and (turn < turns),
                        triton_cache_dir=triton_cache,
                    )
                    verdict = dataclasses.asdict(gate)
                    _apply_turn_result(task, turn, code, bool(gen["truncated"]), gate)
                else:
                    verdict = {"verdict": "no_complete_implementation"}
                    _apply_turn_result(
                        task,
                        turn,
                        None,
                        bool(gen["truncated"]),
                        None,
                        raw_fallback=(gen["answer"] or gen["raw_text"] or ""),
                    )

                attempts_f.write(
                    json.dumps(
                        {
                            "task_id": task.task_id,
                            "turn": turn,
                            "gen_tokens": gen["gen_tokens"],
                            "truncated": gen["truncated"],
                            "finish_reason": gen["finish_reason"],
                            "answer_chars": len(gen["answer"]),
                            "reasoning_chars": len(gen["reasoning_content"]),
                            "candidate_code": code,
                            "gate": verdict,
                        }
                    )
                    + "\n"
                )
                attempts_f.flush()

            metrics = aggregate_kernelbench_metrics(list(scores.values()))
            n_trunc = sum(1 for g in gens if g["truncated"])
            round_rec = {
                "turn": turn,
                "requests": len(active),
                "truncated_requests": n_trunc,
                "generation_seconds": round(gen_seconds, 1),
                "total_seconds": round(time.monotonic() - t_start, 1),
                "metrics": metrics,
            }
            rounds.append(round_rec)
            log(f"[{eval_name}] Turn {turn} metrics: {json.dumps(metrics)} (truncated={n_trunc}/{len(active)})")

    final_metrics = aggregate_kernelbench_metrics(list(scores.values()))
    conv_tasks = [s for s in scores.values() if "conv" in s["task_id"].lower()]
    conv_passed = sum(1 for s in conv_tasks if s["correct_ok"])
    report = {
        "eval_name": eval_name,
        "model_path": str(model_path),
        "oracle_id": ORACLE_ID,
        "allow_tf32": os.environ.get("INKLING_ALLOW_TF32", "1"),
        "kernelbench_revision": KERNELBENCH_SHA,
        "turns": turns,
        "max_new_tokens": max_new_tokens,
        "optimize_threshold": optimize_threshold,
        "enable_ncu": enable_ncu,
        "reasoning_effort": reasoning_effort,
        "final_metrics": final_metrics,
        "diagnostics": {
            "conv_total": len(conv_tasks),
            "conv_passed": conv_passed,
            "improved_speedup_tasks": sum(1 for s in scores.values() if s["improved_speedup"]),
            "rolled_back_tasks": sum(1 for s in scores.values() if s["rolled_back"]),
            "perturbation_failures_total": sum(s["perturbation_failures"] for s in scores.values()),
            "truncated_turns_total": sum(s["truncated_turns"] for s in scores.values()),
        },
        "rounds": rounds,
        "tasks": list(scores.values()),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"[{eval_name}] FINAL: {json.dumps(final_metrics)} | diag={json.dumps(report['diagnostics'])}")
    upload_folder_to_hf(out_dir, f"evals/ft-inkling/{eval_name}")
    return report


# ---------------------------------------------------------------------------
# Stage 2: SFT v3 Training + Merge + Smoke Eval
# ---------------------------------------------------------------------------

def stage2_sft_v3(*, batch_size: int = 40) -> dict[str, Any]:
    log("=== STAGE 2: SFT V3 STRICT TRAINING ===")
    done_marker = SFT_CKPT_DIR / ".training_complete"
    if not done_marker.exists() and not (SFT_CKPT_DIR / "adapter_config.json").exists():
        ensure_merged_stage(MERGED_GRPO_V3)
        run_cmd(
            [
                "halo",
                "launch",
                "sft",
                str(RECIPE_DIR / "inkling2_mini_sft_v3_strict_h200.yaml"),
                "--nproc",
                "1",
            ],
            cwd=REPO_DIR,
            env={
                "PYTHONPATH": str(REPO_DIR),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        )
        done_marker.write_text("ok\n", encoding="utf-8")
    else:
        log(f"SFT v3 training already complete in {SFT_CKPT_DIR}; skipping training.")

    sft_ad = latest_checkpoint(SFT_CKPT_DIR)
    log(f"Latest SFT v3 LoRA checkpoint: {sft_ad}")
    upload_folder_to_hf(sft_ad, f"checkpoints/inkling2-mini-cuda-sft-v3-strict/{sft_ad.name}")

    ensure_merged_stage(MERGED_SFT_V3)
    return run_holdout_eval(MERGED_SFT_V3, "eval_sft_v3_strict", batch_size=batch_size)


# ---------------------------------------------------------------------------
# Stage 3: Multi-Turn GRPO v4 Dataset Construction (3a + 3b + 3c)
# ---------------------------------------------------------------------------

def _load_all_kb_tasks(repo_dir: Path, levels: tuple[int, ...] = (1, 2)) -> list[KernelBenchTask]:
    tasks: list[KernelBenchTask] = []
    for level in levels:
        level_dir = repo_dir / "KernelBench" / f"level{level}"
        if not level_dir.exists():
            raise FileNotFoundError(f"KernelBench level directory not found: {level_dir}")
        for p in sorted(level_dir.glob("*.py")):
            prefix = p.name.split("_", 1)[0]
            if not prefix.isdigit():
                continue
            src = p.read_text(encoding="utf-8")
            sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
            tasks.append(
                KernelBenchTask(
                    task_id=f"L{level}_{p.stem}",
                    level=level,
                    problem_num=int(prefix),
                    file_path=str(p.relative_to(repo_dir)),
                    sha256=sha,
                    source_code=src,
                )
            )
    return tasks


def select_training_tasks(limit: int = 48) -> list[KernelBenchTask]:
    """Select non-holdout L1+L2 training tasks (prioritizing Conv & GEMM/L2 fusion), strictly disjoint
    from holdout_40_manifest.json by task_id, sha256, and ast_sha256."""
    manifest = _load_holdout_manifest()
    holdout_ids = {r["task_id"] for r in manifest}
    holdout_shas = {r["sha256"] for r in manifest if r.get("sha256")}
    holdout_asts = {r["ast_sha256"] for r in manifest if r.get("ast_sha256")}

    all_tasks = _load_all_kb_tasks(KB_DIR, levels=(1, 2))
    eligible: list[KernelBenchTask] = []
    for t in all_tasks:
        if t.task_id in holdout_ids:
            continue
        if hashlib.sha256(t.source_code.encode("utf-8")).hexdigest() in holdout_shas:
            continue
        if ast_sha256(t.source_code) in holdout_asts:
            continue
        eligible.append(t)

    conv_tasks = [t for t in eligible if "conv" in t.task_id.lower()]
    gemm_l2_tasks = [
        t
        for t in eligible
        if t not in conv_tasks
        and (
            t.level == 2
            or any(k in t.task_id.lower() for k in ("matmul", "gemm", "bmm", "linear", "norm", "softmax", "pool"))
        )
    ]
    other_tasks = [t for t in eligible if t not in conv_tasks and t not in gemm_l2_tasks]

    rng = random.Random(42)
    rng.shuffle(conv_tasks)
    rng.shuffle(gemm_l2_tasks)
    rng.shuffle(other_tasks)

    # Aim for ~20 Conv + ~20 GEMM/L2 + ~8 other = 48 diverse tasks
    selected = conv_tasks[:20] + gemm_l2_tasks[:20] + other_tasks[:8]
    if len(selected) < limit:
        remaining = [t for t in eligible if t not in selected]
        rng.shuffle(remaining)
        selected.extend(remaining[: limit - len(selected)])
    selected = selected[:limit]
    log(
        f"Selected {len(selected)} non-holdout training tasks "
        f"(conv={sum('conv' in t.task_id.lower() for t in selected)}, "
        f"L1={sum(t.level == 1 for t in selected)}, L2={sum(t.level == 2 for t in selected)})"
    )
    return selected


def _make_completion_msg(gen: dict[str, Any]) -> list[dict[str, Any]]:
    msg: dict[str, Any] = {"role": "assistant", "content": gen["answer"]}
    if gen["reasoning_content"]:
        msg["reasoning_content"] = gen["reasoning_content"]
    return [msg]


def stage3_build_grpo_v4_dataset(
    *,
    num_t1_tasks: int = 40,
    num_t2_opt_cap: int = 18,
    num_t2_repair_cap: int = 12,
    samples_per_group: int = 4,
    batch_size: int = 40,
) -> dict[str, Any]:
    log("=== STAGE 3: MULTI-TURN GRPO V4 DATASET BUILD ===")
    ds_out_dir = DATASETS_DIR / "inkling_cuda_offline_grpo_strict_v4_ds"
    jsonl_out = DATASETS_DIR / "inkling_cuda_offline_grpo_strict_v4.jsonl"
    stats_out = DATASETS_DIR / "inkling_cuda_offline_grpo_strict_v4_stats.json"

    if ds_out_dir.exists() and jsonl_out.exists() and stats_out.exists():
        log(f"GRPO v4 dataset already exists at {ds_out_dir}; skipping build.")
        return json.loads(stats_out.read_text(encoding="utf-8"))

    ensure_merged_stage(MERGED_GRPO_V3)

    # --- 3a: Rescore Tri-Arch offline GRPO groups under current H200 strict oracle ---
    part_a_dir = DATASETS_DIR / "score_cache_v4"
    part_a_path = part_a_dir / "rescored_grpo.jsonl"
    if not part_a_path.exists():
        log("--- Stage 3a: Rescoring Tri-Arch offline GRPO groups ---")
        run_cmd(
            [
                sys.executable,
                str(RECIPE_DIR / "score_rollouts.py"),
                "--groups",
                str(TRIARCH_RAW_PATH),
                "--holdout-manifest",
                str(HOLDOUT_MANIFEST),
                "--output",
                str(part_a_dir),
                "--oracle-id",
                ORACLE_ID,
                "--min-reward-spread",
                "0.05",
            ]
        )
    part_a_rows = [json.loads(l) for l in part_a_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    clean_part_a = []
    for r in part_a_rows:
        r.setdefault("source", "triarch_rescored")
        r.setdefault("turn", 1)
        r["reasoning_effort"] = "low"
        # Drop any legacy <mm:think> completions if present
        raw_blob = json.dumps(r.get("completions") or [])
        if "<mm:think>" in raw_blob or "</mm:think>" in raw_blob:
            continue
        clean_part_a.append(r)
    part_a_rows = clean_part_a
    log(f"Stage 3a kept {len(part_a_rows)} non-degenerate Tri-Arch groups.")

    # --- 3b: Fresh Turn-1 rollouts from SFT v3 (verified ONCE with NCU for <1.3x) ---
    part_b_path = DATASETS_DIR / "grpo_v4_part_b_turn1.jsonl"
    t1_cache_path = DATASETS_DIR / "grpo_v4_turn1_scored_cache.jsonl"
    t1_gens_path = DATASETS_DIR / "grpo_v4_t1_gens.jsonl"
    train_tasks = select_training_tasks(limit=num_t1_tasks)
    task_by_id = {t.task_id: t for t in train_tasks}

    if not (part_b_path.exists() and t1_cache_path.exists()):
        expected_t1 = len(train_tasks) * samples_per_group
        if t1_gens_path.exists():
            gens = [json.loads(l) for l in t1_gens_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(gens) == expected_t1:
                log(f"--- Stage 3b: Loaded {len(gens)} cached Turn-1 generations from {t1_gens_path} ---")
            else:
                gens = None
        else:
            gens = None
        if gens is None:
            log(f"--- Stage 3b: Generating {len(train_tasks)} x {samples_per_group} Turn-1 rollouts from grpo-v3 ---")
            prompts_expanded = []
            for t in train_tasks:
                p = initial_prompt(t)
                for _ in range(samples_per_group):
                    prompts_expanded.append(p)

            model, tok = load_hf_for_generation(MERGED_GRPO_V3)
            try:
                gens = batched_hf_generate(
                    model,
                    tok,
                    prompts_expanded,
                    max_new_tokens=4096,
                    max_prompt_tokens=4096,
                    batch_size=batch_size,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    reasoning_effort="low",
                    seed=101,
                )
            finally:
                del model, tok
                clear_cuda_memory()
            with t1_gens_path.open("w", encoding="utf-8") as f:
                for g in gens:
                    f.write(json.dumps(g) + "\n")

        log("--- Stage 3b: Verifying Turn-1 rollouts ONCE (with NCU on passing < 1.3x) ---")
        triton_cache = str(DATASETS_DIR / "triton-cache-grpo-v4")
        t1_verify_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        part_b_rows = []
        t1_records = []
        for idx, t in enumerate(train_tasks):
            chunk = gens[idx * samples_per_group : (idx + 1) * samples_per_group]
            completions = []
            rewards = []
            attempts_info = []
            for k, gen in enumerate(chunk):
                code = extract_candidate(gen["answer"]) or extract_candidate(gen["raw_text"])
                completions.append(_make_completion_msg(gen))
                if code:
                    ckey = (t.task_id, hashlib.sha256(code.encode("utf-8")).hexdigest())
                    if ckey in t1_verify_cache:
                        rew, gate_dict = t1_verify_cache[ckey]
                    else:
                        gate = verify_kernelbench_candidate(
                            t,
                            code,
                            measure_performance=True,
                            enable_ncu=True,
                            ncu_if_speedup_below=1.3,
                            enable_nsys=False,
                            triton_cache_dir=triton_cache,
                        )
                        rew = _reward_from_gate(gate)
                        gate_dict = dataclasses.asdict(gate)
                        t1_verify_cache[ckey] = (rew, gate_dict)
                else:
                    rew = 0.0
                    gate_dict = {"verdict": "no_complete_implementation", "gate3_correct_ok": False}
                rewards.append(rew)
                attempts_info.append(
                    {
                        "sample_idx": k,
                        "code": code,
                        "reward": rew,
                        "truncated": gen["truncated"],
                        "gate": gate_dict,
                    }
                )
            t1_records.append({"task_id": t.task_id, "attempts": attempts_info})
            spread = max(rewards) - min(rewards)
            if spread >= 0.05:
                part_b_rows.append(
                    {
                        "task_id": t.task_id,
                        "source": "grpo_v3_turn1",
                        "turn": 1,
                        "reasoning_effort": "low",
                        "prompt": initial_prompt(t),
                        "completions": completions,
                        "rewards": rewards,
                    }
                )
            log(f"  [3b {idx+1}/{len(train_tasks)}] {t.task_id}: rewards={[round(r, 3) for r in rewards]} spread={spread:.3f}")

        with part_b_path.open("w", encoding="utf-8") as f:
            for r in part_b_rows:
                f.write(json.dumps(r) + "\n")
        with t1_cache_path.open("w", encoding="utf-8") as f:
            for r in t1_records:
                f.write(json.dumps(r) + "\n")
    else:
        part_b_rows = [json.loads(l) for l in part_b_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        t1_records = [json.loads(l) for l in t1_cache_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    log(f"Stage 3b kept {len(part_b_rows)}/{len(train_tasks)} non-degenerate Turn-1 groups.")

    # --- 3c: Multi-Turn Turn-2 Profiler-Guided Optimization & Failure-Repair Rollouts ---
    part_c_path = DATASETS_DIR / "grpo_v4_part_c_turn2.jsonl"
    if not part_c_path.exists():
        log("--- Stage 3c: Building Turn-2 Profiler-Guided Optimization & Repair Prompts ---")
        from kernel_verifier import GateResult

        def _gate_from_dict(d: dict[str, Any]) -> GateResult:
            valid = {f.name for f in dataclasses.fields(GateResult)}
            return GateResult(**{k: v for k, v in d.items() if k in valid})

        opt_seeds: list[dict[str, Any]] = []
        repair_seeds: list[dict[str, Any]] = []

        for rec in t1_records:
            tid = rec["task_id"]
            if tid not in task_by_id:
                continue
            task = task_by_id[tid]
            attempts = rec["attempts"]
            # Track A: slow-but-correct passing attempt (< 1.3x), preferring ones with NCU/profiler metrics
            slow_passes = [
                a
                for a in attempts
                if a["code"]
                and a["gate"].get("gate3_correct_ok")
                and (a["gate"].get("gate4_speedup") or 0.0) < 1.3
            ]
            if slow_passes:
                slow_passes.sort(
                    key=lambda a: (
                        bool((a["gate"].get("gate4_ncu_metrics") or {}).get("ncu_kernel_name")),
                        a["gate"].get("gate4_speedup") or 0.0,
                    ),
                    reverse=True,
                )
                chosen = slow_passes[0]
                gate_obj = _gate_from_dict(chosen["gate"])
                t2_prompt = initial_prompt(task) + [
                    {"role": "assistant", "content": "```python\n" + chosen["code"].rstrip() + "\n```"},
                    format_feedback(gate_obj, optimize_threshold=1.3),
                ]
                opt_seeds.append(
                    {
                        "task": task,
                        "track": "turn2_profiler_opt",
                        "turn1_reward": float(chosen["reward"]),
                        "turn1_speedup": chosen["gate"].get("gate4_speedup"),
                        "prompt": t2_prompt,
                    }
                )

            # Track B: failed Turn-1 attempt with extracted code (prioritize tasks with NO passing Turn-1)
            has_pass = any(a["gate"].get("gate3_correct_ok") for a in attempts)
            fails = [a for a in attempts if a["code"] and not a["gate"].get("gate3_correct_ok")]
            if fails:
                # Prefer compiled-but-wrong / perturbation-caught / near-miss failures over plain syntax errors
                fails.sort(
                    key=lambda a: (
                        bool(a["gate"].get("gate2_compile_ok")),
                        a["gate"].get("gate3_perturbation_ok") is False,
                        int(a["gate"].get("gate3_edge_cases_passed") or 0),
                    ),
                    reverse=True,
                )
                chosen_fail = fails[0]
                gate_obj = _gate_from_dict(chosen_fail["gate"])
                t2_prompt = initial_prompt(task) + [
                    {"role": "assistant", "content": "```python\n" + chosen_fail["code"].rstrip() + "\n```"},
                    format_feedback(gate_obj, optimize_threshold=1.3),
                ]
                repair_seeds.append(
                    {
                        "task": task,
                        "track": "turn2_repair",
                        "priority": 0 if not has_pass else 1,
                        "turn1_reward": float(chosen_fail["reward"]),
                        "turn1_speedup": None,
                        "prompt": t2_prompt,
                    }
                )

        repair_seeds.sort(key=lambda x: x["priority"])
        selected_t2 = opt_seeds[:num_t2_opt_cap] + repair_seeds[:num_t2_repair_cap]
        log(
            f"Selected {len(selected_t2)} Turn-2 seeds "
            f"(profiler_opt={min(len(opt_seeds), num_t2_opt_cap)}, "
            f"repair={min(len(repair_seeds), num_t2_repair_cap)})"
        )

        part_c_rows = []
        t2_gens_path = DATASETS_DIR / "grpo_v4_t2_gens.jsonl"
        if selected_t2:
            expected_t2 = len(selected_t2) * samples_per_group
            if t2_gens_path.exists():
                t2_gens = [json.loads(l) for l in t2_gens_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                if len(t2_gens) == expected_t2:
                    log(f"--- Stage 3c: Loaded {len(t2_gens)} cached Turn-2 generations from {t2_gens_path} ---")
                else:
                    t2_gens = None
            else:
                t2_gens = None
            if t2_gens is None:
                t2_prompts_expanded = []
                for s in selected_t2:
                    for _ in range(samples_per_group):
                        t2_prompts_expanded.append(s["prompt"])

                model, tok = load_hf_for_generation(MERGED_GRPO_V3)
                try:
                    t2_gens = batched_hf_generate(
                        model,
                        tok,
                        t2_prompts_expanded,
                        max_new_tokens=4096,
                        max_prompt_tokens=6144,
                        batch_size=batch_size,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.95,
                        reasoning_effort="low",
                        seed=202,
                    )
                finally:
                    del model, tok
                    clear_cuda_memory()
                with t2_gens_path.open("w", encoding="utf-8") as f:
                    for g in t2_gens:
                        f.write(json.dumps(g) + "\n")

            triton_cache = str(DATASETS_DIR / "triton-cache-grpo-v4")
            t2_verify_cache: dict[tuple[str, str], float] = {}
            for idx, seed_item in enumerate(selected_t2):
                task = seed_item["task"]
                chunk = t2_gens[idx * samples_per_group : (idx + 1) * samples_per_group]
                completions = []
                rewards = []
                for gen in chunk:
                    code = extract_candidate(gen["answer"]) or extract_candidate(gen["raw_text"])
                    completions.append(_make_completion_msg(gen))
                    if code:
                        ckey = (task.task_id, hashlib.sha256(code.encode("utf-8")).hexdigest())
                        if ckey in t2_verify_cache:
                            rew = t2_verify_cache[ckey]
                        else:
                            gate = verify_kernelbench_candidate(
                                task,
                                code,
                                measure_performance=True,
                                enable_ncu=False,
                                enable_nsys=False,
                                triton_cache_dir=triton_cache,
                            )
                            rew = _reward_from_gate(gate)
                            t2_verify_cache[ckey] = rew
                    else:
                        rew = 0.0
                    rewards.append(rew)
                spread = max(rewards) - min(rewards)
                t1_rew = seed_item["turn1_reward"]
                improved = max(rewards) > t1_rew + 0.02
                # Keep if strictly improved over Turn 1 with spread >= 0.05, OR for profiler_opt
                # if best matched Turn 1 while distinguishing bad/regressed edits (spread >= 0.15)
                keep = (spread >= 0.05 and improved) or (
                    seed_item["track"] == "turn2_profiler_opt" and spread >= 0.15 and max(rewards) >= t1_rew - 0.01
                )
                log(
                    f"  [3c {idx+1}/{len(selected_t2)}] {task.task_id} ({seed_item['track']}): "
                    f"t1={t1_rew:.3f} t2={[round(r, 3) for r in rewards]} spread={spread:.3f} keep={keep}"
                )
                if keep:
                    part_c_rows.append(
                        {
                            "task_id": task.task_id,
                            "source": seed_item["track"],
                            "turn": 2,
                            "reasoning_effort": "low",
                            "prompt": seed_item["prompt"],
                            "completions": completions,
                            "rewards": rewards,
                        }
                    )

        with part_c_path.open("w", encoding="utf-8") as f:
            for r in part_c_rows:
                f.write(json.dumps(r) + "\n")
    else:
        part_c_rows = [json.loads(l) for l in part_c_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    log(f"Stage 3c kept {len(part_c_rows)} multi-turn Turn-2 groups.")

    # --- Combine + Normalize Schema + Task-Grouped Train/Test Split ---
    combined = part_a_rows + part_b_rows + part_c_rows
    assert len(combined) >= 20, f"Too few combined GRPO v4 groups: {len(combined)}"

    # Uniform schema across all rows so HF Dataset/Arrow builds cleanly
    normalized = []
    for i, r in enumerate(combined):
        tid = str(r.get("task_id") or f"unknown_task_{i}")
        # Ensure every completion message dict has identical keys (role, content, reasoning_content)
        norm_comps = []
        for comp in r["completions"]:
            norm_msgs = []
            for m in comp:
                norm_msgs.append(
                    {
                        "role": str(m.get("role") or "assistant"),
                        "content": str(m.get("content") or ""),
                        "reasoning_content": str(m.get("reasoning_content") or ""),
                    }
                )
            norm_comps.append(norm_msgs)
        norm_prompt = [
            {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
            for m in r["prompt"]
        ]
        normalized.append(
            {
                "task_id": tid,
                "source": str(r.get("source", "unknown")),
                "turn": int(r.get("turn", 1)),
                "reasoning_effort": str(r.get("reasoning_effort", "low")),
                "prompt": norm_prompt,
                "completions": norm_comps,
                "rewards": [float(x) for x in r["rewards"]],
            }
        )

    # Final AST/ID holdout leakage verification on combined dataset
    manifest = _load_holdout_manifest()
    holdout_ids = {r["task_id"] for r in manifest}
    holdout_asts = {r["ast_sha256"] for r in manifest}
    for r in normalized:
        assert r["task_id"] not in holdout_ids, f"Holdout task_id leaked into GRPO v4: {r['task_id']}"
        p0 = r["prompt"][0]["content"]
        for blk in _extract_code_blocks_any(p0):
            try:
                blk_ast = ast_sha256(blk)
            except SyntaxError:
                blk_ast = None
            if blk_ast:
                assert blk_ast not in holdout_asts, f"Holdout AST leaked into GRPO v4: {r['task_id']}"

    with jsonl_out.open("w", encoding="utf-8") as f:
        for r in normalized:
            f.write(json.dumps(r) + "\n")

    # Task-grouped 95/5 split (minimum 4 eval tasks, zero task overlap across train/test)
    unique_tids = sorted({r["task_id"] for r in normalized})
    rng = random.Random(42)
    rng.shuffle(unique_tids)
    n_eval_tasks = max(4, int(round(0.05 * len(unique_tids))))
    eval_tids = set(unique_tids[:n_eval_tasks])
    train_rows = [r for r in normalized if r["task_id"] not in eval_tids]
    eval_rows = [r for r in normalized if r["task_id"] in eval_tids]
    assert train_rows and eval_rows, "Task-grouped split produced an empty split!"
    assert not ({r["task_id"] for r in train_rows} & {r["task_id"] for r in eval_rows})

    # Clean empty reasoning_content back out before saving? NO: Arrow requires uniform struct fields,
    # and Inkling-2-Mini chat_template checks `if message.reasoning_content` (empty string is falsy!).
    # Wait: let's verify in smoke test that empty reasoning_content renders cleanly!
    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "test": Dataset.from_list(eval_rows),
        }
    )
    if ds_out_dir.exists():
        shutil.rmtree(ds_out_dir)
    ds_dict.save_to_disk(str(ds_out_dir))

    source_counts: dict[str, int] = {}
    turn_counts: dict[int, int] = {}
    for r in normalized:
        source_counts[r["source"]] = source_counts.get(r["source"], 0) + 1
        turn_counts[r["turn"]] = turn_counts.get(r["turn"], 0) + 1
    stats = {
        "total_groups": len(normalized),
        "train_groups": len(train_rows),
        "eval_groups": len(eval_rows),
        "unique_tasks": len(unique_tids),
        "eval_tasks": len(eval_tids),
        "source_counts": source_counts,
        "turn_counts": turn_counts,
        "oracle_id": ORACLE_ID,
    }
    stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    log(f"Built GRPO v4 dataset: {json.dumps(stats)}")
    upload_file_to_hf(jsonl_out, "datasets/inkling_cuda_offline_grpo_strict_v4.jsonl")
    upload_file_to_hf(stats_out, "datasets/inkling_cuda_offline_grpo_strict_v4_stats.json")
    return stats


# ---------------------------------------------------------------------------
# Stage 4: GRPO v4 DAPO Training + Merge
# ---------------------------------------------------------------------------

def stage4_grpo_v4() -> None:
    log("=== STAGE 4: MULTI-TURN OFFLINE GRPO (DAPO) V4 TRAINING ===")
    done_marker = GRPO_CKPT_DIR / ".training_complete"
    if not done_marker.exists() and not (GRPO_CKPT_DIR / "adapter_config.json").exists():
        ensure_merged_stage(MERGED_GRPO_V3)
        run_cmd(
            [
                "halo",
                "launch",
                "grpo/offline",
                str(RECIPE_DIR / "inkling2_mini_grpo_v4_strict_h200.yaml"),
                "--nproc",
                "1",
            ],
            cwd=REPO_DIR,
            env={
                "PYTHONPATH": str(REPO_DIR),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        )
        done_marker.write_text("ok\n", encoding="utf-8")
    else:
        log(f"GRPO v4 training already complete in {GRPO_CKPT_DIR}; skipping training.")

    grpo_ad = latest_checkpoint(GRPO_CKPT_DIR)
    log(f"Latest GRPO v4 LoRA checkpoint: {grpo_ad}")
    upload_folder_to_hf(grpo_ad, f"checkpoints/inkling2-mini-cuda-grpo-v4-strict/{grpo_ad.name}")

    ensure_merged_stage(MERGED_GRPO_V4)


# ---------------------------------------------------------------------------
# Stage 5: Final Evals (grpo-v4-strict + Strict TF32=0 Audit + Base Model)
# ---------------------------------------------------------------------------

def run_strict_fp32_audit(eval_names: list[str]) -> dict[str, Any]:
    """Re-verify each model's best passing candidate under strict INKLING_ALLOW_TF32=0 (1e-4 everywhere)."""
    audit_path = EVALS_DIR / "strict_fp32_audit.json"
    if audit_path.exists():
        log(f"Strict FP32 audit already exists at {audit_path}; skipping.")
        return json.loads(audit_path.read_text(encoding="utf-8"))

    log("=== STRICT IEEE FP32 AUDIT (INKLING_ALLOW_TF32=0, 1e-4 EVERYWHERE) ===")
    tasks = {t.task_id: t for t in load_stratified_tasks(KB_DIR)}
    prev_tf32 = os.environ.get("INKLING_ALLOW_TF32")
    os.environ["INKLING_ALLOW_TF32"] = "0"
    results: dict[str, Any] = {}
    try:
        for name in eval_names:
            rp = EVALS_DIR / name / "report.json"
            if not rp.exists():
                continue
            rep = json.loads(rp.read_text(encoding="utf-8"))
            audited_tasks = []
            for t_row in rep["tasks"]:
                code = t_row.get("best_code") or ""
                if not code or not t_row.get("correct_ok"):
                    audited_tasks.append(
                        {
                            "task_id": t_row["task_id"],
                            "level": t_row["level"],
                            "compile_ok": bool(t_row.get("compile_ok")),
                            "correct_ok": False,
                            "best_speedup": None,
                            "verdict": "not_passing_in_tf32_eval",
                        }
                    )
                    continue
                gate = verify_kernelbench_candidate(
                    tasks[t_row["task_id"]],
                    code,
                    measure_performance=True,
                    enable_ncu=False,
                    enable_nsys=False,
                    triton_cache_dir=str(EVALS_DIR / "triton-cache-strict-fp32"),
                )
                audited_tasks.append(
                    {
                        "task_id": t_row["task_id"],
                        "level": t_row["level"],
                        "compile_ok": gate.gate2_compile_ok,
                        "correct_ok": gate.gate3_correct_ok,
                        "best_speedup": gate.gate4_speedup if gate.gate3_correct_ok else None,
                        "max_abs_err": gate.gate3_max_abs_err,
                        "perturbation_ok": getattr(gate, "gate3_perturbation_ok", True),
                        "verdict": gate.verdict,
                    }
                )
            metrics = aggregate_kernelbench_metrics(audited_tasks)
            results[name] = {"metrics": metrics, "tasks": audited_tasks}
            log(f"  [Strict FP32 Audit] {name}: {json.dumps(metrics)}")
    finally:
        if prev_tf32 is None:
            os.environ.pop("INKLING_ALLOW_TF32", None)
        else:
            os.environ["INKLING_ALLOW_TF32"] = prev_tf32

    payload = {"allow_tf32": "0", "tolerance": 1e-4, "models": results}
    audit_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    upload_file_to_hf(audit_path, "evals/ft-inkling/strict_fp32_audit.json")
    return payload


def stage5_final_evals(*, batch_size: int = 40) -> None:
    log("=== STAGE 5: FINAL EVALS & STRICT FP32 AUDIT ===")
    ensure_merged_stage(MERGED_GRPO_V4)
    rep_v4 = run_holdout_eval(MERGED_GRPO_V4, "eval_grpo_v4_strict", batch_size=batch_size)

    # Free /dev/shm before loading base model
    if MERGED_GRPO_V4.exists():
        log(f"Freeing /dev/shm: removing {MERGED_GRPO_V4} ...")
        shutil.rmtree(MERGED_GRPO_V4)
        log_disk_usage("after_rm_grpo_v4")

    rep_base = run_holdout_eval(BASE_MODEL_ID, "eval_base_strict", batch_size=batch_size)

    audit = run_strict_fp32_audit(
        ["eval_base_strict", "eval_grpo_v3_strict", "eval_sft_v3_strict", "eval_grpo_v4_strict"]
    )

    summary = {"oracle_id": ORACLE_ID, "models": {}, "strict_fp32_audit": {}}
    for name in ("eval_base_strict", "eval_grpo_v3_strict", "eval_sft_v3_strict", "eval_grpo_v4_strict"):
        rp = EVALS_DIR / name / "report.json"
        if rp.exists():
            r = json.loads(rp.read_text(encoding="utf-8"))
            summary["models"][name] = {
                "final_metrics": r.get("final_metrics"),
                "diagnostics": r.get("diagnostics"),
                "turn1_metrics": r["rounds"][0]["metrics"] if r.get("rounds") else None,
            }
        if name in audit.get("models", {}):
            summary["strict_fp32_audit"][name] = audit["models"][name]["metrics"]

    comp_path = EVALS_DIR / "final_comparison_report.json"
    comp_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    upload_file_to_hf(comp_path, "evals/ft-inkling/final_comparison_report.json")
    log("=== PIPELINE COMPLETE ===")
    log(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages",
        default="0,1,2,3,4,5",
        help="Comma-separated stages to execute (0..5)",
    )
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--t1-tasks", type=int, default=40)
    args = parser.parse_args()

    os.environ.setdefault("INKLING_ALLOW_TF32", "1")
    stages = [int(x.strip()) for x in args.stages.split(",") if x.strip()]
    log(
        f"Starting strict-oracle multi-turn RLVR pipeline | stages={stages} | "
        f"batch_size={args.batch_size} | INKLING_ALLOW_TF32={os.environ['INKLING_ALLOW_TF32']}"
    )
    log_disk_usage("startup")

    if 0 in stages:
        stage0_prepare()
    if 1 in stages:
        ensure_merged_stage(MERGED_GRPO_V3)
        run_holdout_eval(MERGED_GRPO_V3, "eval_grpo_v3_strict", batch_size=args.batch_size)
    if 2 in stages:
        stage2_sft_v3(batch_size=args.batch_size)
    if 3 in stages:
        stage3_build_grpo_v4_dataset(num_t1_tasks=args.t1_tasks, batch_size=args.batch_size)
    if 4 in stages:
        stage4_grpo_v4()
    if 5 in stages:
        stage5_final_evals(batch_size=args.batch_size)


if __name__ == "__main__":
    main()
