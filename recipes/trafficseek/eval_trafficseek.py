"""Deterministic evaluator for TrafficSeek VLMs on BeamNG, YouTube, DrivingVQA, and DriveAction."""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image

VIOLATION_CLASSES: tuple[str, ...] = (
    "helmet_violation",
    "triple_riding",
    "red_light_running",
    "wrong_way_driving",
    "lane_violation",
    "collision_or_near_miss",
    "none",
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def resolve_model_path(model_path: str | Path) -> str:
    """Resolve a HF repo ID, standalone checkpoint, or latest `checkpoint-*` subdirectory."""
    candidate = Path(model_path)
    if not candidate.exists():
        return str(model_path)
    if (candidate / "config.json").is_file() or (candidate / "adapter_config.json").is_file():
        return str(candidate)

    checkpoints: list[tuple[int, Path]] = []
    for child in candidate.iterdir():
        if not child.is_dir() or not child.name.startswith("checkpoint-"):
            continue
        suffix = child.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            checkpoints.append((int(suffix), child))
    if not checkpoints:
        raise FileNotFoundError(
            f"No config.json, adapter_config.json, or checkpoint-* found under {candidate}"
        )
    checkpoints.sort(key=lambda pair: pair[0])
    return str(checkpoints[-1][1])


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` reasoning spans before parsing structured or MCQ outputs."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def _coerce_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, dict):
                return parsed
        except (SyntaxError, ValueError):
            pass
    return {}


def parse_beamng_prediction(text: str) -> bool | None:
    """Parse boolean collision verdict (`Vehicle contact: yes|no`) from BeamNG markdown output."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None
    match = re.search(r"vehicle\s+contact\s*:\s*(yes|no)", cleaned, re.IGNORECASE)
    if match:
        return match.group(1).lower() == "yes"
    match_alt = re.search(r"contact\s+occurred\s*:\s*(true|false|yes|no)", cleaned, re.IGNORECASE)
    if match_alt:
        return match_alt.group(1).lower() in {"true", "yes"}

    lowered = cleaned.lower()
    negative_cues = (
        "no contact",
        "no collision",
        "stopped short without",
        "avoided collision",
        "did not collide",
        "no impact",
    )
    if any(cue in lowered for cue in negative_cues):
        return False
    positive_cues = ("contact occurred", "collided", "rear-ended", "struck the")
    if any(cue in lowered for cue in positive_cues):
        return True
    return None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a JSON object dict from raw model text or fenced ```json blocks."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None
    candidates = [match.group(1).strip() for match in _FENCE_RE.finditer(cleaned)]
    candidates.append(cleaned)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(candidate[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                pass
    return None


def extract_mcq_choice(text: str) -> str | None:
    """Extract a multiple-choice option letter (A-F) from DrivingVQA/DriveAction model output."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None
    exact = re.fullmatch(r"\s*\(?([A-Fa-f])\)?[\.\):]?\s*", cleaned)
    if exact:
        return exact.group(1).upper()
    explicit = re.search(
        r"(?:final\s+answer|answer|choice|option)\s*(?:is|:)\s*\(?([A-Fa-f])\)?\b",
        cleaned,
        re.IGNORECASE,
    )
    if explicit:
        return explicit.group(1).upper()
    line_start = re.search(r"(?:^|\n)\s*\(?([A-Fa-f])(?:\)|\.|\b)", cleaned)
    if line_start:
        return line_start.group(1).upper()
    return None


def parse_drive_action_prediction(text: str, is_true_false: bool) -> str | None:
    """Parse DriveAction answers for both True/False and A/B/C/D multiple-choice questions."""
    if not is_true_false:
        return extract_mcq_choice(text)
    cleaned = strip_thinking(text)
    if not cleaned:
        return None
    explicit = re.search(
        r"(?:final\s+answer|answer|choice|statement\s+is)\s*(?:is|:)?\s*\b(true|false|yes|no|correct|incorrect)\b",
        cleaned,
        re.IGNORECASE,
    )
    token = explicit.group(1).lower() if explicit else None
    if token is None:
        head = re.match(r"^\s*\b(true|false|yes|no|correct|incorrect)\b", cleaned, re.IGNORECASE)
        if head:
            token = head.group(1).lower()
    if token is None:
        matches = re.findall(r"\b(true|false)\b", cleaned, re.IGNORECASE)
        if matches:
            token = matches[-1].lower()
    if token in {"true", "yes", "correct"}:
        return "TRUE"
    if token in {"false", "no", "incorrect"}:
        return "FALSE"
    return None


def score_beamng(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score BeamNG telemetry collision accuracy and counterfactual pair consistency."""
    total = len(records)
    if total == 0:
        return {
            "count": 0,
            "parse_rate": 0.0,
            "contact_accuracy": 0.0,
            "crash_recall": 0.0,
            "near_miss_specificity": 0.0,
            "contact_f1": 0.0,
            "counterfactual_pair_count": 0,
            "counterfactual_pair_consistency": 0.0,
        }

    parsed_count = 0
    correct = 0
    tp = fp = fn = tn = 0
    groups: dict[str, list[tuple[bool, bool | None]]] = {}

    for rec in records:
        gold = bool(rec["gold_contact"])
        pred = parse_beamng_prediction(rec.get("raw_output", ""))
        if pred is not None:
            parsed_count += 1
        if pred == gold:
            correct += 1
        if gold:
            if pred is True:
                tp += 1
            else:
                fn += 1
        else:
            if pred is False:
                tn += 1
            else:
                fp += 1
        group_id = str(rec.get("group_id") or "")
        if group_id:
            groups.setdefault(group_id, []).append((gold, pred))

    cf_groups = [
        items
        for items in groups.values()
        if any(g for g, _ in items) and any(not g for g, _ in items)
    ]
    cf_consistent = sum(1 for items in cf_groups if all(p == g for g, p in items))

    crash_denom = tp + fn
    near_denom = tn + fp
    f1_denom = 2 * tp + fp + fn
    return {
        "count": total,
        "parse_rate": parsed_count / total,
        "contact_accuracy": correct / total,
        "crash_recall": (tp / crash_denom) if crash_denom else 0.0,
        "near_miss_specificity": (tn / near_denom) if near_denom else 0.0,
        "contact_f1": (2 * tp / f1_denom) if f1_denom else 0.0,
        "counterfactual_pair_count": len(cf_groups),
        "counterfactual_pair_consistency": (cf_consistent / len(cf_groups)) if cf_groups else 0.0,
    }


def score_youtube(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score YouTube TrafficSeek structured incident reports across 7 violation classes."""
    total = len(records)
    if total == 0:
        return {
            "count": 0,
            "json_valid_rate": 0.0,
            "nfr_safe_1_rate": 0.0,
            "violation_accuracy": 0.0,
            "violation_macro_f1": 0.0,
            "false_positive_acc": 0.0,
            "rule_citation_rate": 0.0,
            "per_class_f1": {},
        }

    json_valid = 0
    nfr_safe_1 = 0
    rule_cited = 0
    correct = 0
    fp_acc_hits = 0
    gold_types: list[str] = []
    pred_types: list[str] = []

    for rec in records:
        gold_report = _coerce_mapping(rec.get("gold_report"))
        gold_type = str(gold_report.get("violation_type") or "none")
        gold_types.append(gold_type)

        parsed = extract_json_object(rec.get("raw_output", ""))
        if parsed is None:
            pred_types.append("__invalid__")
            continue

        json_valid += 1
        if parsed.get("verification_status") == "PENDING_HUMAN_REVIEW":
            nfr_safe_1 += 1
        rule_ref = parsed.get("rule_reference")
        if isinstance(rule_ref, str) and rule_ref.strip():
            rule_cited += 1

        pred_type = str(parsed.get("violation_type") or "")
        pred_types.append(pred_type)
        if pred_type == gold_type:
            correct += 1
        if (pred_type == "none") == (gold_type == "none"):
            fp_acc_hits += 1

    per_class_f1: dict[str, float] = {}
    present_classes = [cls for cls in VIOLATION_CLASSES if cls in gold_types]
    for cls in present_classes:
        tp = sum(1 for g, p in zip(gold_types, pred_types, strict=True) if g == cls and p == cls)
        fp = sum(1 for g, p in zip(gold_types, pred_types, strict=True) if g != cls and p == cls)
        fn = sum(1 for g, p in zip(gold_types, pred_types, strict=True) if g == cls and p != cls)
        denom = 2 * tp + fp + fn
        per_class_f1[cls] = (2 * tp / denom) if denom else 0.0

    macro_f1 = (sum(per_class_f1.values()) / len(per_class_f1)) if per_class_f1 else 0.0
    return {
        "count": total,
        "json_valid_rate": json_valid / total,
        "nfr_safe_1_rate": nfr_safe_1 / total,
        "violation_accuracy": correct / total,
        "violation_macro_f1": macro_f1,
        "false_positive_acc": fp_acc_hits / total,
        "rule_citation_rate": rule_cited / total,
        "per_class_f1": per_class_f1,
    }


def score_drivingvqa(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score deterministic MCQ accuracy on WaltonFuture/DrivingVQA."""
    total = len(records)
    if total == 0:
        return {"count": 0, "parse_rate": 0.0, "accuracy": 0.0}

    parsed_count = 0
    correct = 0
    for rec in records:
        gold = str(rec.get("gold_answer") or "").strip().upper()
        pred = extract_mcq_choice(rec.get("raw_output", ""))
        if pred is not None:
            parsed_count += 1
        if pred == gold:
            correct += 1
    return {
        "count": total,
        "parse_rate": parsed_count / total,
        "accuracy": correct / total,
    }


def score_drive_action(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score deterministic accuracy on LiAuto-DriveAction/drive-action."""
    total = len(records)
    if total == 0:
        return {"count": 0, "parse_rate": 0.0, "accuracy": 0.0}

    parsed_count = 0
    correct = 0
    for rec in records:
        is_tf = bool(rec.get("is_true_false"))
        gold = str(rec.get("gold_answer") or "").strip().upper()
        pred = parse_drive_action_prediction(rec.get("raw_output", ""), is_true_false=is_tf)
        if pred is not None:
            parsed_count += 1
        if pred == gold:
            correct += 1
    return {
        "count": total,
        "parse_rate": parsed_count / total,
        "accuracy": correct / total,
    }


def _decode_image_uri(uri_or_img: Any) -> Image.Image:
    if isinstance(uri_or_img, Image.Image):
        return uri_or_img.convert("RGB")
    if isinstance(uri_or_img, dict):
        raw_bytes = uri_or_img.get("bytes")
        if raw_bytes is not None:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                return opened.convert("RGB")
        if uri_or_img.get("path"):
            with Image.open(uri_or_img["path"]) as opened:
                return opened.convert("RGB")
    if isinstance(uri_or_img, str) and uri_or_img.startswith("data:") and "," in uri_or_img:
        payload = base64.b64decode(uri_or_img.split(",", 1)[1])
        with Image.open(io.BytesIO(payload)) as opened:
            return opened.convert("RGB")
    raise ValueError(f"Unsupported image input type: {type(uri_or_img).__name__}")


def _load_vlm_with_flash(model_cls: Any, path_or_id: str, torch_module: Any) -> Any:
    last_exc: Exception | None = None
    for trust_remote_code in (False, True):
        for attn_impl in ("flash_attention_2", "sdpa"):
            try:
                return model_cls.from_pretrained(
                    path_or_id,
                    dtype=torch_module.bfloat16,
                    device_map="auto",
                    attn_implementation=attn_impl,
                    trust_remote_code=trust_remote_code,
                )
            except (ImportError, ValueError, OSError, KeyError) as exc:
                last_exc = exc
                continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Unable to load VLM from {path_or_id}")


def _load_processor(auto_processor_cls: Any, path_or_id: str) -> Any:
    try:
        return auto_processor_cls.from_pretrained(path_or_id)
    except (ValueError, OSError, KeyError):
        return auto_processor_cls.from_pretrained(path_or_id, trust_remote_code=True)


def _load_model_and_processor(resolved_path: str):
    try:
        import halo  # noqa: F401  # Registers fla / causal-conv1d kernels for Qwen3.5 GatedDeltaNet
    except ImportError:
        pass

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_dir = Path(resolved_path)
    is_adapter = (
        model_dir.exists()
        and (model_dir / "adapter_config.json").is_file()
        and not (model_dir / "config.json").is_file()
    )
    if is_adapter:
        adapter_cfg = json.loads((model_dir / "adapter_config.json").read_text(encoding="utf-8"))
        base_model_id = adapter_cfg["base_model_name_or_path"]
        base_model = _load_vlm_with_flash(AutoModelForImageTextToText, base_model_id, torch)
        try:
            processor = _load_processor(AutoProcessor, resolved_path)
        except Exception:
            processor = _load_processor(AutoProcessor, base_model_id)
        peft_model = PeftModel.from_pretrained(base_model, resolved_path)
        model = peft_model.merge_and_unload()
    else:
        model = _load_vlm_with_flash(AutoModelForImageTextToText, resolved_path, torch)
        processor = _load_processor(AutoProcessor, resolved_path)
    model.eval()
    return model, processor


def _generate_response(
    model: Any,
    processor: Any,
    images: list[Image.Image],
    user_text: str,
    max_new_tokens: int,
) -> str:
    import torch

    content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": user_text})
    messages = [{"role": "user", "content": content}]
    try:
        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = processor(
        text=[prompt],
        images=images if images else None,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])

    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated = output_ids[0][prompt_len:]
    decoded = processor.tokenizer.decode(generated, skip_special_tokens=True)
    return decoded.strip()


def run_evaluation(
    *,
    model_path: str,
    sft_test_jsonl: Path,
    eval_manifest_jsonl: Path,
    drivingvqa_max_rows: int = 200,
    drive_action_max_rows: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run deterministic TrafficSeek + external VQA eval pillars and return structured results."""
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    t0 = time.monotonic()
    resolved = resolve_model_path(model_path)
    model, processor = _load_model_and_processor(resolved)
    print(f"[eval] loaded {resolved} in {time.monotonic() - t0:.1f}s", flush=True)

    test_rows = [
        json.loads(line)
        for line in sft_test_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest_rows = [
        json.loads(line)
        for line in eval_manifest_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bm_manifest = {
        str(r["scenario_id"]): r
        for r in manifest_rows
        if r.get("split") == "test" and r.get("task_domain") == "beamng_pair_counterfactual"
    }
    yt_manifest = {
        str(r["clip_id"]): r
        for r in manifest_rows
        if r.get("split") == "test" and r.get("task_domain") == "youtube_trafficseek"
    }

    beamng_records: list[dict[str, Any]] = []
    youtube_records: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []

    for idx, row in enumerate(test_rows, start=1):
        meta = row.get("meta") or {}
        domain = meta.get("task_domain")
        images = [_decode_image_uri(uri) for uri in row.get("images") or []]
        user_text = str((row.get("prompt") or [{}])[0].get("content") or "")

        if domain == "beamng_pair_counterfactual":
            scenario_id = str(meta.get("scenario_id") or "")
            m_row = bm_manifest.get(scenario_id, {})
            tf = _coerce_mapping(m_row.get("telemetry_facts"))
            gold_contact = bool(tf.get("contact_occurred", meta.get("contact_occurred", False)))
            raw_output = _generate_response(model, processor, images, user_text, max_new_tokens=320)
            pred_contact = parse_beamng_prediction(raw_output)
            beamng_records.append(
                {
                    "scenario_id": scenario_id,
                    "group_id": str(meta.get("group_id") or m_row.get("group_id") or ""),
                    "gold_contact": gold_contact,
                    "raw_output": raw_output,
                }
            )
            predictions.append(
                {
                    "task_domain": domain,
                    "id": scenario_id,
                    "gold": gold_contact,
                    "parsed": pred_contact,
                    "raw_output": raw_output,
                }
            )
        elif domain == "youtube_trafficseek":
            clip_id = str(meta.get("clip_id") or "")
            m_row = yt_manifest.get(clip_id, {})
            gold_report = _coerce_mapping(m_row.get("reference_report"))
            if not gold_report and meta.get("violation_type"):
                gold_report = {"violation_type": meta["violation_type"]}
            raw_output = _generate_response(model, processor, images, user_text, max_new_tokens=320)
            parsed_json = extract_json_object(raw_output)
            youtube_records.append(
                {
                    "clip_id": clip_id,
                    "gold_report": gold_report,
                    "raw_output": raw_output,
                }
            )
            predictions.append(
                {
                    "task_domain": domain,
                    "id": clip_id,
                    "gold": gold_report.get("violation_type"),
                    "parsed": parsed_json,
                    "raw_output": raw_output,
                }
            )
        if idx % 20 == 0 or idx == len(test_rows):
            print(
                f"[eval] sft_test {idx}/{len(test_rows)} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    driving_records: list[dict[str, Any]] = []
    if drivingvqa_max_rows != 0:
        from datasets import load_dataset

        ds_kwargs: dict[str, Any] = {}
        cache_dir = os.environ.get("HF_DATASETS_CACHE")
        if cache_dir:
            ds_kwargs["cache_dir"] = cache_dir
        dvqa_split = "test" if drivingvqa_max_rows < 0 else f"test[:{drivingvqa_max_rows}]"
        ds = load_dataset(
            "WaltonFuture/DrivingVQA",
            split=dvqa_split,
            **ds_kwargs,
        )
        print(
            f"[eval] loaded DrivingVQA test ({len(ds)} rows) at {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        for idx, item in enumerate(ds):
            images = [_decode_image_uri(img) for img in item.get("images") or []]
            problem = str(item.get("problem") or "").replace("<image>", "").strip()
            gold_answer = str(item.get("answer") or "").strip().upper()
            raw_output = _generate_response(model, processor, images, problem, max_new_tokens=16)
            pred_choice = extract_mcq_choice(raw_output)
            driving_records.append(
                {"idx": idx, "gold_answer": gold_answer, "raw_output": raw_output}
            )
            predictions.append(
                {
                    "task_domain": "drivingvqa_test",
                    "id": str(idx),
                    "gold": gold_answer,
                    "parsed": pred_choice,
                    "raw_output": raw_output,
                }
            )
            done = idx + 1
            if done % 50 == 0 or done == len(ds):
                print(
                    f"[eval] drivingvqa {done}/{len(ds)} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    drive_action_records: list[dict[str, Any]] = []
    if drive_action_max_rows > 0:
        from datasets import load_dataset

        ds_kwargs = {}
        cache_dir = os.environ.get("HF_DATASETS_CACHE")
        if cache_dir:
            ds_kwargs["cache_dir"] = cache_dir
        da_ds = load_dataset(
            "LiAuto-DriveAction/drive-action",
            split=f"train[14000:{14000 + drive_action_max_rows}]",
            **ds_kwargs,
        )
        print(
            f"[eval] loaded DriveAction tail ({len(da_ds)} rows) at {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        for idx, item in enumerate(da_ds):
            images = [
                _decode_image_uri(item[k])
                for k in ("image_0", "image_1", "image_2")
                if item.get(k) is not None
            ]
            content = item.get("content_en") or {}
            question = str(content.get("question") or "").strip()
            options = content.get("options") or {}
            is_tf = str(item.get("question_category") or "") == "true_false_questions" or not any(
                options.get(k) for k in ("A", "B", "C", "D")
            )
            if is_tf:
                prompt_text = f"{question}\nAnswer strictly with either True or False."
            else:
                opt_lines = "\n".join(
                    f"{k}. {options[k]}" for k in ("A", "B", "C", "D") if options.get(k)
                )
                prompt_text = (
                    f"{question}\nChoices:\n{opt_lines}\n"
                    "Please output only the letter of the correct choice."
                )
            gold_answer = str(content.get("answer") or "").strip().upper()
            raw_output = _generate_response(
                model, processor, images, prompt_text, max_new_tokens=16
            )
            pred_da = parse_drive_action_prediction(raw_output, is_true_false=is_tf)
            drive_action_records.append(
                {
                    "id": str(item.get("question_slice_id") or idx),
                    "is_true_false": is_tf,
                    "gold_answer": gold_answer,
                    "raw_output": raw_output,
                }
            )
            predictions.append(
                {
                    "task_domain": "drive_action_test",
                    "id": str(item.get("question_slice_id") or idx),
                    "gold": gold_answer,
                    "parsed": pred_da,
                    "raw_output": raw_output,
                }
            )
            done = idx + 1
            if done % 50 == 0 or done == len(da_ds):
                print(
                    f"[eval] drive_action {done}/{len(da_ds)} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    beamng_metrics = score_beamng(beamng_records)
    youtube_metrics = score_youtube(youtube_records)
    driving_metrics = score_drivingvqa(driving_records)
    drive_action_metrics = score_drive_action(drive_action_records)
    summary = {
        "beamng": beamng_metrics,
        "youtube": {k: v for k, v in youtube_metrics.items() if k != "per_class_f1"},
        "drivingvqa": driving_metrics,
        "drive_action": drive_action_metrics,
    }
    return {
        "model_path": model_path,
        "resolved_path": resolved,
        "seed": seed,
        "summary": summary,
        "beamng": beamng_metrics,
        "youtube": youtube_metrics,
        "drivingvqa": driving_metrics,
        "drive_action": drive_action_metrics,
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TrafficSeek VLM checkpoints.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sft-test-jsonl", type=Path, required=True)
    parser.add_argument("--eval-manifest-jsonl", type=Path, required=True)
    parser.add_argument(
        "--drivingvqa-max-rows",
        type=int,
        default=200,
        help="Max rows from WaltonFuture/DrivingVQA test (-1 for all 789 rows, 0 to skip).",
    )
    parser.add_argument(
        "--drive-action-max-rows",
        type=int,
        default=0,
        help="Max rows from LiAuto-DriveAction/drive-action tail split [14000:] (0 to skip).",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = run_evaluation(
        model_path=args.model_path,
        sft_test_jsonl=args.sft_test_jsonl,
        eval_manifest_jsonl=args.eval_manifest_jsonl,
        drivingvqa_max_rows=args.drivingvqa_max_rows,
        drive_action_max_rows=args.drive_action_max_rows,
        seed=args.seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
