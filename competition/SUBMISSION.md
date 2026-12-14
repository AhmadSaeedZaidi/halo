# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: none
- Team lead: @AhmadSaeedZaidi
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

A minimal, zero-regression 5-line optimization across two files speeds up both official `Qwen/Qwen3-4B-Instruct-2507` 1-GPU rows on `1x NVIDIA H200`: (1) enabled Hopper SM90 `(9, 0)` in `_MULTI_TENSOR_LAUNCH_CAPABILITIES` (`halo/optimizers/adamw_bf16.py`), collapsing hundreds of per-parameter Triton `AdamWBF16` launches per step into batched multi-tensor launches (up to 256 tensors per launch); and (2) wired single-device training in `halo/trainers/parallelism/mode_setup.py` to `_global_norm_clip(..., defer_to_optimizer=True)`, eliminating the standalone gradient-scaling pass and fusing clip scaling into `AdamWBF16`.

## Result

Official `compare.py run --repeats 3` on `1x NVIDIA H200` (base `b33183caa566`, HF Job `6b1b44f27e960a4a633585c3`, `verdict.pass = true`): primary **`qwen3-4b-offline-grpo-1gpu` `7.25` → `7.79` samples/s/GPU (`1.0752x`, `+7.52%`, 2/2 points outside noise)**; companion **`qwen3-4b-sft-1gpu` `1.0410x` (`+4.10%`, 5/9 points outside noise, peak `1.254x` at `seq 1k, batch 1`)**; zero VRAM increase across all 11 points. Full write-up: [Rolaficus/halo-optimizations-writeup](https://huggingface.co/spaces/Rolaficus/halo-optimizations-writeup).

| Reference Row | Point | Base | Head | Speedup | Peak VRAM (GiB) |
|---|---|---:|---:|---:|---:|
| `qwen3-4b-offline-grpo-1gpu` | `seq 6k, batch 1` | 4.60 samples/s | **5.23 samples/s** | **1.138x** | 31.5 → 31.5 |
| `qwen3-4b-offline-grpo-1gpu` | `seq 6k, batch 8` | 11.40 samples/s | **11.60 samples/s** | **1.016x** | 31.6 → 31.6 |
| `qwen3-4b-sft-1gpu` (companion) | `seq 1k, batch 1` | 6,854.1 tok/s | **8,594.8 tok/s** | **1.254x** | 31.5 → 31.5 |
| `qwen3-4b-sft-1gpu` (companion) | `seq 2k, batch 1` | 13,884.9 tok/s | **14,978.1 tok/s** | **1.079x** | 31.8 → 31.8 |
| `qwen3-4b-sft-1gpu` (companion) | `seq 4k, batch 1` | 16,764.9 tok/s | **17,372.9 tok/s** | **1.036x** | 41.1 → 41.1 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

Needs 1 GPU on `NVIDIA H200` (~6 minutes for a single `measure` launch including download and data build; full `--repeats 3` suites saved in `competition/artifacts/opt-hf/`).

## What it builds on

- `Qwen/Qwen3-4B-Instruct-2507`: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- White Circle Halo (`b33183caa566f75af85d7d9d71b53f28ac91bd47`): https://github.com/whitecircle/halo
- `openbmb/UltraFeedback` (`train`): https://huggingface.co/datasets/openbmb/UltraFeedback
- `HuggingFaceH4/ultrachat_200k` (`train_sft`): https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k

## Limits

Gains are concentrated in optimizer-launch-bound regimes (small batch / short-to-medium sequence full-parameter updates) and taper to neutral (within noise, zero regressions) at compute-saturated large-batch SFT points.

## Acknowledgment

- Rules read and accepted by: @AhmadSaeedZaidi, 2026-12-12
