# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @AhmadSaeedZaidi
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

Four targeted optimizations across 4 files (`+93 / -1` lines) accelerate `meta-models/Muse-Glimmer-30B` LoRA SFT on `1x NVIDIA H200`: (1) fused RMSNorm and SwiGLU kernels wired into `halo/models/families/muse_glimmer.py` and `halo/model_loading/model_preparation.py` to eliminate intermediate BF16 activation writes and kernel launches across the 30B MoE layers; (2) enabled Hopper SM90 `(9, 0)` in `_MULTI_TENSOR_LAUNCH_CAPABILITIES` in `halo/optimizers/adamw_bf16.py` for batched multi-tensor Triton optimizer updates; and (3) wired single-device training in `halo/trainers/parallelism/mode_setup.py` to `_global_norm_clip(..., defer_to_optimizer=True)`, fusing clip scaling into `AdamWBF16`.

## Result

Official `compare.py run muse-glimmer-30b-sft-lora-1gpu --repeats 3` on `1x NVIDIA H200` (base `b33183caa566`, HF Job `6b1b475c1d2c2e31c0b38a8d`, `verdict.pass = true`): **`2375.0` → `2825.3` tok/s/GPU geometric mean (`1.1896x`, `+18.96%`)**, with **all 9/9 fitting points outside noise**, peak **`1.290x` (`+29.0%`)** at `seq 2k, batch 1`, and **0.1–0.2 GiB lower peak VRAM** on 7/9 points. Full write-up: [Rolaficus/halo-optimizations-writeup](https://huggingface.co/spaces/Rolaficus/halo-optimizations-writeup).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `seq 1k, batch 1` | 1,635.4 | **1,745.8** | **1.068x** | 61.1 → **61.0** |
| `seq 1k, batch 16` | 2,620.1 | **3,122.8** | **1.192x** | 111.8 → **111.6** |
| `seq 2k, batch 1` | 2,171.6 | **2,801.5** | **1.290x** | 64.4 → 64.4 |
| `seq 2k, batch 8` | 2,597.7 | **3,105.3** | **1.195x** | 111.8 → **111.6** |
| `seq 4k, batch 1` | 2,430.3 | **2,957.1** | **1.217x** | 71.2 → 71.2 |
| `seq 4k, batch 5` | 2,573.4 | **3,060.3** | **1.189x** | 125.3 → **125.1** |
| `seq 8k, batch 1` | 2,512.2 | **3,001.3** | **1.195x** | 84.7 → **84.6** |
| `seq 8k, batch 2` | 2,541.7 | **3,023.4** | **1.190x** | 111.8 → **111.6** |
| `seq 16k, batch 1` | 2,491.1 | **2,945.1** | **1.182x** | 111.8 → **111.6** |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 2048x1
```

Needs 1 GPU on `NVIDIA H200` (~10 minutes for a single `measure` launch including download and data build; full `--repeats 3` suite saved in `competition/artifacts/opt-meta/muse-glimmer-30b-sft-lora-1gpu-result.json`).

## What it builds on

- `meta-models/Muse-Glimmer-30B`: https://huggingface.co/meta-models/Muse-Glimmer-30B
- White Circle Halo (`b33183caa566f75af85d7d9d71b53f28ac91bd47`): https://github.com/whitecircle/halo
- `HuggingFaceH4/ultrachat_200k` (`train_sft`): https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k

## Limits

`seq 32k, batch 1` OOMs on 1x H200 (141 GiB) for both base and head. Multi-GPU FSDP/EP scaling was not benchmarked separately.

## Acknowledgment

- Rules read and accepted by: @AhmadSaeedZaidi, 2026-12-12
