# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, openrouter, white-circle
- Team lead: @AhmadSaeedZaidi
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

Under a standard 2048-token budget and Muse reasoning chat template, base `meta-models/Muse-Glimmer-30B` (`rev 1297fd7d`) exhausts its token budget inside `to=self` reasoning on 39/40 held-out KernelBench tasks (`2.5%` syntactic validity and `2.5%` `correct@1`). We post-trained `Muse-Glimmer-30B` with Halo on 1× H200 across two stages: (1) BF16 LoRA SFT v2 (`recipes/muse_cuda/muse_glimmer_30b_sft_lora_h200.yaml`, 45 steps in `3m 47s`) to teach disciplined reasoning + valid Triton/CUDA `ModelNew` code emission; and (2) On-Policy Self-Distillation SDPG v2 (`recipes/muse_cuda/muse_glimmer_30b_sdpg_lora_h200.yaml`, 68 steps in `5m 35s` using our fused Triton `reverse_kl` kernel) to push compilation and numerical correctness higher.

## Result

Headline (`KernelBench L1/L2 correct@1` on 40 strictly held-out tasks — 20 L1 + 20 L2, 0% overlap — pinned `ScalingIntelligence/KernelBench@423217d9`, greedy `max_new_tokens=2048`, verified on Modal NVIDIA H100 80GB HBM3 via 4-Gate oracle, `ap-fiNbqSfZj4XFSY6irVNxQ8`): **`2.5%` (Base) → `27.5%` (SFT v2) → `32.5%` (SDPG v2, `13×` base)**. Full write-up: [Rolaficus/muse-glimmer-cuda-writeup](https://huggingface.co/spaces/Rolaficus/muse-glimmer-cuda-writeup).

| Stage | Syntax OK | `compile@1` | `correct@1` | `fast_1` (`>=1.0×`) | `fast_1.2` (`>=1.2×`) | Geomean (Correct) | L1 (`comp/corr/fast_1`) | L2 (`comp/corr/fast_1`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Base (`Muse-Glimmer-30B`) | 2.5% (1/40) | 2.5% | 2.5% | 2.5% | 2.5% | 2.289× | 5% / 5% / 5% | 0% / 0% / 0% |
| Stage 1: SFT v2 (`ckpt-45`) | **100% (40/40)** | 45.0% | 27.5% | **22.5%** | **15.0%** | **1.899×** | 55% / 45% / 35% | 35% / 10% / 10% |
| **Stage 2: SDPG v2 (`ckpt-68`)** | **100% (40/40)** | **55.0%** | **32.5%** | 15.0% | 2.5% | 0.955× | **70% / 50%** / 20% | **40% / 15% / 15%** |

## How to reproduce

```bash
python scripts/training/sft.py recipes/muse_cuda/muse_glimmer_30b_sft_lora_h200.yaml --report_to=none
python scripts/training/distillation/self_distill.py recipes/muse_cuda/muse_glimmer_30b_sdpg_lora_h200.yaml --report_to=none
```

Runs on 1× H200 (~8 min total for SFT v2 + SDPG v2). Public adapters (SDPG v2 root + `sft-v2/`) are at `Rolaficus/muse-glimmer-30b-cuda-sdpg-v2`; datasets & scrubbed trajectories are at `Rolaficus/muse-glimmer-30b-cuda-dataset`; per-task Modal H100 results are in `competition/artifacts/ft_meta_kb40_h100_report.json`.

## What it builds on

- `meta-models/Muse-Glimmer-30B` (`rev 1297fd7d`): https://huggingface.co/meta-models/Muse-Glimmer-30B
- White Circle Halo (`b33183caa566f75af85d7d9d71b53f28ac91bd47`): https://github.com/whitecircle/halo
- `ScalingIntelligence/KernelBench@423217d9fda91e0c2d67e4a43bf62f96f6d104f1`: https://github.com/ScalingIntelligence/KernelBench
- OpenAI Triton: https://github.com/triton-lang/triton

## Limits

Evaluated at single greedy pass (`pass@1`, `max_new_tokens=2048`). SDPG v2 trades slightly fewer aggressive Triton kernels (`30/40` vs `33/40` SFT, `fast_1 15.0%` vs `22.5%`) for higher compilation (`+10 pp`) and numerical correctness (`+5 pp`). Level 3 full-model tasks were not evaluated in the 40-task holdout.

## Acknowledgment

- Rules read and accepted by: @AhmadSaeedZaidi, 2026-12-12
