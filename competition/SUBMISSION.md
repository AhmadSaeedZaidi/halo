# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @AhmadSaeedZaidi
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

We implemented seven H200-verified CUDA/Triton optimizations in Halo targeting `thinkingmachines/Inkling-2-Mini`: (1) fused softcapped SwiGLU (`halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`) removing intermediate BF16 activation writes across MoE FFNs; (2) fused unweighted RMSNorm and message-gate combine (`halo/models/families/inkling2.py`) cutting repeated memory passes across every layer; (3) batched `BlockMask` + single compiled FlexAttention launch across `B>1` (`halo/models/attention/inkling2_relative_flex.py`, `1.287x` microbench, `0.0` max abs diff); (4) deterministic split-row Triton `_norm_weight_grad_kernel` (`halo/kernels/gated_residual.py`, `3.994x` kernel speedup); (5) hoisted `weight.to(hidden.dtype)` in `halo/kernels/head_logprobs.py` (`1.032x`, bit-exact); and (6) fused 2-pass Triton `_FusedKLRowSum` forward/backward with detached `teacher_logits` hoisted out of `checkpoint()` in `halo/trainers/distillation/divergences.py` (`3.966x` `reverse_kl`, `3.747x` `forward_kl`).

## Result

Official `compare.py run inkling2-mini-sft-lora-1gpu --repeats 3` on `1x NVIDIA H200` (base `b33183caa566`, HF Job `6b1b4dd91d2c2e31c0b3aada`, `verdict.pass = true`): **`2,480.2` → `3,243.3` tok/s/GPU geometric mean (`1.3077x`, `+30.77%`)**, with **all 9/9 fitting points outside noise**, peak **`1.594x` (`+59.4%`)** at `seq 1k, batch 16`, and **zero VRAM increase** across every point. Full write-up: [Rolaficus/halo-optimizations-writeup](https://huggingface.co/spaces/Rolaficus/halo-optimizations-writeup).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| `seq 1k, batch 1` | 1,266.8 | **1,439.0** | **1.136x** | 53.6 → 53.6 |
| `seq 1k, batch 16` | 2,704.0 | **4,309.9** | **1.594x** | 119.2 → 119.2 |
| `seq 2k, batch 1` | 2,322.5 | **2,818.0** | **1.213x** | 58.0 → 58.0 |
| `seq 2k, batch 8` | 2,866.3 | **4,118.3** | **1.437x** | 119.2 → 119.2 |
| `seq 4k, batch 1` | 2,669.0 | **3,415.1** | **1.280x** | 66.7 → 66.7 |
| `seq 4k, batch 5` | 2,901.1 | **3,939.2** | **1.358x** | 136.6 → 136.6 |
| `seq 8k, batch 1` | 2,742.0 | **3,475.0** | **1.267x** | 84.2 → 84.2 |
| `seq 8k, batch 2` | 2,810.5 | **3,634.7** | **1.293x** | 119.2 → 119.2 |
| `seq 16k, batch 1` | 2,610.3 | **3,247.0** | **1.244x** | 119.2 → 119.2 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x16
```

Needs 1 GPU on `NVIDIA H200` (~8 minutes for a single `measure` launch including download and data build; full `--repeats 3` suite saved in `competition/artifacts/opt-inkling/inkling2-mini-sft-lora-1gpu-result.json`).

## What it builds on

- `thinkingmachines/Inkling-2-Mini`: https://huggingface.co/thinkingmachines/Inkling-2-Mini
- White Circle Halo (`b33183caa566f75af85d7d9d71b53f28ac91bd47`): https://github.com/whitecircle/halo
- `HuggingFaceH4/ultrachat_200k` (`train_sft`): https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k

## Limits

`seq 32k, batch 1` OOMs on 1x H200 (141 GiB) for both base and head. The `3.97x` fused Triton KL speedup benefits distillation/SDPG runs rather than standard SFT.

## Acknowledgment

- Rules read and accepted by: @AhmadSaeedZaidi, 2026-12-12
