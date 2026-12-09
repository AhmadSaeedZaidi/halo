# `ft-meta` — Muse-Glimmer-30B Hopper CUDA/Triton Kernel Agent (SFT v2 + SDPG v2)

## Summary

We post-trained **`meta-models/Muse-Glimmer-30B`** (pinned revision `1297fd7d`) with **Halo** on 1× NVIDIA H200 across a 2-stage pipeline:
1. **Stage 1 — BF16 LoRA SFT v2** (`recipes/muse_cuda/muse_glimmer_30b_sft_lora_h200.yaml`, 45 steps in `3m 47s`, `eval_loss = 1.433`)
2. **Stage 2 — On-Policy Self-Distillation (SDPG v2)** (`recipes/muse_cuda/muse_glimmer_30b_sdpg_lora_h200.yaml`, 68 steps in `5m 35s` using our `opt-inkling` fused Triton `reverse_kl`, `eval_loss = 1.028`, `eval_opd_loss = 0.3923`)

We evaluated **Base vs SFT v2 vs SDPG v2** apples-to-apples on **40 strictly held-out tasks** (20 Level-1 + 20 Level-2, 0% train/eval overlap) from **`ScalingIntelligence/KernelBench`** (pinned commit `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`), executing and timing every candidate on **Modal NVIDIA H100 80GB HBM3** via our 4-Gate verifier (`ap-fiNbqSfZj4XFSY6irVNxQ8`).

## Verified Modal H100 Results (`n = 40`, greedy `do_sample=False`, `max_new_tokens=2048`)

| Stage | Syntax OK | `compile@1` | `correct@1` | `fast_1` (`>=1.0×`) | `fast_1.2` (`>=1.2×`) | Geomean Speedup (Correct) | L1 (`comp / corr / fast_1`) | L2 (`comp / corr / fast_1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Base (`Muse-Glimmer-30B`)** | 1/40 (2.5%) | 2.5% (1/40) | 2.5% (1/40) | 2.5% (1/40) | 2.5% (1/40) | 2.289× | 5% / 5% / 5% | 0% / 0% / 0% |
| **Stage 1: SFT v2 (`ckpt-45`)** | **40/40 (100%)** | 45.0% (18/40) | 27.5% (11/40) | **22.5% (9/40)** | **15.0% (6/40)** | **1.899×** | 55% / 45% / 35% | 35% / 10% / 10% |
| **Stage 2: SDPG v2 (`ckpt-68`)** | **40/40 (100%)** | **55.0% (22/40)** | **32.5% (13/40)** | 15.0% (6/40) | 2.5% (1/40) | 0.955× | **70% / 50%** / 20% | **40% / 15% / 15%** |

### Key Findings
- **Massive Format & Reliability Gain:** Under the same 2048-token budget and Muse reasoning chat template, base `Muse-Glimmer-30B` spent its entire budget inside `to=self` reasoning on 39/40 tasks (`syntax_ok = 2.5%`). Both SFT v2 and SDPG v2 achieved **40/40 (100%) syntactically valid `ModelNew` modules**.
- **Monotonic Compilation & Correctness Gains:** SDPG v2 improved `compile@1` from **2.5% → 45.0% → 55.0% (22× base)** and `correct@1` from **2.5% → 27.5% → 32.5% (13× base)**, pushing Level-2 correctness from **0% → 10% → 15%** (with 100% of correct L2 kernels faster than PyTorch eager, e.g. `L2_93_ConvTranspose2d_Add_Min_GELU_Multiply` at **1.719×**, `L2_69_Conv2d_HardSwish_ReLU` at **1.189×**).
- **Speed vs Reliability Trade-off:** SFT v2 generated more aggressive custom Triton kernels (`33/40`, `fast_1 = 22.5%`, `fast_1.2 = 15.0%`, `geomean = 1.899×`), whereas SDPG v2 prioritized compilation & numerical correctness (`+10pp` compile, `+5pp` correct) with slightly fewer Triton kernels (`30/40`).

## Reproducibility & Artifacts
- **Training recipes:** `recipes/muse_cuda/muse_glimmer_30b_sft_lora_h200.yaml`, `recipes/muse_cuda/muse_glimmer_30b_sdpg_lora_h200.yaml`
- **Full per-task Modal H100 report:** `competition/artifacts/ft_meta_kb40_h100_report.json`
- **HF Jobs IDs:** SFT `6b17f483521aa6716e03923e`, SDPG `6b1964f3521aa6716e0460b7`, Eval Gen `6b19c749521aa6716e050f6b`
- **Modal H100 Eval App:** `ap-fiNbqSfZj4XFSY6irVNxQ8`

## Platforms Used
- **Hugging Face Jobs (`1x H200`)**: Stage 1 SFT v2 (`3m 47s`), Stage 2 SDPG v2 (`5m 35s`), and 40-task deterministic generation (`12m`).
- **Modal (`NVIDIA H100 80GB HBM3`)**: Isolated 4-Gate compilation, numerical oracle (`rtol=1e-2, atol=1e-2`), and warm `triton.testing.do_bench` latency verification (`16m 15s`).
- **OpenRouter**: Synthetic Hopper CUDA/Triton optimization trajectory curation.
- **White Circle / Halo**: SFT and SDPG trainers.
