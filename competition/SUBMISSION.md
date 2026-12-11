# `opt-inkling`: Fused Softcapped SwiGLU, Unweighted RMSNorm, Message Gate Combine, Batched FlexAttention & Fused Triton KL for Inkling-2-Mini

## Summary

Seven H200-verified CUDA/Triton optimizations accelerate **ThinkingMachines `Inkling-2-Mini` LoRA SFT** on **1x NVIDIA H200 (`sm_90`)** by **`1.3077x` (+30.8% geometric mean)** across **all 9/9 measured points outside noise**, peaking at **`1.594x` (+59.4%)** with **zero VRAM increase** and all `compare.py --repeats 3` integrity checks passing (`verdict.pass = true`), plus **`3.97x`** fused Triton KL divergence speedup for distillation/SDPG.

## What Changed

1. **Fused Softcapped SwiGLU** (`halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`):
   - Fused softcap + SwiGLU activation across MoE expert FFNs, eliminating intermediate BF16 writes/reads.
2. **Fused Unweighted RMSNorm & Message Gate Combine** (`halo/models/families/inkling2.py`):
   - Fused unweighted RMSNorm and residual message-gate combine operations directly inside Inkling-2-Mini blocks, eliminating repeated memory passes across every layer (delivering +13.6% to +28.0% even at `batch=1`).
3. **Batched Relative FlexAttention** (`halo/models/attention/inkling2_relative_flex.py`):
   - Batched `BlockMask` construction + single compiled FlexAttention launch across `B>1` batch rows while preserving `_KERNEL_OPTIONS` (`1.287x` microbench at `B=4, S=1024`, bit-exact `0.0` max abs diff).
4. **Deterministic Split-Row RMSNorm Weight Grad** (`halo/kernels/gated_residual.py`):
   - Replaced atomic/reduction bottleneck with deterministic split-row Triton `_norm_weight_grad_kernel` (`3.994x` kernel speedup, `1.086 ms → 0.272 ms`).
5. **Hoisted Cast in `head_logprobs`** (`halo/kernels/head_logprobs.py`):
   - Hoisted `weight.to(hidden.dtype)` out of per-tile forward/backward loops (`1.032x`, bit-exact).
6. **Fused 2-Pass Triton KL Divergence** (`halo/trainers/distillation/divergences.py`):
   - Fused `_FusedKLRowSum` forward + single-pass analytical backward + hoisted detached `teacher_logits` out of `checkpoint()` (`3.966x` `reverse_kl`, `3.747x` `forward_kl`, max abs diff `<= 1.53e-5`).

## Official H200 `compare.py --repeats 3` Results (v3)

Hardware: `1x NVIDIA H200 141GB (sm_90)` · Base commit: `b33183caa566f75af85d7d9d71b53f28ac91bd47` · Head commit: `029a3441367a` · HF Job: `6b1b4dd91d2c2e31c0b3aada` · 87 launches (172.4 min)

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Peak VRAM (GiB) | Checks |
|---|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,266.8 | **1,439.0** | **1.136x** | 53.6 → 53.6 | All OK |
| `seq 1k, batch 16` | 2,704.0 | **4,309.9** | **1.594x** | 119.2 → 119.2 | All OK |
| `seq 2k, batch 1` | 2,322.5 | **2,818.0** | **1.213x** | 58.0 → 58.0 | All OK |
| `seq 2k, batch 8` | 2,866.3 | **4,118.3** | **1.437x** | 119.2 → 119.2 | All OK |
| `seq 4k, batch 1` | 2,669.0 | **3,415.1** | **1.280x** | 66.7 → 66.7 | All OK |
| `seq 4k, batch 5` | 2,901.1 | **3,939.2** | **1.358x** | 136.6 → 136.6 | All OK |
| `seq 8k, batch 1` | 2,742.0 | **3,475.0** | **1.267x** | 84.2 → 84.2 | All OK |
| `seq 8k, batch 2` | 2,810.5 | **3,634.7** | **1.293x** | 119.2 → 119.2 | All OK |
| `seq 16k, batch 1` | 2,610.3 | **3,247.0** | **1.244x** | 119.2 → 119.2 | All OK |
| **Geometric Mean (9/9)** | — | — | **`1.3077x` (+30.8%)** | **Zero Overhead** | **`verdict.pass = true`** |

*(Up from v1's `1.0419x` [+4.2%] geomean to v3's **`1.3077x` [+30.8%]** geomean!)*

## Artifacts

- `competition/artifacts/opt-inkling/inkling2-mini-sft-lora-1gpu-result.json`
- `competition/artifacts/opt-inkling/h200_microbench_option_a.json`
