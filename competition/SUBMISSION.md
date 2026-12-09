# `opt-inkling`: H200 (`sm_90`) Kernel Optimizations for `Inkling-2-Mini` & Halo Distillation

## Summary

Four targeted, numerically verified CUDA/Triton optimizations in Halo for `thinkingmachines/Inkling-2-Mini` on NVIDIA H200 (`sm_90`), keeping only H200-proven winners (three regressive MoE/GLU candidates were benchmarked and reverted):

1. **Batched Relative FlexAttention (`halo/models/attention/inkling2_relative_flex.py`)**
   - Batches `BlockMask` construction and dispatches a single `_compiled_flex` call across all `B` batch rows instead of looping per row, while preserving `_KERNEL_OPTIONS` for `B=1` performance.
   - **H200 microbench (`B=4, S=1024`):** `4.179 ms → 3.248 ms` (**1.287×**), **bit-exact** (`0.0` max abs diff on `out`, `dq`, `dk`, `dv`, `dpb`).
2. **Deterministic Split-Row RMSNorm Weight-Grad Triton Kernel (`halo/kernels/gated_residual.py`)**
   - Replaces the reduction bottleneck in `_GroupedRMSNorm.backward` with a deterministic split-row Triton `_norm_weight_grad_kernel`.
   - **H200 microbench:** `1.086 ms → 0.272 ms` (**3.994×**), `out`/`dx` bit-exact (`0.0`), `dw` rel diff `1.27e-3` (BF16).
3. **Hoisted Cast in Head Logprobs (`halo/kernels/head_logprobs.py`)**
   - Hoists `weight.to(hidden.dtype)` outside per-tile forward and backward loops.
   - **H200 microbench:** `20.604 ms → 19.960 ms` (**1.032×**), **bit-exact** (`0.0`).
4. **Fused 2-Pass Triton KL Divergence + Hoisted Teacher Logits (`halo/trainers/distillation/divergences.py`)**
   - Replaces multi-kernel PyTorch KL ops with a fused 2-pass Triton `_FusedKLRowSum` (forward + single-pass analytical backward) and hoists detached `teacher_logits` out of `checkpoint()` in `projected_divergence`.
   - **H200 microbench:** `reverse_kl` `32.460 ms → 8.185 ms` (**3.966×**, max abs diff `7.63e-6`); `forward_kl` `30.767 ms → 8.210 ms` (**3.747×**, max abs diff `1.53e-5`).

## Official `compare.py` Results (`inkling2-mini-sft-lora-1gpu`, 1× H200, 3 Repeats)

- **Base commit:** `b33183caa566f75af85d7d9d71b53f28ac91bd47`
- **Head commit (measured):** `679875677b54afca12f098bef3a3758e31548405`
- **HF Job:** `6b18778c6c8590431152a1e6` (87 launches, 179 min, `verdict.pass = true`, all integrity checks green)
- **Geometric mean gain (9/10 points):** **`1.042×` (`+4.2%`, 4 points outside noise)**, zero extra VRAM.

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Base / Head VRAM | Checks |
|---|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,338.9 | 1,309.7 | 1.000× (noise) | 53.6 / 53.6 GiB | all ok |
| **`seq 1k, batch 16`** | **2,708.3** | **3,282.7** | **1.212× (+21.2%)** | **119.2 / 119.2 GiB** | **all ok** |
| `seq 2k, batch 1` | 2,297.5 | 2,343.4 | 1.000× (noise) | 58.0 / 58.0 GiB | all ok |
| **`seq 2k, batch 8`** | **2,871.4** | **3,176.5** | **1.106× (+10.6%)** | **119.2 / 119.2 GiB** | **all ok** |
| `seq 4k, batch 1` | 2,683.2 | 2,702.9 | 1.000× (noise) | 66.7 / 66.7 GiB | all ok |
| **`seq 4k, batch 5`** | **2,903.3** | **3,068.4** | **1.057× (+5.7%)** | **136.6 / 136.6 GiB** | **all ok** |
| `seq 8k, batch 1` | 2,743.4 | 2,763.3 | 1.000× (noise) | 84.2 / 84.2 GiB | all ok |
| **`seq 8k, batch 2`** | **2,817.6** | **2,877.9** | **1.021× (+2.1%)** | **119.2 / 119.2 GiB** | **all ok** |
| `seq 16k, batch 1` | 2,612.4 | 2,632.1 | 1.000× (noise) | 119.2 / 119.2 GiB | all ok |
| `seq 32k, batch 1` | — | — | OOM on both | — | — |

## Artifacts

- [`competition/artifacts/opt-inkling/inkling2-mini-sft-lora-1gpu-result.json`](artifacts/opt-inkling/inkling2-mini-sft-lora-1gpu-result.json)
- [`competition/artifacts/opt-inkling/h200_microbench_option_a.json`](artifacts/opt-inkling/h200_microbench_option_a.json)
