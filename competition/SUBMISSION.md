# `opt-hf`: Hopper SM90 Multi-Tensor AdamWBF16 & Single-Device Deferred Grad Clipping

## Summary

A minimal, zero-regression 5-line optimization across two files speeds up **both** official `Qwen/Qwen3-4B` 1-GPU Halo training rows on **1x NVIDIA H200 (`sm_90`)** with **zero VRAM overhead** and all `compare.py --repeats 3` integrity checks passing (`verdict.pass = true`):

| Reference Row | Official Geomean Gain | Points Outside Noise | Peak Point Speedup | Integrity Checks |
|---|---:|---:|---:|---|
| **`qwen3-4b-offline-grpo-1gpu`** | **`1.0752x` (+7.5%)** | **2 / 2** | **`1.138x` (+13.8%)** (`seq 6k, batch 1`) | `verdict.pass = true` (0 failed) |
| **`qwen3-4b-sft-1gpu`** | **`1.0410x` (+4.1%)** | **5 / 9** | **`1.254x` (+25.4%)** (`seq 1k, batch 1`) | `verdict.pass = true` (0 failed) |

## What Changed

1. **Enable Hopper SM90 (`9, 0`) in multi-tensor `AdamWBF16`** (`halo/optimizers/adamw_bf16.py`):
   - Added `(9, 0)` to `_MULTI_TENSOR_LAUNCH_CAPABILITIES` (previously restricted to Blackwell `(10, 0)` and `(10, 3)`).
   - Collapses hundreds of per-parameter Triton `AdamWBF16` launches per step into batched multi-tensor launches (up to 256 tensors per launch), dramatically cutting CPU launch overhead and GPU idle gaps during full-parameter optimizer steps.
2. **Enable deferred grad-norm clipping on single-device runs** (`halo/trainers/parallelism/mode_setup.py`):
   - Wired the single-device `else` branch in `ModeSetupMixin` to `self._global_norm_clip("Single-device", lambda _params: None, defer_to_optimizer=True)`.
   - Eliminates the redundant standalone gradient-scaling pass over all parameters and fuses the clip factor directly into `AdamWBF16`.

## Official H200 `compare.py --repeats 3` Results

Hardware: `1x NVIDIA H200 141GB (sm_90)` · Base commit: `b33183caa566f75af85d7d9d71b53f28ac91bd47` · Head commit: `eeaaf9f356ea` · HF Job: `6b1b44f27e960a4a633585c3`

### 1. `qwen3-4b-offline-grpo-1gpu` (`1.0752x` geomean, +7.5%)

| Point | Base (samples/s/GPU) | Head (samples/s/GPU) | Speedup | Peak VRAM (GiB) | Within Noise |
|---|---:|---:|---:|---:|---|
| `seq 6k, batch 1` | 4.60 | **5.23** | **1.138x** | 31.5 → 31.5 | No |
| `seq 6k, batch 8` | 11.40 | **11.60** | **1.016x** | 31.6 → 31.6 | No |

### 2. `qwen3-4b-sft-1gpu` (`1.0410x` geomean, +4.1%)

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Peak VRAM (GiB) | Within Noise |
|---|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 6,854.1 | **8,594.8** | **1.254x** | 31.5 → 31.5 | No |
| `seq 1k, batch 16` | 21,216.8 | 21,390.8 | 1.000x | 97.0 → 97.0 | Yes |
| `seq 2k, batch 1` | 13,884.9 | **14,978.1** | **1.079x** | 31.8 → 31.8 | No |
| `seq 2k, batch 12` | 20,536.2 | **20,771.1** | **1.011x** | 134.2 → 134.2 | No |
| `seq 4k, batch 1` | 16,764.9 | **17,372.9** | **1.036x** | 41.1 → 41.1 | No |
| `seq 4k, batch 6` | 19,293.2 | 19,455.3 | 1.000x | 134.2 → 134.2 | Yes |
| `seq 8k, batch 1` | 16,241.9 | **16,441.0** | **1.012x** | 59.8 → 59.8 | No |
| `seq 8k, batch 3` | 17,126.3 | 17,211.5 | 1.000x | 134.2 → 134.2 | Yes |
| `seq 16k, batch 1` | 13,768.3 | 13,855.3 | 1.000x | 97.0 → 97.0 | Yes |

## Artifacts

- `competition/artifacts/opt-hf/qwen3-4b-offline-grpo-1gpu-result.json`
- `competition/artifacts/opt-hf/qwen3-4b-sft-1gpu-result.json`
