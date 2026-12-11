# `opt-meta`: Fused MuseGlimmer RMSNorm/SwiGLU + Hopper SM90 Multi-Tensor AdamWBF16

## Summary

Four targeted optimizations across 4 files (`+93 / -1` lines) accelerate **Meta Muse-Glimmer-30B LoRA SFT** on **1x NVIDIA H200 (`sm_90`)** by **`1.1896x` (+19.0% geometric mean)** across **all 9/9 measured points outside noise**, peaking at **`1.290x` (+29.0%)** while **reducing peak VRAM by 0.1–0.2 GiB** and passing every official `compare.py --repeats 3` check (`verdict.pass = true`).

## What Changed

1. **Fused MuseGlimmer RMSNorm & SwiGLU** (`halo/models/families/muse_glimmer.py`, `halo/model_loading/model_preparation.py`):
   - Replaced unfused PyTorch RMSNorm and SwiGLU paths in MuseGlimmer with fused Triton/kernel paths, cutting intermediate BF16 global-memory traffic and kernel launch overhead across the 30B MoE layers.
2. **Hopper SM90 Multi-Tensor `AdamWBF16`** (`halo/optimizers/adamw_bf16.py`):
   - Enabled `(9, 0)` in `_MULTI_TENSOR_LAUNCH_CAPABILITIES` so optimizer updates launch in batched multi-tensor Triton calls (up to 256 tensors per launch).
3. **Single-Device Deferred Grad Clipping** (`halo/trainers/parallelism/mode_setup.py`):
   - Wired single-device training to `_global_norm_clip(..., defer_to_optimizer=True)`, fusing clip scaling into `AdamWBF16`.

## Official H200 `compare.py --repeats 3` Results

Hardware: `1x NVIDIA H200 141GB (sm_90)` · Base commit: `b33183caa566f75af85d7d9d71b53f28ac91bd47` · Head commit: `a6cd8616fdf9` · HF Job: `6b1b475c1d2c2e31c0b38a8d` · 87 launches (186.5 min)

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Peak VRAM (GiB) | Checks |
|---|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,635.4 | **1,745.8** | **1.068x** | 61.1 → **61.0** | All OK |
| `seq 1k, batch 16` | 2,620.1 | **3,122.8** | **1.192x** | 111.8 → **111.6** | All OK |
| `seq 2k, batch 1` | 2,171.6 | **2,801.5** | **1.290x** | 64.4 → 64.4 | All OK |
| `seq 2k, batch 8` | 2,597.7 | **3,105.3** | **1.195x** | 111.8 → **111.6** | All OK |
| `seq 4k, batch 1` | 2,430.3 | **2,957.1** | **1.217x** | 71.2 → 71.2 | All OK |
| `seq 4k, batch 5` | 2,573.4 | **3,060.3** | **1.189x** | 125.3 → **125.1** | All OK |
| `seq 8k, batch 1` | 2,512.2 | **3,001.3** | **1.195x** | 84.7 → **84.6** | All OK |
| `seq 8k, batch 2` | 2,541.7 | **3,023.4** | **1.190x** | 111.8 → **111.6** | All OK |
| `seq 16k, batch 1` | 2,491.1 | **2,945.1** | **1.182x** | 111.8 → **111.6** | All OK |
| **Geometric Mean (9/9)** | — | — | **`1.1896x` (+19.0%)** | **Equal / Lower** | **`verdict.pass = true`** |

## Artifact

- `competition/artifacts/opt-meta/muse-glimmer-30b-sft-lora-1gpu-result.json`
