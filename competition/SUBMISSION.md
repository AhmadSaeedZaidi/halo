# Halo `ft-inkling` Submission: Inkling-2-Mini CUDA/Triton Kernel Agent (3-Stage SFT → SDPG → RLVR Offline GRPO)

**Track:** `ft-inkling` (Partner Tracks: `modal`, `openrouter`, `white-circle`)  
**Base Model:** `thinkingmachines/Inkling-2-Mini`  
**External Benchmark:** `ScalingIntelligence/KernelBench` (pinned SHA `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`), 40 strictly held-out Level 1 + Level 2 tasks (`20 L1 + 20 L2`, 0% train/RLVR/eval overlap)  
**Verification Hardware:** Modal `NVIDIA H100 80GB HBM3` (isolated 4-Gate verifier: syntax/AST → compilation → numerical equivalence `rtol=1e-2, atol=1e-2` → warm `triton.testing.do_bench` CUDA-event speedup)  
**Verified Report Artifact:** [`competition/artifacts/ft_inkling_kb40_4stage_h100_report.json`](artifacts/ft_inkling_kb40_4stage_h100_report.json)

---

## 1. Headline 4-Stage Ablation Results (`n = 40` Holdout on Modal H100)

| Stage | Compile@1 | Correct@1 | `fast_1` (>1.0×) | `fast_1.2` (≥1.2×) | Geomean Speedup (Correct) | Mean Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **Base (`Inkling-2-Mini`)** | 5.0% (2/40) | 5.0% (2/40) | 0.0% (0/40) | 0.0% (0/40) | 0.983× | 0.049× |
| **Stage 1: SFT v2** (`ckpt-51`) | 45.0% (18/40) | 30.0% (12/40) | 20.0% (8/40) | 12.5% (5/40) | **1.251×** | 0.452× |
| **Stage 2: SDPG v2** (`ckpt-68`) | 42.5% (17/40) | 37.5% (15/40) | **25.0% (10/40)** | **15.0% (6/40)** | 1.147× | **0.539×** |
| **Stage 3: RLVR GRPO v2** (Final) | **52.5% (21/40)** | **40.0% (16/40)** | 22.5% (9/40) | 10.0% (4/40) | 1.097× | 0.533× |

- **Strict monotonic gain in `correct@1` across every stage:** `5.0% → 30.0% → 37.5% → 40.0%` (**8.0× Base**).
- **`compile@1` rose 10.5× over Base** (`5.0% → 52.5%`, +10.0pp from Stage 3 RLVR GRPO alone).

### Level 1 (`n = 20`) vs Level 2 Fused Ops (`n = 20`) Breakdown

| Stage | L1 Compile | L1 Correct | L1 `fast_1` | L2 Compile | L2 Correct | L2 `fast_1` | L2 Geomean (Correct) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base** | 10.0% (2/20) | 10.0% (2/20) | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | — |
| **Stage 1: SFT v2** | 65.0% (13/20) | 55.0% (11/20) | 35.0% (7/20) | 25.0% (5/20) | 5.0% (1/20) | 5.0% (1/20) | 2.904× |
| **Stage 2: SDPG v2** | **70.0% (14/20)** | **65.0% (13/20)** | **40.0% (8/20)** | 15.0% (3/20) | 10.0% (2/20) | 10.0% (2/20) | 2.207× |
| **Stage 3: RLVR GRPO v2** | **70.0% (14/20)** | **65.0% (13/20)** | 30.0% (6/20) | **35.0% (7/20)** | **15.0% (3/20)** | **15.0% (3/20)** | **2.181×** |

Because Stage 2 SDPG v2 was already strong on Level 1 (`65.0% correct@1`) but weaker on multi-op Level 2 fusions (`15.0% compile@1`, `10.0% correct@1`), we specifically oversampled Level 2 (`12 L1 + 36 L2` disjoint tasks) during Stage 3 RLVR rollout collection. The targeted RLVR stage **more than doubled Level-2 compilation (`15.0% → 35.0%`) and lifted Level-2 `correct@1` and `fast_1` by +50% relative (`10.0% → 15.0%`)** with **100% of correct L2 kernels outperforming PyTorch eager (`2.181×` geomean)** and **zero catastrophic forgetting on Level 1 (`65.0% correct@1` preserved)**.

### Top Verified Speedups on Modal H100
- **Stage 3 GRPO v2:** `L2_41_Gemm_BatchNorm_GELU_ReLU` (**3.55×**), `L2_12_Gemm_Multiply_LeakyReLU` (**2.91×**), `L1_25_Swish` (**2.48×**), `L1_14_Matmul_for_upper_triangular_matrices` (**1.56×**), `L1_33_BatchNorm` (**1.17×**)
- **Stage 2 SDPG v2:** `L2_53_Gemm_Scaling_Hardtanh_GELU` (**4.87×**), `L1_25_Swish` (**2.48×**), `L1_42_Max_Pooling_2D` (**2.07×**), `L1_7_Matmul_with_small_K_dimension_` (**1.85×**), `L1_14_Matmul_for_upper_triangular_matrices` (**1.54×**)

---

## 2. 3-Stage Halo Post-Training Pipeline (1× H200)

1. **Stage 1 — BF16 LoRA SFT v2** (`recipes/inkling_cuda/inkling2_mini_sft_lora_h200.yaml`, HF Job `6b187955126924c4c851a01c`, 10m 27s):
   - 760 merged Hopper CUDA/Triton optimization trajectories (multi-repo mined + synthetic teacher traces, 0% KernelBench overlap).
   - 51 steps → `train_loss = 0.9677`, `eval_loss = 1.281`, `eval_mean_token_accuracy = 0.7484`.
2. **Stage 2 — On-Policy Self-Distillation (SDPG v2)** (`recipes/inkling_cuda/inkling2_mini_sdpg_lora_h200.yaml`, HF Job `6b191f236c8590431153a99d`, 11m 18s):
   - Streaming merge of SFT `checkpoint-51` + 280-row `inkling_cuda_sdpg.jsonl` on our `opt-inkling` patched tree (`3.966×` fused Triton `reverse_kl`).
   - 68 steps (`9.98 s/step`) → `eval_loss` dropped from `1.281 → 0.966`, `eval_opd_loss = 0.3449`.
3. **Stage 3 — RLVR Offline GRPO (DAPO v2)** (`recipes/inkling_cuda/inkling2_mini_offline_grpo_h200.yaml`):
   - **On-Policy Rollout Collection** (HF Job `6b19c740521aa6716e050f42`): Generated `192` rollouts (`48` strictly disjoint KernelBench tasks: `12 L1 + 36 L2`, `G = 4`, `temp = 0.7`, `top_p = 0.95`, `max_new_tokens = 2048`) from merged SDPG v2.
   - **Modal H100 Verifiable Reward Scoring** (Modal App `ap-gJKR7uMBzdliy9vLIXrmPs`, 19m 59s): `compile = 31.25% (60/192)`, `correct = 25.52% (49/192)`, `fast_1 = 19.27% (37/192)`, `geomean(correct) = 1.473×`. Shaped verifiable rewards (`-1.0` syntax/truncation, `-0.3` compile fail, `+0.1` wrong output, `+0.6..1.0` correct slow, `+1.0..3.0` correct fast) yielded **44/48 task groups (91.7%)** with non-zero advantage variance (`9 L1 + 35 L2`).
   - **Offline GRPO (DAPO) Training & Eval Generation** (HF Job `6b19d71827757469b970b055`): 3 epochs (`123` DAPO steps, `lr = 8e-6`, `grad_accum = 4`, `7.7M` trainable LoRA params, Epoch 2 `eval_positive/pg_objective = +0.558` vs `eval_negative/pg_objective = -0.531`), followed by single-batch (`batch_size = 40`) greedy eval generation and Modal H100 4-Gate verification (Modal App `ap-erMHG6QXKQb0A9v3hlRTjv`).

---

## 3. Platforms & Partner Tools Used

- **White Circle / Halo:** Unified SFT, SDPG (`reverse_kl` self-distillation), and Offline GRPO (DAPO) post-training trainers on `thinkingmachines/Inkling-2-Mini`.
- **Modal (`NVIDIA H100 80GB HBM3`):** Isolated 4-Gate KernelBench verifier for both Stage 3 RLVR rollout reward scoring (`ap-gJKR7uMBzdliy9vLIXrmPs`) and final 40-task holdout evaluation (`ap-erMHG6QXKQb0A9v3hlRTjv`).
- **Hugging Face Jobs (`1× H200` + HF Buckets):** End-to-end training, on-policy rollout generation, and deterministic holdout candidate generation (`Rolaficus/halo-runs`).
- **OpenRouter:** Frontier teacher trajectory synthesis for Stage 1 SFT and Stage 2 SDPG curation.

---

## 4. Limitations

- Evaluated at `pass@1` greedy decoding (`do_sample=False`, `max_new_tokens=2048`); multi-sample `pass@k` or iterative compiler-error repair loops were not used at inference time.
- Stage 3 GRPO improved overall compilation (`+10.0pp`), overall correctness (`+2.5pp`), and Level-2 compilation/correctness/`fast_1` (`+20pp / +5pp / +5pp`), with a modest trade-off in Level-1 `fast_1` (`30.0%` vs `40.0%` SDPG) due to slightly more conservative kernels on simple L1 operators.
