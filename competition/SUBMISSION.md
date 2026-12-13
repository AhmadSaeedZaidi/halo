# Halo `ft-inkling` Submission: Inkling-2-Mini Tri-Arch CUDA/Triton Kernel Agent (SFT → SDPG → Hopper/Ampere/Blackwell RLVR GRPO)

**Track:** `ft-inkling` (Partner Tracks: `modal`, `openrouter`, `white-circle`)  
**Base Model:** `thinkingmachines/Inkling-2-Mini` (26B looped MoE)  
**External Benchmark:** `ScalingIntelligence/KernelBench` (pinned SHA `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`), 40 strictly held-out Level 1 + Level 2 tasks (`20 L1 + 20 L2`, 0% train/RLVR/eval overlap)  
**Verification Hardware:** Modal `NVIDIA H200` (`sm_90`), Modal `NVIDIA H100 80GB HBM3` (`sm_90`), `NVIDIA A100-SXM4-80GB` (`sm_80`), and live Modal `NVIDIA B200` (`sm_100`) — all via our isolated 4-Gate verifier (`recipes/inkling_cuda/kernel_verifier.py`, `recipes/inkling_cuda/eval_kernelbench.py`: syntax/AST → compilation → numerical equivalence `rtol=1e-2, atol=1e-2` → warm `triton.testing.do_bench` CUDA-event speedup)  
**Verified Report Artifacts:**
- [`competition/artifacts/ft_inkling_kb40_grpo_v3_multiturn_h200_report.json`](artifacts/ft_inkling_kb40_grpo_v3_multiturn_h200_report.json) (Tri-Arch GRPO v3, 3-Turn H200 Holdout)
- [`competition/artifacts/ft_inkling_kb40_grpo_v2_a100_6144_report.json`](artifacts/ft_inkling_kb40_grpo_v2_a100_6144_report.json) (GRPO v2, A100 `sm_80` `6144`-tok `pass@1`)
- [`competition/artifacts/ft_inkling_kb40_4stage_h100_report.json`](artifacts/ft_inkling_kb40_4stage_h100_report.json) (4-Stage H100 `2048`-tok Ablation)
- [`competition/artifacts/ft_inkling_rlvr_rollouts_b200_32x4_scored.json`](artifacts/ft_inkling_rlvr_rollouts_b200_32x4_scored.json) (Live B200 `sm_100` 4-Gate L1/L2/L3 Rollout Verification)

---

## 1. Headline Results (`n = 40` Strictly Held-Out KernelBench L1 + L2)

### A. Tri-Arch GRPO v3 — 3-Turn Agentic Repair on Modal NVIDIA H200 (`sm_90`)

| Turn / Stage | Compile | Correct | `fast_1` (≥1.0×) | `fast_1.2` (≥1.2×) | Geomean (Correct) | L1 Correct / `fast_1` | L2 Correct / `fast_1` / Geomean |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (`Inkling-2-Mini`)** | 5.0% (2/40) | 5.0% (2/40) | 0.0% (0/40) | 0.0% (0/40) | 0.983× | 10.0% / 0.0% | 0.0% / 0.0% / — |
| **Turn 1 (`pass@1`, 4k tok)** | 37.5% (15/40) | 27.5% (11/40) | 15.0% (6/40) | 7.5% (3/40) | 0.927× | 50.0% / 25.0% | 5.0% / 5.0% / 3.202× |
| **Turn 2 (Cum., +1 repair)** | 60.0% (24/40) | 57.5% (23/40) | 47.5% (19/40) | 35.0% (14/40) | 1.448× | 85.0% / 70.0% | 30.0% / 25.0% / 2.295× |
| **Turn 3 (Cum., +2 repairs)** | **72.5% (29/40)** | **65.0% (26/40)** | **57.5% (23/40)** | **45.0% (18/40)** | **1.684×** | **90.0% / 85.0%** | **40.0% / 30.0% / 2.349×** |

- **13.0× lift in correctness over Base** (`5.0% → 65.0%`) and **14.5× lift in compilation** (`5.0% → 72.5%`).
- **Level 1 (`n = 20`):** `95.0%` compile, **`90.0%` correct**, **`85.0%` `fast_1`**, `60.0%` `fast_1.2`, **`1.453×` geomean**.
- **Level 2 Fused Ops (`n = 20`):** `50.0%` compile, **`40.0%` correct**, **`30.0%` `fast_1.2`**, **`2.349×` geomean**.

### B. Single-Shot (`pass@1`) 4-Stage Ablation Across Hopper (`sm_90`) & Ampere (`sm_80`)

| Stage | Eval GPU / Budget | Compile@1 | Correct@1 | `fast_1` (≥1.0×) | `fast_1.2` (≥1.2×) | Geomean (Correct) |
|---|---|---:|---:|---:|---:|---:|
| **Base (`Inkling-2-Mini`)** | H100 (`2k` tok) | 5.0% (2/40) | 5.0% (2/40) | 0.0% (0/40) | 0.0% (0/40) | 0.983× |
| **Stage 1: SFT v2** (`ckpt-51`) | H100 (`2k` tok) | 45.0% (18/40) | 30.0% (12/40) | 20.0% (8/40) | 12.5% (5/40) | 1.251× |
| **Stage 2: SDPG v2** (`ckpt-68`) | H100 (`2k` tok) | 42.5% (17/40) | 37.5% (15/40) | 25.0% (10/40) | 15.0% (6/40) | 1.147× |
| **Stage 3: GRPO v2** (`ckpt-123`) | H100 (`2k` tok) | 52.5% (21/40) | 40.0% (16/40) | 22.5% (9/40) | 10.0% (4/40) | 1.097× (L2: 2.181×) |
| **Stage 3: GRPO v2** (`ckpt-123`) | **A100 `sm_80` (`6k` tok)** | **57.5% (23/40)** | **45.0% (18/40)** | **35.0% (14/40)** | **15.0% (6/40)** | **1.388×** (`1.028×` mean) |

### C. Top Verified H200 Kernel Speedups (Tri-Arch GRPO v3)
- `L2_12_Gemm_Multiply_LeakyReLU` (Turn 3): **6.372×**
- `L2_53_Gemm_Scaling_Hardtanh_GELU` (Turn 2): **5.047×**
- `L1_14_Matmul_for_upper_triangular_matrices` (Turn 2): **4.649×**
- `L2_81_Gemm_Swish_Divide_Clamp_Tanh_Clamp` (Turn 2): **3.274×**
- `L2_99_Matmul_GELU_Softmax` (Turn 2): **3.260×**
- `L2_86_Matmul_Divide_GELU` (Turn 2): **3.206×**
- `L2_63_Gemm_ReLU_Divide` (Turn 1): **3.202×**
- `L1_36_RMSNorm_` (Turn 3): **3.099×**
- `L1_25_Swish` (Turn 1): **2.454×**
- `L1_42_Max_Pooling_2D` (Turn 2): **1.855×**
- `L1_7_Matmul_with_small_K_dimension_` (Turn 2): **1.789×**

---

## 2. Tri-Arch Halo Post-Training Pipeline (1× H200)

1. **Stage 1 — BF16 LoRA SFT v2** (`recipes/inkling_cuda/inkling2_mini_sft_lora_h200.yaml`, HF Job `6b187955126924c4c851a01c`, 10m 27s):
   - 760 merged CUDA/Triton optimization trajectories (multi-repo mined + synthetic teacher traces, 0% KernelBench overlap).
   - 51 steps → `train_loss = 0.9677`, `eval_loss = 1.281`, `eval_mean_token_accuracy = 0.7484`.
2. **Stage 2 — On-Policy Self-Distillation (SDPG v2)** (`recipes/inkling_cuda/inkling2_mini_sdpg_lora_h200.yaml`, HF Job `6b191f236c8590431153a99d`, 11m 18s):
   - Streaming merge of SFT `checkpoint-51` + 280-row `inkling_cuda_sdpg.jsonl` on our `opt-inkling` patched tree (`3.966×` fused Triton `reverse_kl`).
   - 68 steps (`9.98 s/step`) → `eval_loss` dropped from `1.281 → 0.966`, `eval_opd_loss = 0.3449`.
3. **Stage 3a — Hopper RLVR Offline GRPO v2** (`recipes/inkling_cuda/inkling2_mini_offline_grpo_h200.yaml`, HF Job `6b19d71827757469b970b055`):
   - 192 on-policy rollouts (`48` disjoint tasks: `12 L1 + 36 L2` × `G = 4`) verified on Modal H100 (`ap-gJKR7uMBzdliy9vLIXrmPs`) → `44/48` non-zero-variance groups.
   - 123 DAPO steps → `40.0%` H100 `2k` tok / `45.0%` A100 `6k` tok (`35.0%` `fast_1`, `1.388×` geomean).
4. **Stage 3b — Tri-Arch (Hopper + Ampere + Blackwell) RLVR Offline GRPO v3** (`recipes/inkling_cuda/inkling2_mini_triarch_grpo_v3_h200.yaml`, Modal App `ap-3HsPW66GRUIFNd8CWnwIgB`):
   - Added **60 Ampere A100 `sm_80`** groups + **28 live Blackwell B200 `sm_100`** groups (128 rollouts across 32 fresh disjoint `8 L1 + 16 L2 + 8 L3` tasks verified on live Modal B200 in 12.1 min: `6 L1 + 16 L2 + 6 L3` non-zero-variance groups = 87.5% yield) → **132 total Tri-Arch RLVR groups** (`datasets/inkling_cuda_offline_grpo_kb_triarch.jsonl`).
   - Trained 2 epochs (`250` DAPO steps, `2.12M` unmasked output tokens, `lr = 5e-6`, `29m 29s` on 1× H200) → saved `checkpoints/inkling2-mini-cuda-grpo-v3/checkpoint-250`.
   - Evaluated with 3-Turn Iterative Repair on Modal H200 (`ap-Y0lwOF3DEgSiukDlqjUJCW`): **`72.5%` compile, `65.0%` correct, `57.5%` `fast_1`, `45.0%` `fast_1.2`, `1.684×` geomean** (`90%` L1 correct, `2.349×` L2 geomean).

---

## 3. Platforms & Partner Tools Used

- **White Circle / Halo:** Unified SFT (`scripts/training/sft.py`), SDPG (`scripts/training/distillation/self_distill.py`), and Offline GRPO/DAPO (`scripts/training/grpo/offline.py`) trainers on `thinkingmachines/Inkling-2-Mini`.
- **Modal (`H100`, `H200`, `B200`):** Isolated 4-Gate KernelBench verifier across Hopper (`sm_90`) and live Blackwell (`sm_100`), 4-way parallel H200 rollout sharding, Tri-Arch GRPO v3 training, and 3-Turn H200 holdout evaluation.
- **Hugging Face Jobs & Buckets (`Rolaficus/halo-runs`):** Stage 1–3a H200 training, checkpoint storage, and dataset hosting.
- **OpenRouter:** Frontier teacher trajectory synthesis for Stage 1 SFT and Stage 2 SDPG curation.

---

## 4. Limitations & Honest Ablation Notes

- On single-shot `pass@1` at `4096` tokens, Tri-Arch GRPO v3 showed mild CoT verbosity drift (`14/40` tasks truncated before finishing code, yielding `27.5% correct@1` vs `45.0%` for GRPO v2 at `6144` tokens on A100). With 2 turns of compiler/numerical/speedup feedback, Tri-Arch GRPO v3 surged to `65.0%` correct / `57.5%` `fast_1` / `1.684×` geomean.
- Both checkpoints (`grpo-v2/checkpoint-123` for single-shot and `grpo-v3/checkpoint-250` for multi-turn Tri-Arch) and all 4 JSON reports are preserved in `Rolaficus/halo-runs` and `competition/artifacts/`.

## Acknowledgment

AhmadSaeedZaidi confirmed the Halo Competition participant acknowledgment on 2026-12-12.
