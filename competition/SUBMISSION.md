# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, white-circle
- Team lead: @AhmadSaeedZaidi
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

In `recipes/inkling_cuda/`, we hardened the KernelBench execution oracle (`kernel_verifier.py`, `perturbation_gate.py`, `audit_custom_kernels.py`, `p5_eval_and_audit_r5.py`) to eliminate precision mismatch (`INKLING_ALLOW_TF32=1`: TF32 GEMM vs cuBLAS-TF32, strict IEEE FP32 non-GEMM), catch omitted-parameter/buffer bugs via multi-distribution perturbation checks, audit pure-custom vs PyTorch-delegated kernels, and eliminate 4k truncation via symmetric `6144 + up to 2x2048` tail continuation. After our forensic audit exposed catastrophic forgetting (`0.8704x`–`0.9434x` geomean) and AGPL-3.0 training-data contamination in earlier runs, we branched cleanly from `thinkingmachines/Inkling-2-Mini` (0 AGPL-3.0 rows, 0 holdout overlap) with Halo `self_distill.py` (`SDFT-v5`, 16 steps on 33 live-verified Hopper CuTe + Triton replay trajectories) followed by Halo `grpo/offline.py` (`GRPO/DAPO-v5`, 28 steps on 16 multi-turn Attempt-Ledger RLVR groups). Against the symmetric Base `6144+tail` control on 1x H200, Round 5 delivers stronger single-shot and 3-turn `fast_1`/`fast_1.2`, a `+12.5 pp` gain on Matmul `fast_1`, and higher GEMM/TC pure-custom mean speedup while staying fully Apache-2.0.

## Result

Headline (`fast_1` on 40 held-out `ScalingIntelligence/KernelBench@423217d9` L1/L2 tasks, 1x NVIDIA H200 `sm_90a`, greedy decoding, symmetric `6144+tail`, matched-precision + perturbation gate, `seed=42`, `repeats=3` interleaved `do_bench`): **`57.5%` (symmetric Base `eval_base_6144_tail`) → `60.0%` (Round 5 `eval_grpo_v5_gemm_cute`)** (`+2.5 pp`, #1 of 6 arms). Full write-up: [Rolaficus/inkling2-mini-hopper-cute-writeup](https://huggingface.co/spaces/Rolaficus/inkling2-mini-hopper-cute-writeup).

- Turn-1 (`pass@1`, symmetric `6144+tail`): compile `97.5%` → `97.5%`; correct `92.5%` → `87.5%`; `fast_1` `40.0%` → **`45.0%`**; `fast_1.2` `22.5%` → **`32.5%`**; mean `1.8441x` → `1.6999x`; geomean `0.8972x` → **`0.9542x`**.
- Turn-3 Final (symmetric `6144+tail`): compile `100.0%` → `100.0%`; correct `100.0%` → `100.0%`; `fast_1` `57.5%` → **`60.0%`**; `fast_1.2` `37.5%` → **`40.0%`**; mean `2.133x` → `1.9155x`; geomean `1.1378x` → `1.0954x`.
- 3-way operator partition (symmetric): Matmul (`n=16`) `fast_1` `18.75%` → **`31.25%`**, geomean `0.7236x` → **`0.7252x`**; Conv (`n=13`) `fast_1` `76.92%` → `69.23%`, `fast_1.2` `61.54%` → **`69.23%`**, geomean `1.2623x` → `1.1881x`; Non-TC (`n=11`) `fast_1` `90.91%` → `90.91%`, geomean `1.944x` → `1.8133x`.
- Custom-Kernel Purity Audit (symmetric): pure-custom count `27` → `27`, pure-custom `fast_1` count `12` → `12`, GEMM/TC pure-custom mean `0.7609x` → **`0.7914x`**.
- Strict IEEE FP32 Audit (`INKLING_ALLOW_TF32=0`, `rtol=atol=1e-4`, symmetric): correct `62.5%` → `62.5%` (tied #1), `fast_1` `55.0%` → `55.0%` (tied #1), `fast_1.2` `35.0%` → `27.5%`, mean `2.0377x` → `1.6866x`, geomean `1.722x` → `1.4869x`.
- Historical comparison: vs Base strict `4096` (`97.5%` → `100.0%` correct, `35.0%` → `40.0%` `fast_1.2`); vs legacy Stage 1–4 checkpoints on the identical H200 oracle (`0.9434x` GRPO v3, `0.9357x` SFT v3, `0.8704x` GRPO v4 → `1.0954x` Round 5 geomean).

## How to reproduce

```bash
python scripts/training/grpo/offline.py recipes/inkling_cuda/inkling2_mini_grpo_v5_gemm_cute_h200.yaml --report_to=none
```

Needs 1 GPU on `NVIDIA H200` (`~15` minutes end-to-end for SDFT-v5 + merge + GRPO-v5; public weights at `Rolaficus/inkling2-mini-cuda-hopper-v5` and full datasets/evals/trajectories at `Rolaficus/inkling2-mini-hopper-cute-rlvr-v5`).

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (Apache-2.0 base model): https://huggingface.co/thinkingmachines/Inkling-2-Mini
- White Circle Halo (v1.3.0 training framework): https://github.com/whitecircle/halo
- `ScalingIntelligence/KernelBench` (pinned SHA `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`): https://github.com/ScalingIntelligence/KernelBench
- NVIDIA CUTLASS / CuTe 4.x (BSD-3-Clause): https://github.com/NVIDIA/cutlass
- OpenAI Triton compiler: https://github.com/triton-lang/triton

## Limits

Raw Turn-3 geomean (`1.0954x` vs `1.1378x`) and mean (`1.9155x` vs `2.133x`) trail symmetric Base because Base delegates `L1_68` and `L1_3` directly to PyTorch cuDNN/cuBLAS while Round 5 emits custom Triton kernels; Turn-1 correctness (`87.5%` vs `92.5%`), Conv `fast_1` (`69.23%` vs `76.92%`), and Strict FP32 `fast_1.2` (`27.5%` vs `35.0%`) also trail symmetric Base. Round 5 deliberated about CuTe/CUTLASS in `45/96` reasoning traces but emitted Triton on `91/96` turns (`0/96` emitted CuTe C++/DSL), indicating more multi-turn CuTe RLVR groups are needed to cross the greedy syntax-switch threshold. We did not evaluate Level 3 full-model tasks in Round 5 holdout.

## Acknowledgment

- Rules read and accepted by: @AhmadSaeedZaidi, 2026-12-12
