# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-4B`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `white-circle`, `lovable`
- Team lead: `@AhmadSaeedZaidi`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

We post-trained `Qwen/Qwen3.5-4B` using Halo across a 3-stage multimodal curriculum: (1) BF16 LoRA VLM SFT (`recipes/trafficseek/qwen3_5_4b_sft_vlm_lora.yaml`) on counterfactual BeamNG physics-verified crash vs. near-miss pairs plus real-world YouTube dashcam traffic violation examples, (2) Vision-SMPO preference optimization (`recipes/trafficseek/qwen3_5_4b_smpo_vlm_lora.yaml`) to reduce false-positive contact/violation hallucinations, and (3) SDPG-OPD self-distillation (`qwen3_5_4b_sdpg_v5`) to sharpen structured rule citations and counterfactual consistency without catastrophic forgetting.

## Result

Headline metric (`BeamNG Contact F1`, 114 counterfactual clips, 1× H100, `seed=42`): **0.4390 → 0.7969 (+0.3579 F1)**.

| Benchmark / Metric | Base (`Qwen/Qwen3.5-4B`) | SFT v4 | SMPO v4 | **SDPG v5 (Final)** |
|---|---:|---:|---:|---:|
| BeamNG Contact F1 (`n=114`) | 0.4390 | 0.7581 | 0.7778 | **0.7969** |
| BeamNG Contact Accuracy (`n=114`) | 0.5965 | 0.7368 | 0.7544 | **0.7719** |
| BeamNG Counterfactual Pair Consistency (`n=34`) | 0.2941 | 0.4706 | 0.5000 | **0.5588** |
| YouTube NFR-SAFE-1 Compliance (`n=106`) | 0.7075 | 0.9906 | 0.9906 | **1.0000** |
| YouTube Violation Macro-F1 (`n=106`) | 0.3019 | 0.4702 | 0.4826 | **0.5059** |
| YouTube False-Positive Accuracy (`n=106`) | 0.4340 | 0.8491 | 0.8585 | **0.8868** |
| DrivingVQA Out-of-Domain Accuracy (`n=200`) | 0.4400 | 0.5600 | 0.5600 | **0.5850** |

## How to reproduce

```bash
python recipes/trafficseek/eval_trafficseek.py --model Qwen/Qwen3.5-4B --seed 42
```

Runs on 1× H100 GPU (~12 minutes per model checkpoint).

## What it builds on

- `Qwen/Qwen3.5-4B`
- `whitecircle/halo` (base commit `b33183caa566f75af85d7d9d71b53f28ac91bd47`)
- DrivingVQA evaluation benchmark

## Limits

- Current manifest reports `seed=42` single-seed results; 3-seed confirmation and public Hugging Face checkpoint/dataset publication are pending before flipping `final_review: true`.

## Acknowledgment

- Rules read and accepted by: `@AhmadSaeedZaidi`, 2026-12-09
