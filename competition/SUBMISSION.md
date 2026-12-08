# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `white-circle`, `lovable`
- Team lead: `@AhmadSaeedZaidi`
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

We post-trained `google/gemma-4-E4B-it` with Halo using BF16 LoRA VLM SFT (`recipes/trafficseek/gemma4_e4b_sft_vlm_lora.yaml`) followed by Vision-SMPO preference optimization (`recipes/trafficseek/gemma4_e4b_smpo_vlm_lora.yaml`) on counterfactual BeamNG physics-verified crash/near-miss pairs and real-world YouTube dashcam traffic violation examples. Base `gemma-4-E4B-it` severely under-predicts crash contact (6.3% recall, 0.119 F1) and suffers high false-positive rates on real-world violations (48.1% FP accuracy); post-training lifts BeamNG Contact F1 by +0.568 and real-world YouTube Violation Macro-F1 by +0.209 while improving out-of-domain DrivingVQA accuracy.

## Result

Headline metric (`BeamNG Contact F1`, 114 counterfactual clips, 1× H100, `seed=42`): **0.1194 → 0.6875 (+0.5681 F1)**.

| Benchmark / Metric | Base (`gemma-4-E4B-it`) | SFT v4 | **SMPO v4 (Final)** |
|---|---:|---:|---:|
| BeamNG Contact F1 (`n=114`) | 0.1194 | 0.6935 | **0.6875** |
| BeamNG Contact Accuracy (`n=114`) | 0.4825 | 0.6667 | **0.6491** |
| BeamNG Counterfactual Pair Consistency (`n=34`) | 0.0294 | 0.4706 | **0.4118** |
| YouTube NFR-SAFE-1 Compliance (`n=106`) | 0.9528 | 0.9717 | **0.9906** |
| YouTube Violation Macro-F1 (`n=106`) | 0.2383 | 0.4163 | **0.4471** |
| YouTube False-Positive Accuracy (`n=106`) | 0.4811 | 0.7830 | **0.8208** |
| DrivingVQA Out-of-Domain Accuracy (`n=200`) | 0.4650 | 0.5400 | **0.5200** |

## How to reproduce

```bash
python recipes/trafficseek/eval_trafficseek.py --model google/gemma-4-E4B-it --seed 42
```

Runs on 1× H100 GPU (~12 minutes per model checkpoint).

## What it builds on

- `google/gemma-4-E4B-it`
- `whitecircle/halo` (base commit `b33183caa566f75af85d7d9d71b53f28ac91bd47`)
- DrivingVQA evaluation benchmark

## Limits

- Vision-SMPO trades a small drop in BeamNG counterfactual consistency (47.1% → 41.2%) for stronger real-world YouTube violation Macro-F1 (0.416 → 0.447) and false-positive accuracy (78.3% → 82.1%).
- Current manifest reports `seed=42`; 3-seed confirmation and public Hugging Face checkpoint/dataset publication are pending before flipping `final_review: true`.

## Acknowledgment

- Rules read and accepted by: `@AhmadSaeedZaidi`, 2026-12-09
