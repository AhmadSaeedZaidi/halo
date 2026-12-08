# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `white-circle`, `lovable`
- Team lead: `@AhmadSaeedZaidi`
- Branch of the public fork that holds the final code: `ft-mistral`

## What changed and why

We post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` with Halo using BF16 LoRA VLM SFT (`recipes/trafficseek/ministral3_8b_sft_vlm_lora.yaml`) followed by Vision-SMPO preference optimization (`recipes/trafficseek/ministral3_8b_smpo_vlm_lora.yaml`) on counterfactual BeamNG physics-verified crash/near-miss pairs and real-world YouTube dashcam traffic violation examples. Post-training lifts BeamNG Contact F1 from 0.174 to 0.722 (+0.548), eliminates YouTube JSON/rule formatting failures (54.7% → 100.0% NFR-SAFE-1), more than doubles false-positive accuracy (35.8% → 82.1%), and improves out-of-domain DrivingVQA accuracy (+6.5 pts).

## Result

Headline metric (`BeamNG Contact F1`, 114 counterfactual clips, 1× H100, `seed=42`): **0.1739 → 0.7218 (+0.5479 F1)**.

| Benchmark / Metric | Base (`Ministral-3-8B`) | SFT v4 | **SMPO v4 (Final)** |
|---|---:|---:|---:|
| BeamNG Contact F1 (`n=114`) | 0.1739 | 0.6981 | **0.7218** |
| BeamNG Contact Accuracy (`n=114`) | 0.5000 | 0.7193 | **0.6754** |
| BeamNG Counterfactual Pair Consistency (`n=34`) | 0.0882 | 0.4706 | **0.3529** |
| YouTube NFR-SAFE-1 Compliance (`n=106`) | 0.5472 | 1.0000 | **1.0000** |
| YouTube Violation Macro-F1 (`n=106`) | 0.2254 | 0.3369 | **0.3854** |
| YouTube False-Positive Accuracy (`n=106`) | 0.3585 | 0.6038 | **0.8208** |
| DrivingVQA Out-of-Domain Accuracy (`n=200`) | 0.4500 | 0.5250 | **0.5150** |

## How to reproduce

```bash
python recipes/trafficseek/eval_trafficseek.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 42
```

Runs on 1× H100 GPU (~15 minutes per model checkpoint).

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- `whitecircle/halo` (base commit `b33183caa566f75af85d7d9d71b53f28ac91bd47`)
- DrivingVQA evaluation benchmark

## Limits

- Current manifest reports `seed=42`; 3-seed confirmation and public Hugging Face checkpoint/dataset publication are pending before flipping `final_review: true`.

## Acknowledgment

- Rules read and accepted by: `@AhmadSaeedZaidi`, 2026-12-09
