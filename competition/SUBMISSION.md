# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-E4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius, openrouter, white-circle
- Team lead: @AhmadSaeedZaidi
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Base `google/gemma-4-E4B-it` severely under-predicts crash contact on subtle boundary clips (`0.1194` BeamNG F1, `2.9%` counterfactual pair consistency) and suffers `48.1%` false-positive accuracy on real-world YouTube dashcam clips. We post-trained `gemma-4-E4B-it` with Halo using BF16 LoRA VLM SFT (`recipes/trafficseek/gemma4_e4b_sft_vlm_lora.yaml`) on physics-verified counterfactual BeamNG crash/near-miss pairs and real-world YouTube dashcam clips (`Rolaficus/trafficseek-v4-halo`), plus a Stage-2 Vision-SMPO ablation (`recipes/trafficseek/gemma4_e4b_smpo_vlm_lora.yaml`).

## Result

Headline (`BeamNG Contact F1` on 114 counterfactual clips, 1× H100, `seed=42`, exact published checkpoint `Rolaficus/trafficseek-gemma4-e4b-sft-v4`): **`0.1194` → `0.6935` (`+0.5741 F1`)**, with `16×` higher counterfactual pair consistency (`2.9%` → `47.1%`), `+30.2 pp` YouTube false-positive accuracy, `+7.5 pp` DrivingVQA, and `+8.75 pp` general-capability retention. Full write-up: [Rolaficus/trafficseek-vlm-writeup](https://huggingface.co/spaces/Rolaficus/trafficseek-vlm-writeup).

| Benchmark / Metric | Base (`gemma-4-E4B-it`) | **Published SFT v4** | SMPO v4 Ablation* |
|---|---:|---:|---:|
| BeamNG Contact F1 (`n=114`) | 0.1194 | **0.6935** | 0.6875 |
| BeamNG Contact Accuracy (`n=114`) | 0.4825 | **0.6667** | 0.6491 |
| BeamNG Counterfactual Pair Consistency (`n=34`) | 0.0294 | **0.4706** | 0.4118 |
| YouTube NFR-SAFE-1 Compliance (`n=106`) | 0.9528 | **0.9717** | 0.9906 |
| YouTube Violation Macro-F1 (`n=106`) | 0.2383 | **0.4163** | 0.4471 |
| YouTube False-Positive Accuracy (`n=106`) | 0.4811 | **0.7830** | 0.8208 |
| DrivingVQA Out-of-Domain Accuracy (`n=200`) | 0.4650 | **0.5400** | 0.5200 |
| General-Capability Retention (`n=80`) | 0.7875 | **0.8750** | 0.8750 |

*\*SMPO v4 ablation logs are archived in `Rolaficus/trafficseek-v4-halo/evals_v4/`; manifest headline scores strictly report the published HF Hub SFT v4 weights.*

## How to reproduce

```bash
hf download Rolaficus/trafficseek-v4-halo sft_test.jsonl eval_manifest.jsonl --repo-type dataset --local-dir /tmp/ts_eval
python recipes/trafficseek/eval_trafficseek.py   --model-path Rolaficus/trafficseek-gemma4-e4b-sft-v4   --sft-test-jsonl /tmp/ts_eval/sft_test.jsonl   --eval-manifest-jsonl /tmp/ts_eval/eval_manifest.jsonl   --drivingvqa-max-rows 200 --output-json /tmp/ts_eval/gemma4_e4b_sft_v4.json --seed 42
```

Runs on 1× H100 (~12 minutes per checkpoint).

## What it builds on

- `google/gemma-4-E4B-it`: https://huggingface.co/google/gemma-4-E4B-it
- White Circle Halo (`b33183caa566f75af85d7d9d71b53f28ac91bd47`): https://github.com/whitecircle/halo
- BeamNG.tech physics simulator & `WaltonFuture/DrivingVQA`

## Limits

Single deterministic seed (`seed=42`). SFT v4 maximizes BeamNG F1 (`0.6935`), counterfactual consistency (`47.1%`), and DrivingVQA (`54.0%`), whereas SMPO v4 further lifts real-world YouTube Macro-F1 (`0.4471`) and false-positive accuracy (`82.1%`).

## Acknowledgment

- Rules read and accepted by: @AhmadSaeedZaidi, 2026-12-12
