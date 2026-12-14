# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius, openrouter, white-circle
- Team lead: @AhmadSaeedZaidi
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

Off-the-shelf 4B–8B VLMs fail on subtle vehicle-contact boundary discrimination (near-miss vs. crash) and produce high false-positive rates and schema violations on real-world dashcam clips. We post-trained `Qwen/Qwen3.5-4B` with Halo using BF16 LoRA VLM SFT (`recipes/trafficseek/qwen3_5_4b_sft_vlm_lora.yaml`) followed by Vision-SMPO preference optimization (`recipes/trafficseek/qwen3_5_4b_smpo_vlm_lora.yaml`) on physics-verified counterfactual BeamNG crash/near-miss pairs and real-world YouTube dashcam clips (`Rolaficus/trafficseek-v4-halo`).

## Result

Headline (`BeamNG Contact F1` on 114 counterfactual clips, 1× H100, `seed=42`, exact published checkpoint `Rolaficus/trafficseek-qwen3.5-4b-smpo-v4`): **`0.4390` → `0.7778` (`+0.3388 F1`)**, outperforming frontier API baselines GPT-5.4 (`0.7200`) and Claude-Sonnet-4.6 (`0.6197`) while raising out-of-domain DrivingVQA (`+12.0 pp`) and general-capability retention (`+8.75 pp`). Full write-up: [Rolaficus/trafficseek-vlm-writeup](https://huggingface.co/spaces/Rolaficus/trafficseek-vlm-writeup).

| Benchmark / Metric | Base (`Qwen3.5-4B`) | SFT v4 | **Published SMPO v4** | SDPG v5 Modal Ablation* |
|---|---:|---:|---:|---:|
| BeamNG Contact F1 (`n=114`) | 0.4390 | 0.7581 | **0.7778** | 0.7969 |
| BeamNG Contact Accuracy (`n=114`) | 0.5965 | 0.7368 | **0.7544** | 0.7719 |
| BeamNG Counterfactual Pair Consistency (`n=34`) | 0.2941 | 0.4706 | **0.5000** | 0.5588 |
| YouTube NFR-SAFE-1 Compliance (`n=106`) | 0.7075 | 0.9906 | **0.9906** | 1.0000 |
| YouTube Violation Macro-F1 (`n=106`) | 0.3019 | 0.4702 | **0.4826** | 0.5059 |
| YouTube False-Positive Accuracy (`n=106`) | 0.4340 | 0.8491 | **0.8585** | 0.8868 |
| DrivingVQA Out-of-Domain Accuracy (`n=200`) | 0.4400 | 0.5600 | **0.5600** | 0.5850 |
| General-Capability Retention (`n=80`) | 0.7625 | 0.8375 | **0.8500** | 0.8375 |

*\*SDPG v5 ablation logs are archived in `Rolaficus/trafficseek-v4-halo/evals_v4/`; manifest headline scores strictly report the published HF Hub SMPO v4 weights.*

## How to reproduce

```bash
hf download Rolaficus/trafficseek-v4-halo sft_test.jsonl eval_manifest.jsonl --repo-type dataset --local-dir /tmp/ts_eval
python recipes/trafficseek/eval_trafficseek.py   --model-path Rolaficus/trafficseek-qwen3.5-4b-smpo-v4   --sft-test-jsonl /tmp/ts_eval/sft_test.jsonl   --eval-manifest-jsonl /tmp/ts_eval/eval_manifest.jsonl   --drivingvqa-max-rows 200 --output-json /tmp/ts_eval/qwen35_4b_smpo_v4.json --seed 42
```

Runs on 1× H100 (~12 minutes per checkpoint).

## What it builds on

- `Qwen/Qwen3.5-4B`: https://huggingface.co/Qwen/Qwen3.5-4B
- White Circle Halo (`b33183caa566f75af85d7d9d71b53f28ac91bd47`): https://github.com/whitecircle/halo
- BeamNG.tech physics simulator & `WaltonFuture/DrivingVQA`

## Limits

Single deterministic seed (`seed=42`). Real-world YouTube violation Macro-F1 (`0.4826`) remains bounded by class imbalance and dashcam frame blur. SDPG v5 ablation weights remained on Modal volume, so we report and submit the publicly hosted SMPO v4 weights.

## Acknowledgment

- Rules read and accepted by: @AhmadSaeedZaidi, 2026-12-12
