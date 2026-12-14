# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius, openrouter, white-circle
- Team lead: @AhmadSaeedZaidi
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Base `mistralai/Ministral-3-8B-Instruct-2512-BF16` achieves only `0.1739` BeamNG Contact F1 (`8.8%` counterfactual pair consistency) and fails JSON/rule compliance on nearly half of real-world dashcam clips (`54.7%` NFR-SAFE-1). We post-trained it with Halo using BF16 LoRA VLM SFT (`recipes/trafficseek/ministral3_8b_sft_vlm_lora.yaml`) on counterfactual BeamNG physics-verified crash/near-miss pairs and real-world YouTube dashcam clips (`Rolaficus/trafficseek-v4-halo`), plus a Stage-2 Vision-SMPO ablation (`recipes/trafficseek/ministral3_8b_smpo_vlm_lora.yaml`).

## Result

Headline (`BeamNG Contact F1` on 114 counterfactual clips, 1× H100, `seed=42`, exact published checkpoint `Rolaficus/trafficseek-ministral3-8b-sft-v4`): **`0.1739` → `0.6981` (`+0.5242 F1`)**, with `100.0%` YouTube NFR-SAFE-1 compliance, `47.1%` counterfactual pair consistency (`5.3×` base), `+7.5 pp` DrivingVQA, and `95.0%` general-capability retention. Full write-up: [Rolaficus/trafficseek-vlm-writeup](https://huggingface.co/spaces/Rolaficus/trafficseek-vlm-writeup).

| Benchmark / Metric | Base (`Ministral-3-8B`) | **Published SFT v4** | SMPO v4 Ablation* |
|---|---:|---:|---:|
| BeamNG Contact F1 (`n=114`) | 0.1739 | **0.6981** | 0.7218 |
| BeamNG Contact Accuracy (`n=114`) | 0.5000 | **0.7193** | 0.6754 |
| BeamNG Counterfactual Pair Consistency (`n=34`) | 0.0882 | **0.4706** | 0.3529 |
| YouTube NFR-SAFE-1 Compliance (`n=106`) | 0.5472 | **1.0000** | 1.0000 |
| YouTube Violation Macro-F1 (`n=106`) | 0.2254 | **0.3369** | 0.3854 |
| YouTube False-Positive Accuracy (`n=106`) | 0.3585 | **0.6038** | 0.8208 |
| DrivingVQA Out-of-Domain Accuracy (`n=200`) | 0.4500 | **0.5250** | 0.5150 |
| General-Capability Retention (`n=80`) | 0.8500 | **0.9500** | 0.9000 |

*\*SMPO v4 ablation logs are archived in `Rolaficus/trafficseek-v4-halo/evals_v4/`; manifest headline scores strictly report the published HF Hub SFT v4 weights.*

## How to reproduce

```bash
hf download Rolaficus/trafficseek-v4-halo sft_test.jsonl eval_manifest.jsonl --repo-type dataset --local-dir /tmp/ts_eval
python recipes/trafficseek/eval_trafficseek.py   --model-path Rolaficus/trafficseek-ministral3-8b-sft-v4   --sft-test-jsonl /tmp/ts_eval/sft_test.jsonl   --eval-manifest-jsonl /tmp/ts_eval/eval_manifest.jsonl   --drivingvqa-max-rows 200 --output-json /tmp/ts_eval/ministral3_8b_sft_v4.json --seed 42
```

Runs on 1× H100 (~15 minutes per checkpoint).

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`: https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16
- White Circle Halo (`b33183caa566f75af85d7d9d71b53f28ac91bd47`): https://github.com/whitecircle/halo
- BeamNG.tech physics simulator & `WaltonFuture/DrivingVQA`

## Limits

Single deterministic seed (`seed=42`). SFT v4 maximizes counterfactual consistency (`47.1%`), BeamNG accuracy (`71.9%`), DrivingVQA (`52.5%`), and general retention (`95.0%`), whereas SMPO v4 trades counterfactual consistency for higher real-world false-positive accuracy (`82.1%`).

## Acknowledgment

- Rules read and accepted by: @AhmadSaeedZaidi, 2026-12-12
