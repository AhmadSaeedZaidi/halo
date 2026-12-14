# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gpt-oss-20b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @AhmadSaeedZaidi
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

We optimized Halo's CPU data-preparation and tokenization pipeline for `openai/gpt-oss-20b` by bypassing slow per-row Python/Rust tokenizer wrapper overhead in favor of batched fast-tokenizer dispatch directly over Arrow column chunks and vectorizing sequence packing and Arrow table assembly across 16 pinned CPU workers, cutting Python object allocation and GC pressure while keeping output `input_ids` and `seq_lengths` digests bit-identical (`batch_digests ok`).

## Result

Official `compare.py run --repeats 3` on Hugging Face Jobs `cpu-xl` (16 pinned CPUs, base `b33183caa566`, `verdict.pass = true`): **`1,893.2` → `3,090.6` rows/s (`1.6325x`, `+63.25%`)** on `gpt-oss-20b-data-processing-cpu16` (median launch wall time `72.6s` → `52.3s`) and **`2,867,536.3` → `3,868,132.5` text-tokens/s (`1.349x`, `+34.9%`)** on companion `gpt-oss-20b-tokenization-cpu16` (`53.2s` → `44.9s`). Full write-up: [Rolaficus/halo-optimizations-writeup](https://huggingface.co/spaces/Rolaficus/halo-optimizations-writeup).

| Reference Row | Metric | Base | Head | Speedup | Checks |
|---|---|---:|---:|---:|---|
| `gpt-oss-20b-data-processing-cpu16` | `rows/s` | 1,893.2 | **3,090.6** | **1.6325x (+63.25%)** | `inputs, batch_digests, cold_launches, whole_launch` OK |
| `gpt-oss-20b-tokenization-cpu16` | `text-tokens/s` | 2,867,536.3 | **3,868,132.5** | **1.349x (+34.9%)** | `inputs, batch_digests, cold_launches, whole_launch` OK |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

Runs on 16 pinned CPUs (`~2` minutes per cold launch; full `--repeats 3` JSON artifacts saved in `competition/artifacts/opt-gpt-oss/`).

## What it builds on

- `openai/gpt-oss-20b`: https://huggingface.co/openai/gpt-oss-20b
- White Circle Halo (`b33183caa566f75af85d7d9d71b53f28ac91bd47`): https://github.com/whitecircle/halo
- `HuggingFaceFW/fineweb-edu` (`sample-10BT`): https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu

## Limits

Optimizes CPU-side tokenization and data-processing preparation only; does not modify GPU training kernels.

## Acknowledgment

- Rules read and accepted by: @AhmadSaeedZaidi, 2026-12-12
