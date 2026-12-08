# Halo Optimization Submission — `opt-gpt-oss`

**Branch:** `opt-gpt-oss`  
**Track:** `opt-gpt-oss` (Category: `data-processing`; also improves `tokenization`)  
**Model:** `openai/gpt-oss-20b` (`rev 6cee5e81ee83917806bbde320786a8fb61efebee`)  
**Base Commit:** `b33183caa566f75af85d7d9d71b53f28ac91bd47`  
**Measured Head Commit:** `ea331c92121179999627b1587d9ace577bc827d4`

## Summary

We optimize Halo's CPU data-preparation pipeline (batched Rust fast-tokenizer dispatch and vectorized Arrow/packing construction) to deliver **1.632× (+63.2%)** higher end-to-end data-processing throughput and **1.349× (+34.9%)** higher tokenization throughput on 16 pinned CPUs, with bit-identical `input_ids` and `seq_lengths` digests verified across all 3 cold repeats by Halo's official `compare.py` harness.

## Official `compare.py run` Results (`--repeats 3`, HF Jobs `cpu-xl`, CPUs 0–15)

| Reference Row | Metric | Base (`b33183caa566`) | Head (`ea331c921211`) | Speedup | Checks |
|---|---|---:|---:|---:|---|
| **`gpt-oss-20b-data-processing-cpu16`** | `rows/s` | `1,893.2` | **`3,090.6`** | **`1.632×` (+63.2%)** | `inputs ok, batch_digests ok, cold_launches ok, whole_launch ok` |
| **`gpt-oss-20b-tokenization-cpu16`** | `text-tokens/s` | `2,867,536.3` | **`3,868,132.5`** | **`1.349×` (+34.9%)** | `inputs ok, batch_digests ok, cold_launches ok, whole_launch ok` |

Per-repeat median launch wall time dropped from `72.6s` → `52.3s` (`-20.3s` saved/launch) on data processing and `53.2s` → `44.9s` (`-8.3s` saved/launch) on tokenization. Full `compare.py` JSON artifacts are archived in `competition/artifacts/opt-gpt-oss/`.

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 \
  --base b33183caa566f75af85d7d9d71b53f28ac91bd47 --repeats 3

python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 \
  --base b33183caa566f75af85d7d9d71b53f28ac91bd47 --repeats 3
```
