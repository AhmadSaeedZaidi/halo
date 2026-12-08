# Kernel Correctness & Numerical Safety Fixes (Correctness Track)

This document tracks **correctness, NaN-safety, device-dispatch, and
environment-handling fixes** in `halo/kernels/` on the `ft-inkling` branch.
Performance optimizations are tracked separately in
[`kernel-optimizations.md`](./kernel-optimizations.md).

## Verified Results Summary

| # | File | Symbol | Bug Class | Before (Verified) | After (Verified) | Env |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `halo/kernels/masked_softmax.py` | `_softmax_backward_kernel` | NaN propagation | `6,080` NaNs in `d_scores` when masked `upstream` contains NaN (`H=4, Q=32, K=64`) | **`0` NaNs** (`max_abs_err = 0.0`) | H100 |
| 2 | `halo/kernels/logprobs.py` | `sequence_logprobs` | NaN propagation | `NaN` sequence sum when `LABEL_IGNORE_INDEX` positions carry `NaN`/`-inf` logits | **Finite**, bit-identical to clean logits (`atol=1e-6`) | CPU / PyTorch |
| 3 | `halo/kernels/hub_kernel_dispatch.py` | `ensure_device_aware_kernel_dispatch` | Device dispatch | `base_detects_cpu_kwargs = False` (dispatches CUDA hub kernel on CPU `kwargs` tensor) | **`opt_detects_cpu_kwargs = True`**, CUDA `kwargs` still uses CUDA | H100 |
| 4 | `halo/kernels/jit_cache.py` | `ensure_fa4_kernel_cache_env` | Blank env var | `--env-file` blank `VAR=` leaves FA4 cache / TVM-FFI unset | Defaults blank/whitespace to `"1"`, preserves explicit `"0"` | CPU / pytest |

---

## Detailed Notes

### 1. Guarding Masked Upstream Gradients in `masked_softmax._softmax_backward_kernel`

- **File:** `halo/kernels/masked_softmax.py`
- **Root Cause:** `_softmax_backward_kernel` computed `probs * (upstream - tl.load(delta_ptr + row)) * scale` unconditionally for all `keys < n_keys`. At masked-out positions (`allowed == 0`, `probs == 0.0`), any `NaN` or `inf` in `upstream` evaluates to `0.0 * NaN == NaN` under IEEE-754.
- **Fix:** Gate the store expression with `tl.where(allowed > 0, probs * (upstream - tl.load(delta_ptr + row)) * scale, 0.0)`, matching the forward `probs` mask with zero extra HBM loads.
- **H100 Verification:** On causal `H=4, Q=32, K=64` with `NaN` in masked `upstream` positions, `baseline_nan_count = 6,080` dropped to **`fixed_nan_count = 0`** (`max_abs_err = 0.0`).

### 2. Preventing NaN Leak from Ignored Positions in `logprobs.sequence_logprobs`

- **File:** `halo/kernels/logprobs.py`
- **Root Cause:** `sequence_logprobs` computed `(logps * mask).sum(dim=-1)`. When an ignored token (`LABEL_IGNORE_INDEX = -100`) has `NaN` or `-inf` logits, `logps * mask` evaluates `NaN * False == NaN`, poisoning the entire sequence log-prob sum.
- **Fix:** Replace `(logps * mask).sum(dim=-1)` with `logps.masked_fill(~mask, 0.0).sum(dim=-1)`, matching `selective_logprobs` in the same module.
- **Verification:** `test_sequence_logprobs_ignores_nan_at_masked_positions` confirms finite `sequence_logprobs` and exact match (`atol=1e-6`) against clean logits on both forward outputs and all non-ignored token gradients.

### 3. Scanning `kwargs` Tensors in `hub_kernel_dispatch.ensure_device_aware_kernel_dispatch`

- **File:** `halo/kernels/hub_kernel_dispatch.py`
- **Root Cause:** `device_aware` inspected only positional `args` (`next((a for a in args if isinstance(a, torch.Tensor)), None)`). Calls passing all tensors via keyword arguments resolved `tensor = None` and bypassed the non-CUDA fallback check.
- **Fix:** When positional `args` contain no `torch.Tensor`, scan `kwargs.values()` for the first `torch.Tensor` before evaluating `tensor.device.type != "cuda"`.
- **H100 Verification:** `base_detects_cpu_kwargs = False` → `opt_detects_cpu_kwargs = True`, `opt_cuda_kwargs_uses_cuda = True`, `opt_detects_cpu_pos = True`.

### 4. Handling Blank Env Vars in `jit_cache.ensure_fa4_kernel_cache_env`

- **File:** `halo/kernels/jit_cache.py`
- **Root Cause:** `ensure_fa4_kernel_cache_env` used `os.environ.setdefault(...)` for `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED` and `CUTE_DSL_ENABLE_TVM_FFI`. Container `--env-file` exports can set blank values (`VAR=` or whitespace), which `setdefault` leaves empty.
- **Fix:** Match `anchor_jit_cache_dir` by checking `if not os.environ.get(var, "").strip(): os.environ[var] = "1"`, while still respecting explicit non-empty overrides such as `"0"`.
- **Verification:** `test_ensure_fa4_kernel_cache_env_overrides_blank_env_vars` passes.

---

## Verification

```bash
pytest tests/cpu/kernels/test_kernel_correctness_fixes.py
ruff check halo/kernels/hub_kernel_dispatch.py halo/kernels/jit_cache.py \
  halo/kernels/logprobs.py halo/kernels/masked_softmax.py \
  tests/cpu/kernels/test_kernel_correctness_fixes.py
```
