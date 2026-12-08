"""Regression & unit tests for Halo kernel correctness & numerical safety fixes."""

from __future__ import annotations

import os
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_ensure_fa4_kernel_cache_env_overrides_blank_env_vars(monkeypatch) -> None:
    """Blank or whitespace env vars (e.g. from --env-file) must default to '1' instead of staying empty."""
    from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env  # noqa: PLC0415

    monkeypatch.setenv("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "   ")
    monkeypatch.setenv("CUTE_DSL_ENABLE_TVM_FFI", "")
    monkeypatch.delenv("LIGER_KERNEL_IMPL_ROPE", raising=False)
    monkeypatch.delenv("LIGER_KERNEL_BACKEND_ROPE", raising=False)

    ensure_fa4_kernel_cache_env()

    assert os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"] == "1"
    assert os.environ["CUTE_DSL_ENABLE_TVM_FFI"] == "1"

    # Explicit non-empty values (e.g. "0") must still be respected.
    monkeypatch.setenv("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "0")
    ensure_fa4_kernel_cache_env()
    assert os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"] == "0"


def test_sequence_logprobs_ignores_nan_at_masked_positions() -> None:
    """NaN logits at LABEL_IGNORE_INDEX positions must not poison sequence_logprobs or its gradients."""
    import torch  # noqa: PLC0415

    from halo.kernels.logprobs import LABEL_IGNORE_INDEX, sequence_logprobs  # noqa: PLC0415

    torch.manual_seed(0)
    logits = torch.randn(2, 5, 8, requires_grad=True)
    labels = torch.tensor([[1, 2, LABEL_IGNORE_INDEX, 3, 4], [0, LABEL_IGNORE_INDEX, 1, 2, LABEL_IGNORE_INDEX]])

    # Inject NaN into a logit position whose next-token target is LABEL_IGNORE_INDEX (pos 1 for row 0, pos 0 for row 1).
    corrupted = logits.detach().clone()
    corrupted[0, 1, :] = float("nan")
    corrupted[1, 0, :] = float("nan")
    corrupted.requires_grad_(True)

    # Compare against clean logits where ignored positions have arbitrary finite values.
    clean = logits.detach().clone().requires_grad_(True)
    seq_lp_clean = sequence_logprobs(clean, labels)
    seq_lp_clean.sum().backward()

    seq_lp = sequence_logprobs(corrupted, labels)
    assert torch.isfinite(seq_lp).all()
    assert torch.allclose(seq_lp, seq_lp_clean, atol=1e-6)

    seq_lp.sum().backward()
    assert corrupted.grad is not None
    assert clean.grad is not None
    assert torch.allclose(corrupted.grad[0, 0], clean.grad[0, 0], atol=1e-6)
    assert torch.allclose(corrupted.grad[0, 2], clean.grad[0, 2], atol=1e-6)
    assert torch.allclose(corrupted.grad[1, 1], clean.grad[1, 1], atol=1e-6)


def test_masked_softmax_backward_guards_masked_upstream_nans() -> None:
    """d_scores store must gate on allowed > 0 so NaN/inf upstream gradients at masked positions yield 0.0."""
    src = (REPO_ROOT / "halo" / "kernels" / "masked_softmax.py").read_text(encoding="utf-8")
    assert "tl.where(allowed > 0, probs * (upstream - tl.load(delta_ptr + row)) * scale, 0.0)" in src
