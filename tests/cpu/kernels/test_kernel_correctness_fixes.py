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
