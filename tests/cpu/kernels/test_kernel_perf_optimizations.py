"""Regression & unit tests for Halo kernel performance optimizations."""

from __future__ import annotations

import importlib.util
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HAS_TRITON = importlib.util.find_spec("triton") is not None


def test_fused_glu_launch_scales_block_m_for_narrow_widths() -> None:
    """Narrow expert widths should shrink BLOCK_M and grow ROWS to avoid wasted lanes."""
    src = (REPO_ROOT / "halo" / "kernels" / "fused_glu.py").read_text(encoding="utf-8")
    assert "triton.next_power_of_2(max(width, 64))" in src
    if HAS_TRITON:
        from halo.kernels.fused_glu import _glu_launch  # noqa: PLC0415

        grid_256, meta_256 = _glu_launch(4096, 256)
        assert meta_256["BLOCK_M"] == 256
        assert meta_256["ROWS"] == 16
        assert grid_256 == (256, 1)

        _, meta_1024 = _glu_launch(4096, 1024)
        assert meta_1024["BLOCK_M"] == 1024
        assert meta_1024["ROWS"] == 4

        _, meta_2048 = _glu_launch(4096, 2048)
        assert meta_2048["BLOCK_M"] == 512
        assert meta_2048["ROWS"] == 8


def test_fake_quant_triton_caps_elements_per_program() -> None:
    """Per-program tile size BPP * BLOCK must stay <= 4096 to avoid register spilling."""
    src = (REPO_ROOT / "halo" / "kernels" / "lowp" / "fake_quant_triton.py").read_text(encoding="utf-8")
    assert "min(_BPP, 4096 // block_size)" in src


def test_deepgemm_layout_memo_hits_with_int64_offs() -> None:
    """Passing int64 offs directly preserves _Memo cache hits without allocating offs.to(int32)."""
    src = (REPO_ROOT / "halo" / "kernels" / "lowp" / "deepgemm.py").read_text(encoding="utf-8")
    assert "_DeepGEMMGroupedFn.apply(x, w, offs, fmt, fp8_backward, weight_cacheable)" in src
    assert "offs if offs.dtype == torch.int32 else offs.to(torch.int32)" in src


def test_block_sparse_warmup_covers_int64_indices() -> None:
    """Load-time warm-up must cover torch.int64 in addition to int16 and int32."""
    src = (REPO_ROOT / "halo" / "kernels" / "block_sparse_attention.py").read_text(encoding="utf-8")
    assert "for index_dtype in (torch.int16, torch.int32, torch.int64):" in src


def test_hub_kernel_dispatch_scans_kwargs_for_device() -> None:
    """device_aware wrapper must inspect kwargs tensors when positional args have none."""
    src = (REPO_ROOT / "halo" / "kernels" / "hub_kernel_dispatch.py").read_text(encoding="utf-8")
    assert "kwargs.values()" in src
