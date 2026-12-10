"""Fused RMSNorm and SwiGLU kernels for Muse Glimmer, applied independently of ``use_liger_kernel``.

Muse Glimmer's reference configs set ``use_liger_kernel: false`` because its composite head applies custom logit scaling
and softcapping. Without fused layer kernels, its 208 ``MuseGlimmerTextCenteredRMSNorm`` sandwich norms (doubled under
gradient checkpointing) and 52 ``MuseGlimmerTextMLP`` SwiGLU blocks run eager PyTorch ops, accounting for >25% of
single-GPU Hopper step time and >200k kernel launches per 100 steps.
"""

from __future__ import annotations

import torch
from liger_kernel.transformers import LigerRMSNorm
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.models.gradient_checkpointing import patch_layer_forward

UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_TEXT_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward

_GLU_MUL_ATTR = "_halo_muse_glimmer_glu_mul"
_GLU_PROBED_ATTR = "_halo_muse_glimmer_glu_probed"
_LIGER_INIT_ATTR = "_halo_muse_glimmer_liger_init"


def _init_liger_rms_attrs(module: torch.nn.Module, *, offset: float) -> None:
    eps = getattr(module, "eps", None)
    if eps is None:
        eps = getattr(module, "variance_epsilon", 1e-6)
    module.variance_epsilon = eps
    module.offset = offset
    module.casting_mode = "gemma"
    module.in_place = False
    module.row_mode = None
    setattr(module, _LIGER_INIT_ATTR, True)


def _centered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused ``x * rsqrt(mean(x^2) + eps) * (1 + w)`` in fp32 (Gemma mode, non-in-place for sandwich norms)."""
    if not hidden_states.is_cuda or getattr(self, "weight", None) is None:
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, hidden_states)
    if not getattr(self, _LIGER_INIT_ATTR, False):
        _init_liger_rms_attrs(self, offset=1.0)
    return LigerRMSNorm.forward(self, hidden_states)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused ``x * rsqrt(mean(x^2) + eps) * w`` in fp32 when weighted; eager fallback for weightless norms."""
    if (
        not hidden_states.is_cuda
        or getattr(self, "weight", None) is None
        or not getattr(self, "with_scale", True)
    ):
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    if not getattr(self, _LIGER_INIT_ATTR, False):
        _init_liger_rms_attrs(self, offset=0.0)
    return LigerRMSNorm.forward(self, hidden_states)


def _text_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Fused ``down_proj(silu(gate_proj(x)) * up_proj(x))`` via Halo's Triton GLU kernel."""
    if not getattr(self, _GLU_PROBED_ATTR, False):
        setattr(self, _GLU_MUL_ATTR, resolve_fused_glu_mul(getattr(self, "act_fn", None)))
        setattr(self, _GLU_PROBED_ATTR, True)
    mul_fn = getattr(self, _GLU_MUL_ATTR, None)
    if mul_fn is None or not x.is_cuda:
        return UPSTREAM_TEXT_MLP_FORWARD(self, x)
    return self.down_proj(mul_fn(self.gate_proj(x), self.up_proj(x)))


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered.forward is not _centered_rms_norm_forward:
        patch_layer_forward(centered, _centered_rms_norm_forward)

    rms = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if rms.forward is not _rms_norm_forward:
        patch_layer_forward(rms, _rms_norm_forward)

    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP
    if mlp.forward is not _text_mlp_forward:
        patch_layer_forward(mlp, _text_mlp_forward)
