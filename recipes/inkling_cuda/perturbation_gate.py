"""Perturbation gate: detect candidates that silently drop a term the reference computes.

The numeric oracle asks one question: does the candidate output match the
reference within a tolerance? That question cannot detect a candidate that
omits a term -- an ignored bias, a skipped normalisation, an unread weight --
so long as the dropped term is small relative to the tolerance. Lowering the
tolerance narrows the window but never closes it, because a dropped term can
be arbitrarily small.

This gate asks an orthogonal question: for every parameter of the reference
model, if that parameter changes, does the candidate output change? A
candidate that never reads a parameter produces an unchanged output when that
parameter is perturbed, while the reference output moves. The check is
tolerance-independent: it fails on the shape of the computation, not on its
precision. An omitted bias is caught at 1e-2 and at 1e-4 alike.

Cost: one reference forward and one candidate forward per live parameter per
task -- the same forwards the numeric oracle already performs. No GPU time
beyond the evaluation itself.

Wiring: eval_kernelbench.py copies this module into the per-task temp dir
alongside ref_model.py and kernel_candidate.py, and the oracle folds the
result into correct_ok.
"""

from __future__ import annotations

import torch


def _perturb(t: torch.Tensor, frac: float = 0.25) -> torch.Tensor:
    """Shift every element of a float tensor by a constant offset.

    A constant shift is used rather than noise so that any consumer of the
    tensor -- a bias add, a matmul, a convolution -- moves the output
    monotonically, and so the result does not depend on a random seed.
    """
    if not t.is_floating_point():
        return t
    scale = t.abs().max().item()
    delta = frac * (scale if scale > 0.0 else 1.0)
    return t + delta


@torch.no_grad()
def perturbation_check(
    ref_model: torch.nn.Module,
    cand_model: torch.nn.Module,
    inputs: tuple,
    *,
    rel_change: float = 1e-3,
    insensitivity: float = 0.05,
    skip: tuple = (),
) -> dict:
    """Return {"ok": bool, "checked": [...], "findings": [...]}.

    Parameters
    ----------
    ref_model, cand_model
        Reference and candidate. Both are restored to their original state
        before returning, so the caller can keep benchmarking afterwards.
    inputs
        The exact tensors to call both models with. Pass the same tuple on
        every internal call: regenerating random inputs per call would make
        the outputs incomparable.
    rel_change
        A parameter counts as live only if perturbing it moves the reference
        output by more than rel_change * max|reference output|. Parameters
        the reference itself ignores are skipped, not flagged.
    insensitivity
        The candidate is flagged when its output moves by less than
        insensitivity * the reference movement. The default leaves room for
        reduced-precision arithmetic: a TF32 kernel still responds to a bias
        shift, just not bit-exactly.
    skip
        Parameter names to exclude, for parameters known to be dead in the
        reference for the given inputs.
    """
    ref_model.eval()
    cand_model.eval()

    state = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    ref_model.load_state_dict(state)
    cand_model.load_state_dict(state, strict=False)

    y_ref0 = ref_model(*inputs)
    y_cand0 = cand_model(*inputs)
    scale0 = max(y_ref0.abs().max().item(), 1e-12)

    checked: list[dict] = []
    findings: list[dict] = []

    for name, param in ref_model.named_parameters():
        if name in skip or not param.is_floating_point():
            continue
        trial = {k: v.clone() for k, v in state.items()}
        trial[name] = _perturb(state[name])
        ref_model.load_state_dict(trial)
        cand_model.load_state_dict(trial, strict=False)

        y_ref1 = ref_model(*inputs)
        y_cand1 = cand_model(*inputs)
        d_ref = (y_ref1 - y_ref0).abs().max().item()
        d_cand = (y_cand1 - y_cand0).abs().max().item()

        checked.append({"param": name, "ref_change": d_ref, "cand_change": d_cand})
        if d_ref > rel_change * scale0 and d_cand < insensitivity * d_ref:
            findings.append(
                {
                    "param": name,
                    "ref_change": d_ref,
                    "cand_change": d_cand,
                    "reason": "reference responds to this parameter; candidate does not",
                }
            )

    ref_model.load_state_dict(state)
    cand_model.load_state_dict(state, strict=False)

    return {"ok": not findings, "checked": checked, "findings": findings}
