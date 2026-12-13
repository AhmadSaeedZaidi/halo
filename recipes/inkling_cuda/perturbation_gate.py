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
task. Only the tensor under test is copied and restored for each trial.

Wiring: eval_kernelbench.py copies this module into the per-task temp dir
alongside ref_model.py and kernel_candidate.py, and the oracle folds the
result into correct_ok.
"""

from __future__ import annotations

import torch


def _perturb(t: torch.Tensor, frac: float = 0.25, min_delta: float = 0.0) -> torch.Tensor:
    """Add a signed, deterministic shift along a nontrivial dimension."""
    scale = max(float(t.abs().max()), 0.125)
    delta = max(frac * scale, min_delta)
    if t.ndim == 0 or max(t.shape) < 2:
        return t + delta
    axis = max(range(t.ndim), key=t.shape.__getitem__)
    shape = [1] * t.ndim
    shape[axis] = t.shape[axis]
    signs = torch.arange(t.shape[axis], device=t.device).remainder_(2).mul_(2).sub_(1)
    return t + delta * signs.reshape(shape).to(t.dtype)


@torch.no_grad()
def perturbation_check(
    ref_model: torch.nn.Module,
    cand_model: torch.nn.Module,
    inputs: tuple,
    *,
    rel_change: float = 1e-3,
    insensitivity: float = 0.05,
    skip: tuple = (),
    tolerance: float | None = None,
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
        the reference itself ignores are skipped, not flagged. Small additive
        parameters (e.g., biases on large-K GEMMs) whose default perturbation
        falls below rel_change * scale0 are re-probed with an output-scale-aware
        delta so dropped biases cannot hide under TF32 tolerances.
    insensitivity
        The candidate is flagged when its output moves by less than
        insensitivity * the reference movement. The default leaves room for
        reduced-precision arithmetic: a TF32 kernel still responds to a bias
        shift, just not bit-exactly.
    skip
        Parameter names to exclude, for parameters known to be dead in the
        reference for the given inputs.
    """
    candidate_state = cand_model.state_dict(keep_vars=True)
    ref_model.eval()
    cand_model.eval()

    def predict(model):
        values = [value.clone() if isinstance(value, torch.Tensor) else value for value in inputs]
        return model(*values).float()

    y_ref0 = predict(ref_model)
    y_cand0 = predict(cand_model)
    scale0 = max(y_ref0.abs().max().item(), 1e-12)

    checked: list[dict] = []
    findings: list[dict] = []
    state_items = [
        ("param", name, tensor) for name, tensor in ref_model.named_parameters()
    ] + [
        ("buffer", name, tensor) for name, tensor in ref_model.named_buffers()
    ]
    for kind, name, parameter in state_items:
        if name in skip or not parameter.is_floating_point():
            continue
        candidate_param = candidate_state.get(name)
        if candidate_param is None:
            findings.append({"param": name, "reason": f"candidate state is missing the reference {kind}"})
            continue
        ref_original = parameter.detach().clone()
        cand_original = candidate_param.detach().clone()
        is_var_buf = kind == "buffer" and "var" in name.lower()

        def _probe(changed_tensor: torch.Tensor):
            try:
                parameter.copy_(changed_tensor)
                candidate_param.copy_(changed_tensor)
                return predict(ref_model), predict(cand_model)
            finally:
                parameter.copy_(ref_original)
                candidate_param.copy_(cand_original)

        if is_var_buf:
            # Keep variance buffers strictly positive (e.g. BatchNorm running_var).
            changed = ref_original * 1.5 + 0.125
        else:
            changed = _perturb(ref_original)
        y_ref1, y_cand1 = _probe(changed)
        d_ref = (y_ref1 - y_ref0).abs().max().item()
        d_cand = (y_cand1 - y_cand0).abs().max().item()

        # Re-probe small additive parameters (e.g., GEMM/Conv bias when |y_ref0| >> |bias|)
        # with an output-scale-aware delta so dropped or negated biases cannot hide under 1e-2.
        if (not is_var_buf) and d_ref <= rel_change * scale0:
            scaled_delta = min(max(0.05 * scale0, 0.25), 50.0)
            y_ref2, y_cand2 = _probe(_perturb(ref_original, min_delta=scaled_delta))
            if torch.isfinite(y_ref2).all():
                d_ref2 = (y_ref2 - y_ref0).abs().max().item()
                if d_ref2 > d_ref:
                    y_ref1, y_cand1 = y_ref2, y_cand2
                    d_ref = d_ref2
                    d_cand = (y_cand2 - y_cand0).abs().max().item()

        delta_mismatch = ((y_cand1 - y_cand0) - (y_ref1 - y_ref0)).abs().max().item()
        checked.append({
            "param": name,
            "kind": kind,
            "ref_change": d_ref,
            "cand_change": d_cand,
            "delta_mismatch": delta_mismatch,
        })
        if not torch.isfinite(y_cand1).all():
            findings.append({"param": name, "reason": f"non-finite output after {kind} perturbation"})
        elif d_ref > rel_change * scale0 and d_cand < insensitivity * d_ref:
            findings.append({
                "param": name, "ref_change": d_ref, "cand_change": d_cand,
                "reason": f"reference responds to this {kind}; candidate does not",
            })
        elif d_ref > rel_change * scale0 and delta_mismatch > max(0.35 * d_ref, (tolerance or 1e-4) * max(scale0, 1.0)):
            findings.append({
                "param": name,
                "ref_change": d_ref,
                "cand_change": d_cand,
                "delta_mismatch": delta_mismatch,
                "reason": f"candidate response direction/magnitude diverges from reference ({kind})",
            })
        elif tolerance is not None and not torch.allclose(y_ref1, y_cand1, rtol=tolerance, atol=tolerance):
            findings.append({
                "param": name, "ref_change": d_ref, "cand_change": d_cand,
                "reason": f"perturbed output differs from the reference ({kind})",
            })

    return {"ok": not findings, "checked": checked, "findings": findings}
