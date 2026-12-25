"""Combine gradients for one city before AdamW."""

import torch
from .directions import cap_norm, project_non_conflicting, regional_update


def flat_grad(loss, params, *, retain_graph):
    """Pack gradients in model parameter order."""
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    return torch.cat(
        [
            torch.zeros_like(p).reshape(-1) if g is None else g.reshape(-1)
            for p, g in zip(params, grads, strict=True)
        ]
    )


def apply_grad(params, flat_vec):
    """Write a flat gradient into model parameters."""
    sizes = [p.numel() for p in params]
    for p, g in zip(params, flat_vec.split(sizes), strict=True):
        p.grad = g.view_as(p)


def backward(model, data, physics, regional, far, method, *, vp=False):
    """Populate .grad for an optimizer step. The far loss is unweighted on input."""
    params = tuple(p for p in model.parameters() if p.requires_grad)
    base = flat_grad(data, params, retain_graph=True)
    far_grad = flat_grad(far if vp else 0.013 * far, params, retain_graph=True)
    if method in ("direct", "weighted", "pooled"):
        weights = (1, 3, 1) if method == "weighted" else (1, 1, 1)
        active = [(w, loss) for w, loss in zip(weights, regional, strict=True) if loss is not None]
        regional = (
            [sum(w * loss for w, loss in active) / sum(w for w, _ in active)] if active else []
        )
    references = [
        flat_grad(loss, params, retain_graph=True) for loss in regional if loss is not None
    ]
    physical = flat_grad(physics, params, retain_graph=False)
    if vp:
        if method not in ("rgcone", "raw"):
            raise ValueError("VP uses raw or rgcone")
        direction = (
            project_non_conflicting(physical, references)[0] if method == "rgcone" else physical
        )
        # Match VP training, including the final clip on the full gradient.
        factor = (0.25 * base.norm() / direction.norm().clamp_min(1e-30)).clamp_max(1.0)
        apply_grad(params, base + 0.013 * far_grad + factor * direction)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        return

    if method in ("rgcone", "rgcone_plus", "pooled"):
        auxiliary = regional_update(physical, references, base, gain=method == "rgcone_plus")
    elif method in ("direct", "weighted", "raw"):
        direction = physical + references[0] if references and method != "raw" else physical
        auxiliary = cap_norm(direction, base.norm().item(), 0.25)
    else:
        raise ValueError(method)
    apply_grad(params, base + auxiliary + far_grad)
