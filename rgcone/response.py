"""Section 4. Signed residuals and shifts are in dB."""

import torch


def decomposition(residual, shift, beta):
    """Return the initial slope and the nonnegative crossing term for one region."""
    slope = torch.where(residual == 0, shift.abs(), residual.sign() * shift)
    crossing = 2 * torch.relu(-beta * slope - residual.abs())
    return slope.mean(), crossing.mean()


@torch.no_grad()
def switch(model_a, model_b, condition, noise, spatial_mask, window, *, strength=1.0, steps=20):
    """Frozen flow intervention, direct accumulation and first-order propagation."""
    air = condition.mask
    base = torch.where(air, noise, 0.0)
    changed = base.clone()
    direct = torch.zeros_like(base)
    tangent = torch.zeros_like(base)
    h = 1 / steps
    for k in range(steps):
        t = base.new_full((len(base),), k * h)

        def velocity(x):
            return model_a(x, t, condition)

        v = velocity(base)
        w = velocity(changed)
        injection = torch.zeros_like(v)
        if k in window:
            injection = torch.where(spatial_mask, model_b(base, t, condition) - v, 0.0)
            w = w + strength * torch.where(spatial_mask, model_b(changed, t, condition) - w, 0.0)
        feedback = (velocity(base + 0.05 * tangent) - velocity(base - 0.05 * tangent)) / 0.1
        tangent = torch.where(air, tangent + h * (feedback + injection), 0.0)
        direct = torch.where(air, direct + h * injection, 0.0)
        base = torch.where(air, base + h * v, 0.0)
        changed = torch.where(air, changed + h * w, 0.0)
    return dict(
        baseline=base,
        observed=changed,
        direct=base + strength * direct,
        propagated=base + strength * tangent,
    )
