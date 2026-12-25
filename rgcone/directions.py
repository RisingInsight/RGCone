"""Section 5. All directions are subtracted by the optimizer."""

from itertools import combinations
import numpy as np
import torch


def project_non_conflicting(vec, refs, passes=3):
    """Cycle through the region half-spaces in input order."""
    out = vec.clone()
    triggered = False
    for _ in range(passes):
        for ref in refs:
            ref_sq = float(torch.dot(ref, ref))
            if ref_sq <= 1e-24:
                continue
            dot = float(torch.dot(out, ref))
            if dot < 0.0:
                out.add_(ref, alpha=-dot / ref_sq)
                triggered = True
    return (out, triggered)


def cap_norm(vec, ref_norm, ratio):
    """Limit the auxiliary norm relative to the base gradient."""
    norm = float(vec.norm())
    if norm <= 0.0 or not np.isfinite(norm):
        return torch.zeros_like(vec)
    scale = min(1.0, ratio * ref_norm / norm)
    return vec * scale


def best_direction(rows, lower, objective):
    """Enumerate active sets. Maximize a linear objective inside the unit ball."""
    best = None
    for count in range(len(lower) + 1):
        for indices in combinations(range(len(lower)), count):
            ids = list(indices)
            if ids:
                face = rows[ids]
                inverse = np.linalg.pinv(face, rcond=1e-09)
                center = inverse @ lower[ids]
                tangent = objective - inverse @ (face @ objective)
            else:
                center = np.zeros_like(objective)
                tangent = objective
            radius_sq = 1 - center @ center
            if radius_sq < -1e-09:
                continue
            x = center
            length = np.linalg.norm(tangent)
            if length > 1e-10:
                x = center + np.sqrt(max(0, radius_sq)) * tangent / length
            if np.all(rows @ x >= lower - 1e-08):
                if best is None or objective @ x > objective @ best:
                    best = x
    return best


def gain_direction(physical, regions, cone, retention=0.9):
    """Optimize regional gain in the Gram eigenspace, then check the original constraints."""
    vectors = torch.stack([*regions, physical, cone]).double()
    cone64 = vectors[-1]
    norms = vectors.norm(dim=1)
    unit = vectors / norms.clamp_min(1e-30)[:, None]
    gram = (unit @ unit.T).double().cpu().numpy()
    sizes = norms.double().cpu().numpy()
    if sizes[-1] == 0 or sizes[:-2].sum() == 0:
        return cone
    # Work in the span of the unit gradients. Restore their lengths in the objective.
    values, basis = np.linalg.eigh(gram)
    keep = values > 1e-06
    roots = np.sqrt(values[keep])
    rows = basis[:, keep] * roots
    objective = sizes[:-2] / sizes[:-2].sum() @ rows[:-2]
    current = rows[:-1] @ rows[-1]
    # Preserve each residual regional bound and a fraction of physical descent.
    lower = np.minimum(current, 0.0)
    lower[-1] = retention * max(current[-1], 0.0)
    x = best_direction(rows[:-1], lower, objective)
    if x is None or objective @ x <= objective @ rows[-1] + 1e-08:
        return cone
    coefficients = basis[:, keep] @ (x / roots)
    candidate = unit.T @ unit.new_tensor(coefficients)
    candidate = candidate / candidate.norm().clamp_min(1.0) * norms[-1]
    gains = unit[:-1] @ candidate
    old = unit[:-1] @ cone64
    floor = old.clamp_max(0.0)
    floor[-1] = retention * old[-1].clamp_min(0.0)
    if (gains < floor - 2e-06 * norms[-1]).any() or torch.dot(
        norms[:-2], gains[:-1] - old[:-1]
    ) <= 0:
        return cone
    return candidate.to(cone.dtype)


def regional_update(physical, regions, data, *, gain=False):
    """RGCone or RGCone+ for flat gradients, excluding the far-field term."""
    regions = tuple(regions)
    projected, _ = project_non_conflicting(physical, regions)
    capped = cap_norm(projected, data.norm().item(), 0.25)
    if gain:
        return gain_direction(physical, regions, capped)
    return capped
