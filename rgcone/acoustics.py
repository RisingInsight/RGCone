"""Acoustic losses in source-normalized amplitude coordinates."""

import torch
from torch.nn import functional as F

SPL_FLOOR_PA2 = 4e-10


def region_spl_loss(endpoint, target, time, scale, mask):
    """Mean Huber loss in dB, weighted by time or VP signal power."""
    if not bool(mask.any()):
        return None
    pred = torch.where(mask, endpoint, 0.0)
    gt = torch.where(mask, target, 0.0)
    pred_db = 10.0 * (scale * pred.square() + SPL_FLOOR_PA2).log10()
    gt_db = 10.0 * (scale * gt.square() + SPL_FLOOR_PA2).log10()
    err = F.huber_loss(pred_db, gt_db, reduction="none", delta=1.0)
    err = torch.where(mask, err, 0.0)
    count = mask.flatten(1).sum(dim=1).clamp_min(1)
    return (time * err.flatten(1).sum(dim=1) / count).mean()


def build_region_masks(label, spatial, source_cell):
    """Non-source air cells in the three radial bands."""
    dist_sq = source_distance_squared_m2(spatial)
    non_src = label.clone()
    non_src.flatten(1)[:, source_cell] = False
    return (
        non_src & (dist_sq < 10.0**2),
        non_src & (dist_sq >= 10.0**2) & (dist_sq < 20.0**2),
        non_src & (dist_sq >= 20.0**2) & (dist_sq < 40.0**2),
    )


def _source_amplitude_loss(velocity, target_velocity, target, time, source_cell):
    """One-step relative source error."""
    source_target = target.flatten(1)[:, source_cell]
    velocity_error = (
        velocity.flatten(1)[:, source_cell] - target_velocity.flatten(1)[:, source_cell]
    )
    relative_error = (1 - time) * velocity_error / source_target
    return relative_error.square().mean()


def _far_spl_loss(state, velocity, target, time, scale, spatial, label, *, direct=False):
    """One-step flow prediction or direct VP clean estimate."""
    mask = label & (source_distance_squared_m2(spatial) > 160.0**2)
    value = state if direct else state + (1 - time).view(-1, 1, 1, 1, 1) * velocity
    endpoint = torch.where(mask, value, 0.0)
    target = torch.where(mask, target, 0.0)
    predicted_db = 10 * (scale * endpoint.square() + SPL_FLOOR_PA2).log10()
    target_db = 10 * (scale * target.square() + SPL_FLOOR_PA2).log10()
    errors = torch.nn.functional.huber_loss(predicted_db, target_db, reduction="none", delta=1.0)
    counts = mask.flatten(1).sum(dim=1).clamp_min(1)
    return (time * errors.flatten(1).sum(dim=1) / counts).mean()


def source_distance_squared_m2(spatial):
    return (spatial[:, 3:6] * 500.0).square().sum(dim=1, keepdim=True)


def pair_loss(endpoint, scale, edges, reference_db):
    """Absolute pair means. Edges use full-volume flat indices, one city per update."""
    log_energy = (scale * endpoint.square() + SPL_FLOOR_PA2).log10().flatten(1)
    i, j = edges.unbind(1)
    mean_db = 5 * (log_energy[:, i] + log_energy[:, j])
    return F.huber_loss(mean_db, reference_db.expand_as(mean_db), reduction="none", delta=1.0).mean(
        1
    )


def direct_reference(distance, speed_ratio, absorption, weights, *, spreading_area=None):
    """Appendix B. Inputs end in [2, Q] for two normalized quadrature replicates."""
    area = distance.square() if spreading_area is None else spreading_area.abs()
    energy = 0.005 * speed_ratio / area * 10 ** (-absorption * distance / 10)
    return (weights * energy).sum(-1).mean(-1)


def pair_targets(energy, edges):
    """Log levels relative to 1 Pa². The common 0 dB reference cancels in the loss."""
    log_energy = (energy.flatten() + SPL_FLOOR_PA2).log10()
    return 5 * log_energy[edges].sum(-1)


def source_scale(spatial, context):
    distance2 = source_distance_squared_m2(spatial)
    source = distance2 == 0
    factor = (context[:, 6] * 0.1).square().reshape(-1, 1, 1, 1, 1) / 2
    inverse = torch.where(
        source, 7.674124222443732 / 25.0, distance2.masked_fill(source, 1.0).reciprocal()
    )
    return (factor * inverse).clamp_min(5e-7)
