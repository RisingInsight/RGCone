"""Training on prepared fields. One GBT city per adaptation update."""

from dataclasses import dataclass
import torch
from .acoustics import (
    _far_spl_loss,
    _source_amplitude_loss,
    build_region_masks,
    pair_loss,
    region_spl_loss,
    source_scale,
)
from .fields import Condition, rollout
from .update import backward

OFFSET = 0.13287565801451423


@dataclass
class City:
    condition: Condition
    target: torch.Tensor
    scale: torch.Tensor
    valid: torch.Tensor
    source: int
    edges: torch.Tensor | None = None
    levels: torch.Tensor | None = None


def load_city(path, device, reference=None):
    """Load a prepared city. Inputs and reference units are listed in docs/methods.md."""
    row = torch.load(path, map_location=device, weights_only=True)
    condition = Condition(row["spatial"], row["context"], row["mask"])
    scale = source_scale(condition.spatial, condition.context)
    valid = row["valid"]
    target = torch.where(valid, (row["energy"] / scale).sqrt(), 0.0)
    city = City(condition, target, scale, valid, int(row["source"]))
    if reference is not None:
        city.edges = row["edges"]
        key = "geometric_db" if reference in ("geometric", "calibrated") else "gbt_db"
        delta = {"geometric": 0.0, "calibrated": -OFFSET, "gbt": 0.0, "shift": OFFSET}[reference]
        city.levels = row[key] + delta
    return city


def mse(estimate, objective, valid):
    errors = torch.where(valid, estimate - objective, 0.0)
    return (errors.square().flatten(1).sum(1) / valid.flatten(1).sum(1)).mean()


def flow_inputs(target, condition, noise, time):
    t = time.view(-1, 1, 1, 1, 1)
    state = torch.where(condition.mask, (1 - t) * noise + t * target, 0.0)
    return state, torch.where(condition.mask, target - noise, 0.0)


def adapt(model, city, noise, time, method, *, steps=1, vp=None):
    """Differentiate the flow rollout or one VP clean estimate, without stepping AdamW."""
    c, y, mask = city.condition, city.target, city.valid
    if vp is None:
        state, objective = flow_inputs(y, c, noise, time)
        estimate = model(state, time, c)
        source = _source_amplitude_loss(estimate, objective, y, time, city.source)
        weight = time
        far = _far_spl_loss(state, estimate, y, time, city.scale, c.spatial, mask)
        endpoint = rollout(model, state, time, c, steps, estimate)
    else:
        estimate, objective, endpoint = vp.denoise(model, y, c, noise, time)
        weight = vp.signal[time].square()
        ratio = endpoint.flatten(1)[:, city.source] / y.flatten(1)[:, city.source]
        source = (weight * (ratio - 1).square()).mean()
        far = _far_spl_loss(endpoint, None, y, weight, city.scale, c.spatial, mask, direct=True)
    data = mse(estimate, objective, mask) + 0.01 * source
    physics = (weight * pair_loss(endpoint, city.scale, city.edges, city.levels)).mean()
    regions = [
        region_spl_loss(endpoint, y, weight, city.scale, m)
        for m in build_region_masks(mask, c.spatial, city.source)
    ]
    backward(model, data, physics, regions, far, method, vp=vp is not None)
    return data.detach(), physics.detach()
