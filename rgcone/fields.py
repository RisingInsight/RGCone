"""The paper's conditioned U-Net and Euler rollout. Tensors use [B,C,Z,Y,X]."""

from dataclasses import dataclass
import torch
from torch import nn
from .unet3d import Unet3D


@dataclass
class Condition:
    spatial: torch.Tensor
    context: torch.Tensor
    mask: torch.Tensor


class FieldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.context_encoder = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 64))
        self.velocity_model = Unet3D(16, (1, 2, 4), 2, 16, state_channels=1)

    def forward(self, state, time, condition):
        field = torch.where(condition.mask, state, 0.0)
        context = self.context_encoder(condition.context)
        velocity = self.velocity_model(field, time, condition.spatial, context)
        return torch.where(condition.mask, velocity, 0.0)


def rollout(model, state, time, condition, steps=20, first_velocity=None):
    dt = (1 - time).view(-1, 1, 1, 1, 1) / steps
    state = torch.where(condition.mask, state, 0.0)
    for i in range(steps):
        if i == 0 and first_velocity is not None:
            v = first_velocity
        else:
            v = model(state, time + (1 - time) * (i / steps), condition)
        state = torch.where(condition.mask, state + dt * v, 0.0)
    return state
