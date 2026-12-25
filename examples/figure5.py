"""The analytic example in Figure 5 and Appendix D, with no training data."""

import torch
from rgcone import regional_update


def directions():
    physical = torch.tensor([1.0, -3 / 14], dtype=torch.float64)
    regions = physical.new_tensor([[1, 0], [0, 1], [0, 1]])
    data = physical.new_tensor([5, 0])
    for name, direction in [
        ("Raw", physical),
        ("RGCone", regional_update(physical, regions, data)),
        ("RGCone+", regional_update(physical, regions, data, gain=True)),
    ]:
        yield name, direction, regions @ direction


if __name__ == "__main__":
    print("Method      Inner      Supervised    Outer       Mean")
    for name, direction, gains in directions():
        print(f"{name:<10} {gains[0]:8.3f} {gains[1]:12.3f} {gains[2]:10.3f} {gains.mean():10.3f}")
