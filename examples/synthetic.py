"""Small tensor fixture for checking the prepared-data interface on CPU."""

from pathlib import Path
import argparse
import torch
from rgcone.acoustics import source_scale, pair_targets


def fixture():
    grid = torch.arange(8, dtype=torch.float32)
    z, y, x = torch.meshgrid(grid, grid, grid, indexing="ij")
    spatial = torch.ones(1, 6, 8, 8, 8)
    spatial[:, 3:] = torch.stack([x, y, z]) * 0.01
    context = torch.ones(1, 16)
    mask = spatial[:, :1] > 0
    energy = source_scale(spatial, context) * (1 + 0.05 * torch.sin(x + y + z))
    edges = torch.tensor([[2, 3], [10, 11], [18, 19]])
    gbt = pair_targets(energy, edges)
    return dict(
        spatial=spatial,
        context=context,
        mask=mask,
        valid=mask,
        energy=energy,
        source=0,
        edges=edges,
        gbt_db=gbt,
        geometric_db=gbt + 0.1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    root = p.parse_args().out
    root.mkdir(parents=True, exist_ok=False)
    for stage, n in [("rt", 32), ("gbt", 1)]:
        (root / stage).mkdir()
        for i in range(n):
            torch.save(fixture(), root / stage / f"{i:03d}.pt")
