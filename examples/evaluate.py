"""Compute per-draw scores on a directory of prepared cities."""

import argparse
import csv
from pathlib import Path
import torch
from rgcone.fields import FieldModel, rollout
from rgcone.training import load_city
from rgcone.acoustics import SPL_FLOOR_PA2, build_region_masks
from rgcone.vp import VP


def score(end, city):
    pred = (city.scale * end.square()).double()
    target = (city.scale * city.target.square()).double()
    error = 10 * (pred.clamp_min(SPL_FLOOR_PA2).log10() - target.clamp_min(SPL_FLOOR_PA2).log10())
    masks = build_region_masks(city.valid, city.condition.spatial, city.source)
    mae = [float(error[m].abs().mean()) for m in masks]
    other = city.valid.clone()
    other.flatten(1)[:, city.source] = False
    relative = (pred - target)[other].norm() / target[other].norm()
    return dict(
        zip(["mae_0_10m", "mae_10_20m", "mae_20_40m"], mae),
        three_band_mae=sum(mae) / 3,
        city_mae=float(error[city.valid].abs().mean()),
        non_source_relative_l2=float(relative),
    )


@torch.no_grad()
def evaluate(args):
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model = FieldModel().to(args.device).eval()
    model.load_state_dict(state["ema"])
    vp = VP(args.device) if state["model"] == "vp" else None
    paths = sorted(args.data.glob("*.pt"))
    if not paths:
        raise ValueError("No prepared cities")
    with args.out.open("x", newline="") as stream:
        writer = None
        for i, path in enumerate(paths):
            city = load_city(path, args.device)
            for draw in range(args.draws):
                seed = 981 + i + 1000 * draw
                noise = torch.randn(
                    city.target.shape, generator=torch.Generator().manual_seed(seed)
                ).to(args.device)
                if vp:
                    end = vp.sample(model, noise, city.condition)
                else:
                    end = rollout(model, noise, noise.new_zeros(1), city.condition)
                row = dict(
                    city=path.stem,
                    noise_seed=seed,
                    seed=state["seed"],
                    method=state["method"],
                    reference=state["reference"],
                    **score(end, city)
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--device", default="cpu")
    evaluate(p.parse_args())
