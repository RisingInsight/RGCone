"""RT pretraining or GBT adaptation from prepared, source-centered cities."""

import argparse
from pathlib import Path
from copy import deepcopy

import torch
from rgcone.fields import FieldModel
from rgcone.training import load_city, adapt, flow_inputs, mse
from rgcone.vp import VP

SEEDS = {"flow": (4182704337, 1174785599, 1100562094), "vp": (3407, 3507, 3607)}


def train(args):
    pretrain = args.parent is None
    if not pretrain and not (args.method and args.reference):
        raise ValueError("Specify --method and --reference for adaptation")
    if pretrain and (args.method or args.reference or args.repeat):
        raise ValueError("Pretraining uses a single RT parent without auxiliary supervision")
    if args.model == "vp" and args.method not in (None, "raw", "rgcone"):
        raise ValueError("VP supports raw and rgcone")
    seed = 3407 if pretrain else SEEDS[args.model][args.repeat]
    torch.manual_seed(seed)
    noise_rng = torch.Generator().manual_seed(seed + 1)
    time_rng = torch.Generator().manual_seed(seed + 2)
    device = args.device
    vp = VP(device) if args.model == "vp" else None
    model = FieldModel().to(device)
    if pretrain:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    else:
        parent = torch.load(args.parent, map_location=device, weights_only=True)
        if parent["model"] != args.model or parent["stage"] != "rt":
            raise ValueError("Use the matching RT parent")
        model.load_state_dict(parent["ema"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0)
    ema = deepcopy(model.state_dict())
    paths = sorted(args.data.glob("*.pt"))
    batch = 32 if pretrain else 1
    if len(paths) == 0 or len(paths) % batch:
        raise ValueError("Provide a nonempty directory with complete batches")
    args.out.mkdir(parents=True, exist_ok=False)
    step = 0
    for epoch in range(args.epochs):
        order = torch.randperm(
            len(paths), generator=torch.Generator().manual_seed(seed + epoch)
        ).tolist()
        for start in range(0, len(order), batch):
            step += 1
            optimizer.zero_grad(set_to_none=True)
            for index in order[start : start + batch]:
                city = load_city(paths[index], device, args.reference)
                y, c = city.target, city.condition
                noise = torch.randn(y.shape, generator=noise_rng).to(device)
                time = (
                    torch.randint(1, 1001, (1,), generator=time_rng)
                    if vp
                    else torch.rand(1, generator=time_rng)
                ).to(device)
                if pretrain:
                    if vp:
                        estimate, objective, _ = vp.denoise(model, y, c, noise, time)
                    else:
                        state, objective = flow_inputs(y, c, noise, time)
                        estimate = model(state, time, c)
                    (mse(estimate, objective, city.valid) / batch).backward()
                else:
                    adapt(
                        model,
                        city,
                        noise,
                        time,
                        args.method,
                        steps=1 + 4 * epoch // args.epochs,
                        vp=vp,
                    )
            if pretrain:
                optimizer.param_groups[0]["lr"] = 0.001 * min(1.0, step / 200)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    ema[name].lerp_(value, 0.01)
        print(f"Epoch {epoch+1}/{args.epochs} | step {step}", flush=True)
    torch.save(
        dict(
            ema=ema,
            model=args.model,
            stage="rt" if pretrain else "gbt",
            seed=seed,
            steps=step,
            method=args.method,
            reference=args.reference,
        ),
        args.out / "ema.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SEEDS)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--repeat", type=int, choices=range(3), default=0)
    p.add_argument(
        "--method", choices=["rgcone", "rgcone_plus", "raw", "pooled", "direct", "weighted"]
    )
    p.add_argument("--reference", choices=["geometric", "calibrated", "gbt", "shift"])
    train(p.parse_args())
