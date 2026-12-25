"""Rebuild Tables 1–4 and the VP comparison from paired numerical records."""

from pathlib import Path
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
BANDS = ["mae_0_10m", "mae_10_20m", "mae_20_40m"]
METRICS = BANDS + ["three_band_mae", "city_mae", "non_source_relative_l2"]


def city_scores(draws):
    keys = ["generator", "split", "method", "city"]
    paired = draws.groupby(keys + ["seed"]).noise_seed.agg(lambda values: tuple(sorted(values)))
    assert paired.map(len).eq(8).all() and paired.map(set).map(len).eq(8).all()
    assert paired.groupby(level=["generator", "split", "city"]).nunique().eq(1).all()
    seeds = draws.groupby(keys).seed.unique().map(lambda ids: tuple(sorted(ids)))
    assert seeds.map(len).eq(3).all() and seeds.groupby(level="generator").nunique().eq(1).all()
    cities = draws.groupby(keys[:-1]).city.unique().map(lambda ids: tuple(sorted(ids)))
    assert cities.map(len).eq(10).all() and cities.groupby(level=keys[:2]).nunique().eq(1).all()
    assert draws[METRICS].notna().all().all()
    np.testing.assert_allclose(draws[BANDS].mean(axis=1), draws.three_band_mae)
    return draws.groupby(keys + ["seed"])[METRICS].mean().groupby(level=keys).mean()


def paired_interval(delta, repeats):
    values = delta.to_numpy()
    indices = np.random.default_rng(3407).integers(len(values), size=(repeats, len(values)))
    return np.quantile(values[indices].mean(axis=1), [0.025, 0.975])


def probe_counts(probes):
    for kind in ("pre", "adam", "actual"):
        probes[kind] = probes[[kind + "_" + r for r in ("inner", "middle", "outer")]].mean(axis=1)
    scores = probes.set_index(["method", "step"])[["pre", "adam", "actual"]]
    counts = {}
    for name in ("Raw", "RGCone", "Weighted"):
        diff = scores.loc["RGCone+"] - scores.loc[name]
        assert len(diff) == 80 and diff.notna().all().all()
        actual = np.sign(diff.actual)
        counts[name] = [
            (np.sign(diff.pre) == actual).sum(),
            (np.sign(diff.adam) == actual).sum(),
            (actual < 0).sum(),
        ]
    return pd.DataFrame.from_dict(
        counts, orient="index", columns=["Gradient", "AdamW", "RGCone+ wins"]
    )


def tables():
    single = pd.read_csv(RESULTS / "single.csv")
    first = single.groupby("method")[["mae_0_10", "mae_10_20", "mae_20_40", "city_mae"]].mean()
    city = city_scores(pd.read_csv(RESULTS / "draws.csv"))
    avg = city.groupby(level=["generator", "split", "method"]).mean()
    val = avg.xs("validation", level="split")
    second = (val.xs("Shift", level="method") - val.xs("GBT", level="method"))[BANDS + ["city_mae"]]
    third = avg.loc["Flow"].drop(["GBT", "Shift"], level="method")
    fourth = probe_counts(pd.read_csv(RESULTS / "probes.csv"))
    return first, second, third, fourth, city


if __name__ == "__main__":
    first, second, third, fourth, city = tables()
    for i, frame in enumerate([first, second, third, fourth], 1):
        print(f"\nTable {i}\n", frame.round(5 if i == 3 else 4).to_string())
    vp = city.loc["Diffusion", "validation"].three_band_mae.unstack("method")
    delta = vp["RGCone"] - vp.Shift
    print("\nVP three-band MAE (dB)\n", vp.mean().round(5))
    print("RGCone minus Shift", delta.mean().round(5), paired_interval(delta, 20000).round(5))
    print(
        f"Reduction vs Shift {100*(-delta.mean())/vp.Shift.mean():.1f}% in {(delta<0).sum()}/10 cities after seed averaging"
    )
    for split in ("validation", "test"):
        flow = city.loc["Flow", split].three_band_mae.unstack("method")
        change = flow.RGCone - flow["Raw + Weighted Region"]
        print(
            split,
            "RGCone minus Weighted",
            change.mean().round(5),
            paired_interval(change, 10000).round(5),
        )
    late = pd.read_csv(RESULTS / "late.csv")
    print(
        "Figure 4c forecast MAE",
        late[["direct", "propagated"]].sub(late.observed, axis=0).abs().mean().round(5).to_dict(),
    )
    for label in ("geom", "offset"):
        print("Figure 4b", label, pd.read_csv(RESULTS / (label + ".csv")).mean().round(5).to_dict())
    cal = pd.read_csv(RESULTS / "calibration.csv")
    print("Figure 1", len(cal), "training cities", cal.pairs.sum(), "pairs")
    print(
        f"Offset {cal.bias.mean():.9f} dB, target MAE reduction {100*(1-cal.calibrated_mae.mean()/cal.raw_mae.mean()):.1f}%"
    )
    conflict = pd.read_csv(RESULTS / "conflicts.csv")
    regional = conflict[["inner", "supervised", "outer"]].min(axis=1) < 0
    hidden = regional & (conflict.pooled >= 0)
    print(
        f"Figure 1c: pooling misses {hidden.sum()}/{regional.sum()} ({100*hidden.sum()/regional.sum():.1f}%)."
    )
    trace = pd.read_csv(RESULTS / "transfer.csv")
    trace["agree"] = np.sign(trace.short) == np.sign(trace.full)
    trace["plus_wins"] = trace.full < 0
    print("Table 6: short/full agreement and full-sample wins (out of 80)")
    print(trace.groupby(["checkpoint", "band"])[["agree", "plus_wins"]].sum())
