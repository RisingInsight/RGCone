"""Observation design and paired update rankings for the technical guide."""

import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, Rectangle
from reproduce import probe_counts
from .artwork import (
    ASSETS,
    RESULTS,
    BLUE,
    RUST,
    TEAL,
    INK,
    MUTED,
    GRID,
    typography,
    label,
    scene,
    export_svg,
)


def save(fig, name, description, css):
    fig.savefig(ASSETS / f"{name}.png", dpi=144)
    title = fig.axes[0].texts[0].get_text()
    export_svg(
        fig,
        name,
        f"""
    <title id="title">{title}</title>
    <desc id="description">{description}</desc>
    <style>@media screen and (prefers-reduced-motion: no-preference) {{
    {css}
    }}</style>""",
    )


def physical():
    fig, ax = scene("From ray power to a local training target", "Observation design", 490)
    for x in (391, 724):
        ax.plot([x, x], [99, 450], color=GRID, lw=1.5)
    for x, text in [(208, "Ray tube area"), (557, "Cell observation"), (905, "Common offset")]:
        label(ax, x, 116, text, 25, INK, True)
    for i, (y, color, title, area) in enumerate(
        [(214, BLUE, "Geometric", "Distance squared"), (346, TEAL, "Dynamic", "Ray variations")]
    ):
        x = np.linspace(49, 178, 50)
        w = (x - 49) / 3
        if i:
            w *= 1 - 0.46 * ((x - 49) / 129) ** 2
        ax.fill_between(x, y - w, y + w, color=color, alpha=0.14)
        for sign in [-1, 1]:
            ax.plot(x, y + sign * w, lw=2, color=color)
        ax.add_patch(Circle((49, y), 7, fc=color))
        ax.add_patch(Ellipse((178, y), 26, 2 * w[-1], fc=color, alpha=0.85, gid=f"area{i}"))
        label(ax, 212, y - 16, title, 22, color, True, "left")
        label(ax, 212, y + 16, area, 20, INK, False, "left")
    label(ax, 208, 438, "Power balance along the ray", 21, INK, True)
    receivers = np.loadtxt(RESULTS / "receivers.csv", delimiter=",", skiprows=1)
    ax.add_patch(Rectangle((461, 174), 192, 192, ec=MUTED, fc="#f7fafc", lw=1.5))
    label(ax, 557, 155, "5 m cell  ·  top view", 19, MUTED)
    for k, color in enumerate([BLUE, TEAL]):
        _, x, y = receivers[receivers[:, 0] == k].T
        ax.scatter(
            461 + 38.4 * x,
            366 - 38.4 * y,
            s=100,
            facecolors=color if k == 0 else "white",
            edgecolors=color,
            lw=2.3,
            gid=f"set{k}",
            zorder=2,
        )
        label(ax, 485 + 144 * k, 396, f"Set {k+1}   × 16", 19, color, True)
    label(ax, 557, 438, "Average in Pa² before dB", 21, INK, True)
    label(ax, 905, 155, "Pair levels  ·  schematic", 19, MUTED)
    for x, y, name in [(831, 287, "Cell i"), (978, 351, "Cell j")]:
        ax.plot([x, x], [y - 75, y], color=GRID, lw=4)
        ax.plot([x - 40, x + 40], [y, y], color=MUTED, lw=4)
        ax.plot([x - 40, x + 40], [y - 75, y - 75], color=RUST, lw=8, gid=name.replace(" ", ""))
        label(ax, x + 15, y - 38, "+δ", 21, RUST, True, "left")
        label(ax, x, 391, name, 21, INK, True)
    label(ax, 905, 438, "Mean shifts by δ", 22, RUST, True)
    label(ax, 905, 465, "Difference stays fixed", 20, MUTED)
    save(
        fig,
        "physical",
        "Two area estimates. Two sets of 16 receiver locations. Equal offsets preserve the pair difference.",
        """
    #area0,#area1 {animation:expand 7s infinite}
    #area0 {transform-origin:178px 214px}
    #area1 {transform-origin:178px 346px}
    #set0,#set1 {animation:appear 7s infinite}
    #set1 {animation-delay:.65s}
    #Celli,#Cellj {animation:lift 7s infinite}
    @keyframes expand {0%,100%{transform:translateX(-129px) scale(.05)}25%,94%{transform:none}}
    @keyframes appear {0%,20%,90%,100%{opacity:0}33%,83%{opacity:1}}
    @keyframes lift {0%,49%,100%{transform:translateY(75px)}66%,91%{transform:none}}
    """,
    )


def transfer():
    fig, ax = scene("Which update lowers regional loss?", "RGCone+ vs RGCone", 466)
    probes = probe_counts(pd.read_csv(RESULTS / "probes.csv")).loc["RGCone"]
    frame = pd.read_csv(RESULTS / "transfer.csv")
    frame["agree"] = np.sign(frame.short) == np.sign(frame.full)
    counts = frame.groupby(["checkpoint", "band"]).agree.sum()
    ax.plot([514, 514], [99, 435], color=GRID, lw=1.5)
    label(ax, 32, 116, "Forecast vs reevaluated loss", 24, INK, True, "left")
    label(ax, 32, 154, "Correct rankings at 80 replay states", 20, MUTED, False, "left")
    label(ax, 548, 116, "Four steps vs full generation", 24, INK, True, "left")
    label(ax, 548, 154, "Matching rankings in 80 cities per checkpoint", 20, MUTED, False, "left")
    rules = []

    def bar(x, y, w, h, value, color, i):
        ax.add_patch(Rectangle((x, y - h / 2), w, h, color="#eaf0f4", lw=0))
        ax.add_patch(
            Rectangle((x, y - h / 2), w * value / 80, h, color=color, lw=0, gid=f"count{i}")
        )
        label(ax, x + w + 28, y, str(value), 21, color, True)
        rules.append(
            f"#count{i} {{transform-origin:{x}px 0;animation:grow 6s {i*.15}s infinite both}}"
        )

    for i, (key, color) in enumerate([("Gradient", RUST), ("AdamW", TEAL)]):
        y = 228 + 90 * i
        label(ax, 32, y, key, 22, color, True, "left")
        bar(145, y, 290, 35, probes[key], color, i)
    label(ax, 252, 390, "Mean of three regional Huber losses", 20, INK, True)
    label(ax, 252, 421, "One step from a shared optimizer state", 19, MUTED)
    for i, (key, name) in enumerate(
        [("inner", "0–10 m"), ("middle", "10–20 m"), ("outer", "20–40 m"), ("three", "Mean loss")]
    ):
        y = 244 + 57 * i
        label(ax, 548, y, name, 21, INK, i == 3, "left")
        for k, (model, color) in enumerate([("RGCone", BLUE), ("RGCone+", TEAL)]):
            x = 664 + 226 * k
            if i == 0:
                label(ax, x + 94, 199, model, 22, color, True)
            bar(x, y, 155, 20, counts[model, key], color, 2 + i * 2 + k)
    save(
        fig,
        "transfer",
        "Using AdamW raises correct forecasts from 58 to 75. Short and full rollouts agree most often in the outer band.",
        "\n".join(rules)
        + """
    @keyframes grow {0%,8%{transform:scaleX(0)}32%,94%{transform:scaleX(1)}100%{transform:scaleX(0)}}
    """,
    )


if __name__ == "__main__":
    with typography():
        physical()
        transfer()
