"""Replay the three directions in the analytic example, using the released solver."""

import numpy as np
from matplotlib.patches import Polygon, Rectangle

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
from .figure5 import directions

COLORS = [RUST, BLUE, TEAL]
ORIGIN = np.array([62.0, 267.0])
SCALE = 307


def vector(ax, direction, name, stage):
    """An equal scale on both axes preserves the angle and norm."""
    color = COLORS[stage]
    tip = ORIGIN + SCALE * direction.numpy() * [1, -1]
    unit = (tip - ORIGIN) / np.linalg.norm(tip - ORIGIN)
    normal = np.array([-unit[1], unit[0]])
    neck = tip - 18 * unit
    ax.plot(*zip(ORIGIN, neck), lw=2.5, color=color, alpha=0.35)
    ax.plot(*zip(ORIGIN, neck), color=color, lw=5, gid=f"ray-{stage}")
    ax.add_patch(
        Polygon([neck + 10 * normal, tip, neck - 10 * normal], color=color, gid=f"tip-{stage}")
    )
    label(ax, tip[0] + 14, tip[1], name, 22, color, True, "left")


def gains(ax, values, stage, name):
    color = COLORS[stage]
    for i, v in enumerate([*values, values.mean()]):
        y = 154 + i * 75 + stage * 19
        zero = 712
        if not stage:
            label(
                ax,
                510,
                y + 19,
                ["Inner", "Supervised", "Outer", "Mean"][i],
                21,
                INK,
                i == 3,
                "left",
            )
            ax.plot([zero, zero], [y - 10, y + 48], color="#7c95a7", lw=1.5)
        if abs(v) < 1e-8:
            ax.plot(zero, y, "o", ms=8, color=color, mfc="white", mew=2, zorder=6)
        else:
            ax.add_patch(
                Rectangle(
                    (zero, y - 5.5), v * 276, 11, fc=color, lw=0, zorder=5, gid=f"bar-{stage}-{i}"
                )
            )
        label(
            ax, 1081, y, f"{v:+.3f}".replace("-", "−") if v else "0.000", 18, color, True, "right"
        )

    # The active step aligns the arrow, signed bars and explanation.
    x = 30 + stage * 357
    ax.add_patch(Rectangle((x, 451), 346, 86, fc=color, lw=0, alpha=0.1, gid=f"foot-{stage}"))
    ax.add_patch(Rectangle((x, 451), 346, 6, fc=color, lw=0, gid=f"line-{stage}"))
    label(ax, x + 173, 479, name, 23, color, True)
    label(
        ax,
        x + 173,
        512,
        ["Two negative gains", "Project onto the boundary", "Maximize mean gain"][stage],
        21,
        INK,
    )


def render():
    fig, ax = scene(
        "Positive mean gain can hide two conflicts", "Analytic example   /   Fig. 5", 624
    )
    label(ax, 31, 109, "Physical gradient directions", 25, INK, True, "left")
    label(ax, 510, 109, "Predicted regional descent", 25, INK, True, "left")
    ax.plot([486, 486], [98, 427], color=GRID, lw=1.5)
    examples = list(directions())
    # The boundary is the unit circle for this particular projection.
    theta = np.linspace(0, 0.44, 70)
    arc = ORIGIN + SCALE * np.column_stack([np.cos(theta), -np.sin(theta)])
    ax.add_patch(Polygon([ORIGIN, [ORIGIN[0], arc[-1, 1]], *arc[::-1]], fc="#eaf3fa", lw=0))
    # In Figure 5, the physical floor cuts a narrow feasible wedge from the disk.
    best = examples[-1][1].numpy()
    angles = np.linspace(0, np.arctan2(best[1], best[0]), 40)
    edge = ORIGIN + SCALE * np.column_stack([np.cos(angles), -np.sin(angles)])
    floor = ORIGIN + SCALE * np.array([0.9, 0])
    ax.add_patch(Polygon([floor, *edge], fc="#7ad4c0", ec=TEAL, lw=1.2))
    ax.plot(*arc.T, ls=(0, (4, 3)), lw=2, color=BLUE)
    ax.plot([62, 62], [131, 361], color=MUTED, lw=1.5)
    ax.plot([52, 376], [267, 267], color=MUTED, lw=1.5)
    ax.plot([369, 369], [267, 267 + SCALE * 3 / 14], color=MUTED, lw=1.7, ls=(0, (3, 3)))
    label(ax, 83, 167, "Regional cone", 21, BLUE, True, "left")
    label(ax, 83, 193, "with norm cap", 20, BLUE, False, "left")
    for i, (name, direction, products) in enumerate(examples):
        vector(ax, direction, name, i)
        gains(ax, products.numpy(), i, name)
        x = [840, 905, 1000][i]
        ax.plot(x, 109, "s", color=COLORS[i], ms=10)
        label(ax, x + 10, 109, name, 17.5, COLORS[i], True, "left")
    ax.plot(*ORIGIN, "o", ms=10, color=INK, zorder=6)
    ax.plot([509, 1088], [362, 362], color=GRID, lw=1.3)
    label(ax, 712, 135, "0", 17, MUTED)
    label(ax, 988, 135, "+1", 17, MUTED)
    label(ax, 255, 395, "RGCone+ retains 90% of the projected", 21, INK, True)
    label(ax, 255, 420, "physical descent at the same norm.", 21, INK)
    records = np.genfromtxt(RESULTS / "conflicts.csv", delimiter=",", names=True)
    conflict = np.minimum.reduce([records["inner"], records["supervised"], records["outer"]]) < 0
    missed = (conflict & (records["pooled"] >= 0)).sum()
    ax.plot([30, 1090], [554] * 2, color=GRID, lw=1.4)
    label(ax, 32, 587, "Training replay", 22, INK, True, "left")
    label(
        ax,
        1084,
        587,
        f"Pooling missed {missed:,} of {conflict.sum():,} regional conflicts ({missed/conflict.sum():.1%}).",
        23,
        RUST,
        True,
        "right",
    )
    fig.savefig(ASSETS / "projection.png", dpi=144)
    # The moving arrow connects exact solutions. It is a guide, not a training trajectory.
    x, y = ORIGIN
    shaft = [
        (x, y - 4),
        (x + SCALE - 22, y - 4),
        (x + SCALE - 22, y - 12),
        (x + SCALE, y),
        (x + SCALE - 22, y + 12),
        (x + SCALE - 22, y + 4),
        (x, y + 4),
    ]
    ax.add_patch(Polygon(shaft, lw=0, fc=BLUE, zorder=5, gid="direction"))
    export_svg(fig, "projection", motion(examples), ["direction"])


def motion(examples):
    # Keep the x component fixed during projection, then turn at the projected norm.
    raw, _, optimum = [d.numpy() for _, d, _ in examples]
    angle = np.degrees(np.arctan2(optimum[1], optimum[0]))
    rules = [
        f"""
    @keyframes turn {{
      0%,24% {{transform:matrix(1,{-raw[1]},0,1,0,0);opacity:1}}
      33%,56% {{transform:matrix(1,0,0,1,0,0);opacity:1}}
      66%,93% {{transform:rotate({-angle}deg);opacity:1}}
      96% {{transform:rotate({-angle}deg);opacity:0}}
      97% {{transform:matrix(1,{-raw[1]},0,1,0,0);opacity:0}}
      100% {{transform:matrix(1,{-raw[1]},0,1,0,0);opacity:1}}
    }}
    @keyframes ink {{
      0%,24% {{fill:{RUST}}}
      33%,56% {{fill:{BLUE}}}
      66%,96% {{fill:{TEAL}}}
    }}
    """
    ]
    for i in range(3):
        delay = f"{-8.4+2.8*i:.1f}s"
        rules.append(
            f"""
        #ray-{i}, #tip-{i}, [id^="bar-{i}-"] {{ animation: focus 8.4s {delay} infinite }}
        #line-{i}, #foot-{i} {{ animation: active 8.4s {delay} infinite }}
        """
        )
    return (
        """
    <title id="title">Regional projection and gain allocation</title>
    <desc id="description">The physical gradient projects onto the horizontal boundary,
    then turns toward positive regional gains at the same norm.</desc>
    <style>
    #direction {opacity:0}
    @media screen and (prefers-reduced-motion: no-preference) {
      #direction {transform-origin:62px 267px;animation:turn 8.4s ease-in-out infinite}
      #direction path {animation:ink 8.4s ease-in-out infinite}
      #bar-0-0,#bar-0-1,#bar-0-2 {transform-origin:712px 0;animation: unpack 8.4s infinite}
      @keyframes unpack {0%,6% {transform:scaleX(0);opacity:0} 14%,23% {transform:scaleX(1);opacity:1} 33%,94% {transform:scaleX(1);opacity:.22} 100% {opacity:0}}
      @keyframes focus {0%,23% {opacity:1} 33%,89% {opacity:.19} 100% {opacity:1}}
      @keyframes active {0%,23% {opacity:1} 33%,89% {opacity:0} 100% {opacity:1}}
    """
        + "".join(rules)
        + "}</style>"
    )


if __name__ == "__main__":
    with typography():
        render()
