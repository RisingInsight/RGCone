"""Separate the spatial intervention schematic from the late-window forecast test."""

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle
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
    export_svg,
    scene,
)


def state_path(ax):
    label(ax, 32, 109, "Spatial switch", 25, INK, True, "left")
    label(ax, 540, 109, "First two steps  ·  schematic", 20, MUTED, False, "right")
    for x, name in zip([167, 340, 513], ["Start", "Step 1", "Step 2"]):
        label(ax, x, 163, name, 22, INK, True)
    for y, name, color in [(218, "10–20 m", RUST), (359, "0–10 m", BLUE)]:
        label(ax, 32, y, name, 22, color, True, "left")
        for x in [167, 340]:
            ax.plot([x, x + 143], [y, y], lw=4, color="#b1c8d6")
            ax.add_patch(
                Polygon([(x + 138, y - 8), (x + 154, y), (x + 138, y + 8)], color="#b1c8d6")
            )
    label(ax, 367, 289, "Updated field", 23, TEAL, True, "right")
    route = ([167, 403, 403, 491], [218, 218, 359, 359])
    ax.plot(*route, color="#c4e5dc", lw=10)
    ax.plot(*route, color=TEAL, lw=10, gid="route", solid_capstyle="round")
    ax.add_patch(Polygon([(471, 345), (498, 359), (471, 373)], color=TEAL, zorder=4))
    for i, x in enumerate([167, 340, 513]):
        ax.add_patch(
            Rectangle(
                (x - 17, 201),
                34,
                34,
                ec=RUST,
                fc="white" if i == 0 else "#ed8746",
                lw=3,
                zorder=5,
                gid=f"shell{i}",
            )
        )
        ax.add_patch(
            Circle(
                (x, 359),
                17,
                ec=BLUE,
                fc=BLUE if i == 2 else "white",
                lw=3,
                zorder=5,
                gid=f"inner{i}",
            )
        )
    label(ax, 280, 422, "Step 1 changes only the switched cells.", 21, INK, True)
    label(ax, 280, 452, "Step 2 reads the updated state.", 21, TEAL, True)


def forecast(ax):
    runs = np.loadtxt(RESULTS / "late.csv", delimiter=",", skiprows=1)
    scaled = np.loadtxt(RESULTS / "scaled.csv", delimiter=",", skiprows=1).T.ravel()
    observed, direct, propagated = runs.T
    errors = np.abs(np.array([direct, scaled, propagated]) - observed).mean(axis=1)
    label(ax, 602, 109, "Late switch", 25, INK, True, "left")
    label(ax, 1087, 109, "All cells  ·  10 test cities", 20, MUTED, False, "right")
    for k in range(20):
        ax.add_patch(
            Rectangle(
                (605 + 24 * k, 142), 20, 17, fc=RUST if k >= 13 else GRID, lw=0, gid=f"step{k}"
            )
        )
    label(ax, 605, 181, "20 Euler steps", 18, MUTED, False, "left")
    label(ax, 1082, 181, "Last 7 switched", 19, RUST, True, "right")
    label(ax, 603, 222, "Inner shift forecast MAE (dB)", 22, INK, True, "left")
    for i, (name, value, color) in enumerate(
        zip(["Direct sum", "Scaled direct", "Propagated"], errors, [RUST, MUTED, TEAL])
    ):
        y = 267 + i * 57
        label(ax, 603, y, name, 21, color, True, "left")
        ax.add_patch(Rectangle((745, y - 10), value * 6150, 20, fc=color, alpha=0.22, lw=0))
        ax.add_patch(Rectangle((745, y - 10), value * 6150, 20, fc=color, lw=0, gid=f"error{i}"))
        label(ax, 1085, y, f"{value:.5f}", 22, color, True, "right")
    ax.plot([745, 745], [241, 406], color=INK, lw=1.4)
    wins = (
        np.abs(propagated - observed).reshape(2, -1).mean(0)
        < np.abs(scaled - observed).reshape(2, -1).mean(0)
    ).sum()
    label(ax, 842, 443, f"Propagation beats scaling in {wins} of 10 cities.", 21, INK, True)


def motion():
    steps = []
    for i in range(13, 20):
        steps.append(f"#step{i} {{animation: flash 7s {0.25*(i-13):.2f}s infinite}}")
    return (
        """
    <title id="title">Earlier changes enter later velocity evaluations</title>
    <desc id="description">Left, the updated state transmits a local switch to the core.
    Right, for a separate all-cell switch, propagation reduces forecast MAE to 0.00290 dB.</desc>
    <style>
    #pulse {opacity:0}
    @media screen and (prefers-reduced-motion: no-preference) {
      #pulse {opacity:1}
      #route path {stroke-dasharray:470 470;animation: trace 7s linear infinite}
      #pulse path {stroke-dasharray:1 620;animation: move 7s linear infinite}
      #shell1 path {animation: inject 7s infinite}
      #inner2 path {animation: respond 7s infinite}
      #error0,#error1,#error2 {transform-origin:745px 0;animation: grow 7s infinite backwards}
      #error1 {animation-delay:.36s}
      #error2 {animation-delay:.72s}
      @keyframes trace {0%,7%{stroke-dashoffset:470}60%,94%{stroke-dashoffset:0}100%{stroke-dashoffset:-470}}
      @keyframes move {
        0%,6% {stroke-dashoffset:0;stroke:#ce4f12;opacity:0}
        8% {opacity:1}
        24%,30% {stroke-dashoffset:-173;stroke:#ce4f12}
        36% {stroke-dashoffset:-236;stroke:#007566}
        50% {stroke-dashoffset:-377;stroke:#007566}
        61%,65% {stroke-dashoffset:-492;stroke:#145d99;opacity:1}
        68%,100% {stroke-dashoffset:-492;opacity:0}
      }
      @keyframes inject {0%,19%,100%{fill:white}26%,93%{fill:#ed8746}}
      @keyframes respond {0%,56%,100%{fill:white}62%,93%{fill:#145d99}}
      @keyframes flash {0%,35%{opacity:.28}40%,74%{opacity:1}80%,100%{opacity:.28}}
      @keyframes grow {0%,48%{transform:scaleX(0);opacity:0}62%,88%{transform:scaleX(1);opacity:1}96%,100%{opacity:0}}
    """
        + "\n".join(steps)
        + "}</style>"
    )


def render():
    fig, ax = scene("How a local change travels through a flow", "Two frozen-flow experiments", 490)
    ax.plot([572] * 2, [99, 458], lw=1.5, color=GRID)
    state_path(ax)
    forecast(ax)
    fig.savefig(ASSETS / "propagation.png", dpi=144)
    ax.plot(
        [167, 403, 403, 513],
        [218, 218, 359, 359],
        lw=28,
        solid_capstyle="round",
        gid="pulse",
        zorder=7,
    )
    export_svg(fig, "propagation", motion(), ["pulse"])


if __name__ == "__main__":
    with typography():
        render()
