"""Scan nine horizontal sections of a measured frozen-flow intervention."""

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Polygon, Rectangle
from .artwork import (
    ASSETS,
    RESULTS,
    BLUE,
    TEAL,
    INK,
    MUTED,
    GRID,
    typography,
    label,
    export_svg,
    scene,
)

ORANGE, CORE, OTHER = "#da6224", "#7ab4df", "#e6edf3"
HEIGHT = 556
Z = range(-20, 21, 5)


def plane(z):
    """Oblique view of the 45 m square at height z relative to the source."""
    y = 259 - 4.85 * z
    return [(49, y), (180, y - 39), (311, y), (180, y + 39)]


def stack(ax):
    for (x, low), (_, high) in zip(plane(-20), plane(20)):
        ax.plot([x, x], [low, high], color="#a6bed0", lw=1.4, ls="--")
    for z in Z:
        ax.add_patch(Polygon(plane(z), fc="#f6fafc", ec="#a1bace", lw=1.4, alpha=0.72))
    for z in (-20, 0, 20):
        label(ax, 40, 259 - z * 4.85, str(z).replace("-", "−"), 18, MUTED, False, "right")
    label(ax, 178, 422, "Height relative to source (m)", 20, MUTED)


def draw_slice(fig, z, values):
    """Matched panels. Every cell is a 5 m air-volume average."""
    panel = fig.add_axes([0, 0, 1, 1], xlim=(0, 1120), ylim=(HEIGHT, 0))
    panel.set_axis_off()
    panel.set_gid(f"slice-{z+20}")
    panel.add_patch(Polygon(plane(z), fc="#a2d4eb", ec=BLUE, lw=2.2))
    mask_color = {0: OTHER, 1: CORE, 2: ORANGE}
    for row, col in np.ndindex(values.shape):
        dx, dy = col - 4, row - 4
        radius = np.sqrt((dx * 5) ** 2 + (dy * 5) ** 2 + z * z)
        band = 1 if radius < 10 else 2 if radius < 20 else 0
        color = mask_color[band]
        x, y = 180 + 14.45 * (dx - dy), 259 - 4.85 * z + 4.28 * (dx + dy)
        panel.add_patch(
            Polygon(
                [(x - 14.4, y), (x, y - 4.28), (x + 14.4, y), (x, y + 4.28)],
                fc=color if band else "#b7dff0",
                ec="white",
                lw=0.4,
            )
        )
        for cx in (544, 935):
            x, y = cx + 28 * dx, 260 - 28 * dy
            if radius == 0:
                panel.plot(x, y, "+", mew=3, ms=16, color=INK)
                continue
            fill = color if cx == 544 else mpl.colormaps["viridis"](values[row, col] / 0.16)
            panel.add_patch(
                Rectangle(
                    (x - 14, y - 14), 28, 28, fc=fill, ec="white", lw=1.1 if cx == 544 else 0.22
                )
            )
    height = f"{z:+d}".replace("-", "−") if z else "0"
    label(panel, 1084, 41, f"z = {height} m", 28, BLUE, True, "right")


def motion():
    # A spatial scan in 5 m steps. Linger on the central section in both directions.
    sequence = [0, 0, 5, 10, 15, 20, 15, 10, 5, 0, 0, -5, -10, -15, -20, -15, -10, -5]
    rules = []
    for z in Z:
        keys = []
        for j, level in enumerate(sequence):
            if j == 0 or (level == z) != (sequence[j - 1] == z):
                keys.append(f"{100*j/len(sequence):.4f}% {{opacity:{int(z==level)}}}")
        name = f"layer{z+20}"
        rules.append(f"#slice-{z+20} {{animation:{name} 9s steps(1,end) infinite}}")
        rules.append(f"@keyframes {name} {{ {' '.join(keys)} }}")
    return (
        """
    <title id="title">A spatial scan through the final sound field</title>
    <desc id="description">Each height shows the velocity mask and the corresponding change in
    sound pressure level in one city after 20 Euler steps. A plus sign marks the source.</desc>
    <style>
      [id^="slice-"] {opacity:0}
      #slice-20 {opacity:1}
      @media screen and (prefers-reduced-motion: no-preference) {
    """
        + "\n".join(rules)
        + "}</style>"
    )


def render():
    cube = np.loadtxt(RESULTS / "slices.csv", delimiter=",").reshape(9, 9, 9)
    observed = np.genfromtxt(RESULTS / "offset.csv", delimiter=",", names=True)["observed"]
    fig, ax = scene("A local velocity switch changes the inner field", "", HEIGHT)
    for x, title in [(180, "Horizontal slice"), (544, "Velocity mask"), (935, "Final SPL shift")]:
        label(ax, x, 105, title, 25, INK, True)
    stack(ax)
    for x, color, title in [(401, ORANGE, "Switched"), (546, CORE, "Inner"), (647, OTHER, "Other")]:
        ax.add_patch(Rectangle((x, 408), 19, 19, fc=color, ec="#adc2d1", lw=0.65))
        label(ax, x + 25, 418, title, 20, INK, False, "left")
    for k in range(128):
        ax.add_patch(
            Rectangle((809 + k * 1.97, 400), 2.6, 10, fc=mpl.colormaps["viridis"](k / 127), lw=0)
        )
    for x, text in [(810, "0"), (935, "0.08"), (1052, "0.16 dB")]:
        label(ax, x, 429, text, 18, MUTED)
    for x in (353, 741):
        ax.plot([x, x], [100, 436], color=GRID, lw=1)
    ax.plot([32, 1088], [455] * 2, color=GRID, lw=1.5)
    label(ax, 32, 489, "Inner response within 10 m", 24, INK, True, "left")
    label(ax, 32, 524, "10 validation cities, two seeds", 21, MUTED, False, "left")
    for x, number, caption, c in [
        (472, "0 dB", "Direct sum", MUTED),
        (710, f"{observed.mean():+.4f} dB", "Observed mean", BLUE),
        (973, f"{sum(observed>0)} of {len(observed)}", "Positive shifts", TEAL),
    ]:
        label(ax, x, 488, number, 29, c, True)
        label(ax, x, 524, caption, 21, MUTED)
    draw_slice(fig, 0, cube[4])
    fig.savefig(ASSETS / "feedback.png", dpi=144)
    for z, values in zip(Z, cube):
        if z:
            draw_slice(fig, z, values)
    export_svg(fig, "feedback", motion(), [f"slice-{z+20}" for z in Z if z])


if __name__ == "__main__":
    with typography():
        render()
