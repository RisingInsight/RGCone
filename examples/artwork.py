"""Shared typography and palette for the repository figures."""

from pathlib import Path
from io import StringIO

import matplotlib as mpl
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
ASSETS, RESULTS = ROOT / "assets", ROOT / "results"
INK, MUTED, GRID = "#112f48", "#445f75", "#d4e0e8"
BLUE, RUST, TEAL = "#145d99", "#b34417", "#007566"


def typography():
    """Require genuine Times New Roman faces when regenerating the artwork."""
    for weight in ("normal", "bold"):
        face = font_manager.FontProperties(family="Times New Roman", weight=weight)
        font_manager.findfont(face, fallback_to_default=False)
    return mpl.rc_context(
        {
            "font.family": "Times New Roman",
            "text.color": INK,
            "text.hinting": "none",
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "path",
            "svg.hashsalt": "rgcone",
        }
    )


def label(ax, x, y, text, size=20, color=INK, bold=False, align="center"):
    ax.text(
        x,
        y,
        text,
        ha=align,
        va="center",
        color=color,
        fontsize=size,
        weight="bold" if bold else "normal",
    )


def export_svg(fig, name, motion, hidden=()):
    """Outline the labels once. The viewer needs no external fonts or scripts."""
    output = StringIO()
    fig.savefig(output, format="svg", metadata={"Date": None})
    svg = output.getvalue()
    svg = svg[svg.index("<svg ") :].replace(
        "<svg ", '<svg role="img" aria-labelledby="title description" ', 1
    )
    svg = svg.replace("<defs>", motion + "<defs>", 1)
    # Keep the static scene readable even if the viewer strips the style block.
    for element in hidden:
        svg = svg.replace(f'<g id="{element}">', f'<g id="{element}" opacity="0">')
    (ASSETS / f"{name}.svg").write_text(svg, encoding="utf-8")


def scene(title, note, height):
    """Use the same coordinates and headline across the SVG figures."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(1120 / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1120), ylim=(height, 0))
    ax.set_axis_off()
    label(ax, 32, 40, title, 34, INK, True, "left")
    label(ax, 1088, 41, note, 21, MUTED, False, "right")
    ax.plot([32, 1088], [76, 76], color=GRID, lw=1.5)
    return fig, ax
