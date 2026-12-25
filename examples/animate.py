"""Figure 3. Replay the measured curve with a magnified view of the early reversal."""

import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon

from .artwork import ASSETS, RESULTS, BLUE, RUST, TEAL, INK, MUTED, GRID, typography


def axes(fig, box, xticks, yticks, precision):
    ax = fig.add_axes(box)
    ax.spines[:].set_visible(False)
    ax.set_xticks(xticks, [f"{x:g}" for x in xticks])
    labels = [f"{y:.{precision}f}".replace("-", "−") if y else "0" for y in yticks]
    ax.set_yticks(yticks, labels)
    ax.tick_params(length=0, pad=8, labelsize=18)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.axhline(0, color="#7890a2", linewidth=1.5)
    return ax


def trace(ax, x, y, color, marker, width):
    ax.plot(x, y, lw=width, color=color, alpha=0.15, solid_capstyle="round")
    (line,) = ax.plot([], [], lw=width, color=color, solid_capstyle="round")
    if marker == "D":
        line.set_linestyle((0, (4, 2)))
    (dot,) = ax.plot([], [], color=color, marker=marker, ms=15, mec="white", mew=1.5)
    return line, dot


def render():
    beta, *curves = np.loadtxt(RESULTS / "interpolation.csv", delimiter=",", skiprows=1).T
    fig = Figure(figsize=(1120 / 72, 628 / 72), dpi=108, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    fig.text(0.035, 0.903, "A shared offset pushes regional errors apart", size=34, weight="bold")
    tag = fig.text(0.955, 0.903, "", size=28, weight="bold", ha="right", color=BLUE)
    fig.text(0.036, 0.813, "Change in mean absolute error (dB)", size=22, weight="bold")

    main = axes(
        fig, [0.095, 0.181, 0.497, 0.60], [0, 0.25, 0.5, 0.75, 1], [-0.12, -0.08, -0.04, 0, 0.04], 2
    )
    main.set_xlim(-0.015, 1.015)
    main.set_ylim(-0.125, 0.052)
    main.set_xlabel("Fraction of final SPL shift, β", size=20, labelpad=10)
    main.axvspan(0, 0.25, color="#fdf2e9", zorder=-1)
    cursor = main.axvline(0, color="#385970", lw=2.7)
    # Shaded area shows the growing gap between the inner and supervised changes.
    gap = Polygon([[0, 0]], closed=True, fc="#bddcf0", ec="none", zorder=1)
    main.add_patch(gap)
    fig.add_artist(Rectangle((0.036, 0.876), 0.924, 0.009, fc=GRID, transform=fig.transFigure))
    progress = Rectangle((0.036, 0.876), 0, 0.009, fc=BLUE, transform=fig.transFigure)
    fig.add_artist(progress)

    detail = axes(fig, [0.737, 0.18, 0.216, 0.22], [0, 0.1, 0.2, 0.25], [-0.0006, 0, 0.0006], 4)
    detail.set_xlim(-0.008, 0.258)
    detail.set_ylim(-0.00083, 0.00104)
    detail.set_facecolor("#fdf2e9")
    detail.set_xlabel("Interpolation weight β", size=18, labelpad=8)
    fig.text(0.652, 0.452, "Supervised band at small β (dB)", color=RUST, size=22, weight="bold")
    zoom_line, zoom_dot = trace(detail, beta, curves[1], RUST, "s", 3)

    bands = [
        ("Near source", "0–10 m", BLUE, "o"),
        ("Supervised", "10–20 m", RUST, "s"),
        ("Outer", "20–40 m", TEAL, "D"),
    ]
    readings = []
    for i, (name, distance, color, marker) in enumerate(bands):
        y = 0.774 - 0.09 * i
        fig.add_artist(legend_marker(fig, 0.66, y + 0.014, marker, color))
        fig.text(0.678, y, name, color=color, size=20, weight="bold")
        fig.text(0.79, y, distance, color=MUTED, size=19)
        value = fig.text(0.962, y, "", ha="right", size=22, weight="bold", color=color)
        fig.add_artist(
            Rectangle((0.66, y - 0.027), 0.302, 0.012, fc="#e6eef3", transform=fig.transFigure)
        )
        # All three strips use the same zero and scale. Negative bars extend left.
        bar = Rectangle((0.868, y - 0.027), 0, 0.012, fc=color, transform=fig.transFigure)
        fig.add_artist(bar)
        fig.add_artist(
            Rectangle((0.867, y - 0.034), 0.002, 0.026, fc=MUTED, transform=fig.transFigure)
        )
        readings.append((*trace(main, beta, curves[i], color, marker, 5), value, bar))

    # Compress normalized figure positions into the top 496 points.
    ratio = 496 / 628
    for ax in fig.axes:
        x, y, w, h = ax.get_position().bounds
        ax.set_position([x, 1 - (1 - y) * ratio, w, h * ratio])
    for text in fig.texts:
        x, y = text.get_position()
        text.set_position((x, 1 - (1 - y) * ratio))
    for artist in fig.artists:
        if isinstance(artist, Rectangle):
            artist.set_y(1 - (1 - artist.get_y()) * ratio)
            artist.set_height(artist.get_height() * ratio)
        else:
            artist.set_ydata([1 - (1 - y) * ratio for y in artist.get_ydata()])
    bias = np.loadtxt(RESULTS / "bias.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(bias[:, 0], beta)
    residuals = []
    for i, (name, _, color, marker) in enumerate(bands):
        ax = fig.add_axes([0.044 + i * 0.324, 0.045, 0.262, 0.092])
        ax.set(xlim=(-0.26, 0.19), ylim=(-1, 1))
        ax.axis("off")
        ax.plot([-0.25, 0.18], [0, 0], color=GRID, lw=4)
        ax.plot([0, 0], [-0.31, 0.31], color=INK, lw=2)
        ax.text(0, -0.49, "Reference", size=16, ha="center", va="top", color=MUTED)
        ax.text(
            -0.25,
            1.05,
            ["Bias compensation", "Overshoot", "Misalignment"][i],
            size=21,
            color=color,
            weight="bold",
        )
        (line,) = ax.plot([], [], lw=6, color=color)
        (dot,) = ax.plot([], [], marker=marker, ms=14, mec="white", color=color)
        value = ax.text(-0.25, 0.47, "", size=18, color=INK)
        residuals.append((line, dot, value))
    fig.add_artist(
        Line2D([0.035, 0.965], [0.215, 0.215], lw=1.3, color=GRID, transform=fig.transFigure)
    )

    # Hold at the sampled minimum so the small initial decrease is legible.
    minimum = int(np.argmin(curves[1]))
    stop = int(np.searchsorted(beta, 0.25))
    indices = sorted(
        set(range(0, len(beta), 4)) | set(range(0, stop + 1, 2)) | {minimum, len(beta) - 1}
    )
    frames, durations = [], []
    for k in indices:
        tag.set_text(f"β = {beta[k]:.3f}")
        for i, (segment, marker, reading) in enumerate(residuals):
            current = bias[k, i + 1]
            segment.set_data([0, current], [0, 0])
            marker.set_data([current], [0])
            reading.set_text(f"Mean bias {current:+.3f} dB".replace("-", "−"))
        cursor.set_xdata([beta[k], beta[k]])
        progress.set_width(0.924 * beta[k])
        x = beta[: k + 1]
        gap.set_xy(
            np.column_stack(
                [np.r_[x, x[::-1]], np.r_[curves[0][: k + 1], curves[1][: k + 1][::-1]]]
            )
        )
        for series, (line, dot, value, bar) in zip(curves, readings):
            bar.set_width(series[k] * 1.7)
            line.set_data(beta[: k + 1], series[: k + 1])
            dot.set_data([beta[k]], [series[k]])
            value.set_text(f"{series[k]:+.4f}".replace("-", "−") if k else "0.0000")
        j = min(k, stop)
        zoom_line.set_data(beta[: j + 1], curves[1][: j + 1])
        zoom_dot.set_data([beta[j]], [curves[1][j]])
        zoom_dot.set_visible(k <= stop)
        canvas.draw()
        rgb = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
        if not frames:
            # Reuse one palette to keep the static labels stable between frames.
            palette = rgb.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
            palette.putpalette(palette.getpalette()[:765] + [255, 255, 255])
        frames.append(rgb.quantize(palette=palette, dither=Image.Dither.NONE))
        durations.append(70 if k <= stop else 80)
    durations[0], durations[indices.index(minimum)], durations[-1] = 300, 800, 1700
    rgb.save(ASSETS / "redistribution.png")
    frames[0].save(
        ASSETS / "redistribution.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=1,
        optimize=False,
    )


def legend_marker(fig, x, y, marker, color):
    return Line2D([x], [y], transform=fig.transFigure, marker=marker, ms=11, color=color)


if __name__ == "__main__":
    with typography():
        render()
