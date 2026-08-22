"""Joint-histogram figures (one grouped bar chart per attribute).

Each figure is saved both as PDF (vector, embedded by LaTeX) and PNG (embedded in the
Word document).  The three classes use a fixed, colour-vision-deficiency-safe
categorical palette; the exact counts are always available in the accompanying
tables, so no value labels are drawn on the bars.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from .data import ATTRIBUTE_NAMES, CLASS_NAMES, CLASSES  # noqa: E402
from .probabilities import AttributeStats  # noqa: E402

#: Categorical palette (blue, orange, aqua) - validated CVD-safe for all pairs.
CLASS_COLOURS: dict[int, str] = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}

_INK = "#0b0b0b"
_MUTED = "#52514e"
_GRID = "#e1e0d9"
_AXIS = "#c3c2b7"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.edgecolor": _AXIS,
        "axes.labelcolor": _INK,
        "xtick.color": _MUTED,
        "ytick.color": _MUTED,
        "axes.titlecolor": _INK,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def _style_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def draw_joint_histogram(
    stats: AttributeStats,
    ax: plt.Axes,
    *,
    title: str | None = None,
    compact: bool = False,
    bins: list[int] | None = None,
) -> None:
    """Grouped bar chart of N(C, r_i); ``bins`` restricts the chart to a subset of bins."""
    b = stats.binning
    bins = [int(i) for i in b.bin_ids] if bins is None else list(bins)
    cols = [i - 1 for i in bins]
    x = np.arange(len(bins))
    n_series = len(CLASSES)
    group_width = 0.78
    bar_width = group_width / n_series
    gap = 0.035  # fraction of a slot left empty between adjacent bars

    for k, c in enumerate(CLASSES):
        offset = (k - (n_series - 1) / 2) * bar_width
        ax.bar(
            x + offset,
            stats.counts[k, cols],
            width=bar_width - gap,
            color=CLASS_COLOURS[c],
            label=CLASS_NAMES[c],
            linewidth=0,
        )

    if compact:
        labels = [f"$r_{{{i}}}$" for i in bins]
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_xlabel(
            f"{stats.attribute} bins: $w={b.width:.2f}$, $r_1$ starts at {b.edges[0]:.1f}, $r_{{10}}$ ends at {b.edges[-1]:.1f}",
            fontsize=8,
        )
    else:
        labels = [f"$r_{{{i}}}$\n{b.interval_label(i)}" for i in bins]
        ax.set_xticks(x, labels, fontsize=7)
        ax.set_xlabel(f"{ATTRIBUTE_NAMES[stats.attribute]} ({stats.attribute}), bin width = {b.width:.2f}")
    ax.set_ylabel("count  $N(C, r_i)$")
    ax.set_title(title or f"Joint histogram of {ATTRIBUTE_NAMES[stats.attribute]} ({stats.attribute})", loc="left", fontsize=10)
    ax.legend(title=None, loc="upper right", ncols=1)
    _style_axes(ax)


def save_histogram(stats: AttributeStats, out_dir: Path, stem: str | None = None) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = stem or f"hist_{stats.attribute}"
    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=100)
    draw_joint_histogram(stats, ax)
    fig.tight_layout()
    paths = {"pdf": out_dir / f"{stem}.pdf", "png": out_dir / f"{stem}.png"}
    fig.savefig(paths["pdf"])
    fig.savefig(paths["png"], dpi=220)
    plt.close(fig)
    return paths


def save_overview(
    all_stats: dict[str, AttributeStats],
    out_dir: Path,
    stem: str = "hist_overview",
    *,
    bins: dict[str, list[int]] | None = None,
    compact: bool = True,
    figsize: tuple[float, float] = (9.5, 5.0),
) -> dict[str, Path]:
    """2x2 panel of the four joint histograms; ``bins`` optionally restricts each attribute to a subset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=100)
    for k, (ax, (attr, stats)) in enumerate(zip(axes.ravel(), all_stats.items())):
        sel = None if bins is None else bins[attr]
        draw_joint_histogram(stats, ax, title=f"{ATTRIBUTE_NAMES[attr]} ({attr})", compact=compact, bins=sel)
        if not compact:
            ax.set_xlabel("")
        if k:  # one legend is enough for the whole panel
            ax.get_legend().remove()
    fig.tight_layout()
    paths = {"pdf": out_dir / f"{stem}.pdf", "png": out_dir / f"{stem}.png"}
    fig.savefig(paths["pdf"])
    fig.savefig(paths["png"], dpi=200)
    plt.close(fig)
    return paths
