"""Figures for SPEEDUPS_EXPLAINED.pdf.

Every number is copied from ../REPORT.md or from the sections of SPEEDUPS_EXPLAINED.tex that
cite REPORT.md. Nothing is re-measured here.
Run: python3 make_figures.py   -> writes fig_*.pdf next to this file.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent

OLD = "#BDBDBD"   # before
NEW = "#2A7AB0"   # after
GRN = "#2E8B57"   # gain labels
GRID = "#E6E6E6"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#2B2B2B",
    "xtick.color": "#2B2B2B",
    "ytick.color": "#2B2B2B",
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def label_bars(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()),
                    (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color="#2B2B2B")


def grid_y(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# A. Gym step, image mode, disc config (SPEEDUPS_EXPLAINED.tex sec. "In one paragraph")
def fig_journey():
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    labels = ["Yesterday morning", "Now"]
    vals = [121, 51]
    bars = ax.barh(labels, vals, color=[OLD, NEW], height=0.55)
    ax.invert_yaxis()
    for b, v in zip(bars, vals):
        ax.annotate(f"{v} ms", (v, b.get_y() + b.get_height() / 2), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 140)
    ax.set_xlabel("ms per gym step (image mode, disc dosing, one core)")
    ax.text(140, 0.5, "2.4×", ha="right", va="center", color=GRN,
            fontsize=13, fontweight="bold")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, "fig_journey")


# B. Diffusion step by grid size (REPORT.md part 1, "Diffusion step only")
def fig_diffusion():
    grids = ["63×63", "128×128", "256×256"]
    old = [51.8, 194, 907]
    new = [21.9, 97, 694]
    x = np.arange(len(grids))
    w = 0.36
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    b1 = ax.bar(x - w / 2, old, w, color=OLD, label="before")
    b2 = ax.bar(x + w / 2, new, w, color=NEW, label="after")
    label_bars(ax, b1, "{:.0f}")
    label_bars(ax, b2, "{:.0f}")
    ax.set_xticks(x, [f"{g}\n{o / n:.2f}× faster" for g, o, n in zip(grids, old, new)])
    ax.set_xlabel("grid size (5 substrates, 1 thread)")
    ax.set_ylabel("µs per diffusion step")
    ax.set_ylim(0, 1050)
    ax.legend(frameon=False, loc="upper right")
    grid_y(ax)
    save(fig, "fig_diffusion")


# C. Fused x-sweep kernel on its own (REPORT.md part 2, "x-sweep alone")
def fig_xsweep():
    grids = ["63×63", "128×128", "256×256"]
    old = [15.9, 73, 583]
    fused = [9.0, 40, 333]
    x = np.arange(len(grids))
    w = 0.36
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    b1 = ax.bar(x - w / 2, old, w, color=OLD, label="before")
    b2 = ax.bar(x + w / 2, fused, w, color=NEW, label="fused (adopted)")
    label_bars(ax, b1, "{:.0f}")
    label_bars(ax, b2, "{:.0f}")
    ax.set_xticks(x, [f"{g}\n{o / f:.2f}× faster" for g, o, f in zip(grids, old, fused)])
    ax.set_xlabel("grid size (4 diffusing substrates)")
    ax.set_ylabel("µs per x-sweep")
    ax.set_ylim(0, 680)
    ax.legend(frameon=False, loc="upper left")
    grid_y(ax)
    save(fig, "fig_xsweep")


# D. Classic 2D cumulative (REPORT.md part 2, "Classic project, 2D")
def fig_2d_cumulative():
    steps = ["Baseline", "+ by reference", "+ mechanics\npre-filter", "+ fused\nx-sweep"]
    secs = [2.92, 2.73, 2.57, 2.24]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    bars = ax.bar(steps, secs, color=[OLD, "#8FBCDB", "#5A9FCB", NEW], width=0.6)
    label_bars(ax, bars, "{:.2f} s")
    for b, s in zip(bars, secs):
        ax.text(b.get_x() + b.get_width() / 2, s / 2, f"{2.92 / s:.2f}×", ha="center",
                color="white", fontweight="bold", fontsize=9.5)
    ax.set_ylabel("main-loop wall time (s)")
    ax.set_ylim(0, 3.4)
    grid_y(ax)
    save(fig, "fig_2d_cumulative")


# E. Classic 3D (REPORT.md part 2, "Classic project, 3D")
def fig_3d():
    threads = ["1 thread", "6 threads"]
    old = [15.45, 3.41]
    new = [5.70, 1.49]
    x = np.arange(2)
    w = 0.36
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    b1 = ax.bar(x - w / 2, old, w, color=OLD, label="before")
    b2 = ax.bar(x + w / 2, new, w, color=NEW, label="after")
    label_bars(ax, b1, "{:.2f} s")
    label_bars(ax, b2, "{:.2f} s")
    ax.set_xticks(x, [f"{t}\n{o / n:.2f}× faster" for t, o, n in zip(threads, old, new)])
    ax.set_ylabel("wall time, 30 min simulated (s)")
    ax.set_ylim(0, 18.5)
    ax.legend(frameon=False, loc="upper right")
    grid_y(ax)
    save(fig, "fig_3d")


# F. Throughput with parallel envs (REPORT.md part 1 throughput table, influx config)
def fig_throughput():
    labels = ["1 env\nP-core", "6 envs\nP-cores", "12 envs\nP-core threads",
              "8 envs\nE-cores", "20 envs\nall CPUs"]
    old = [8.4, 42.6, 37.7, 25.6, 46.4]
    new = [12.3, 54.6, 58.0, 35.1, 72.8]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    b1 = ax.bar(x - w / 2, old, w, color=OLD, label="before")
    b2 = ax.bar(x + w / 2, new, w, color=NEW, label="after")
    label_bars(ax, b1, "{:.0f}")
    label_bars(ax, b2, "{:.0f}")
    ax.set_xticks(x, labels)
    ax.set_ylabel("gym steps per second (all envs)")
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, loc="upper left")
    grid_y(ax)
    save(fig, "fig_throughput")


# G. Observation builders, before/after (SPEEDUPS_EXPLAINED.tex sec. 4 table)
def fig_observations():
    names = ["Substance images (5)", "Macrophage M1/M2 images", "Cell images (3)",
             "Scalar substance features"]
    before = [15.6, 3.5, 1.2, 7.0]
    after = [0.28, 0.45, 0.09, 0.17]
    y = np.arange(len(names))
    h = 0.36
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    b1 = ax.barh(y - h / 2, before, h, color=OLD, label="before")
    b2 = ax.barh(y + h / 2, after, h, color=NEW, label="now")
    ax.set_xscale("log")
    ax.set_xlim(0.05, 60)
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_width():g} ms", (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("ms per gym step (log scale)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, "fig_observations")


if __name__ == "__main__":
    fig_journey()
    fig_diffusion()
    fig_xsweep()
    fig_2d_cumulative()
    fig_3d()
    fig_throughput()
    fig_observations()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*.pdf")))
