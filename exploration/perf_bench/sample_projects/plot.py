"""Plots for the sample-project benchmark. Reads results/*.json, writes docs/img/*.png."""
import json, statistics as st
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "docs/img"
OUT.mkdir(parents=True, exist_ok=True)
R = {k: json.loads((HERE / f"results/{f}.json").read_text()) for k, f in
     dict(single="single_thread", loaded="loaded_17", mt="threads6", sweep="thread_sweep").items()}
med = lambda xs: st.median([x for x in xs if x == x])
BASE, OURS = "#7a7f87", "#d4561b"   # upstream = grey, fork = orange

def speedup(r, p): return med(r[p]["base"]) / med(r[p]["ours"])

projs = sorted(R["single"], key=lambda p: -speedup(R["single"], p))
x = np.arange(len(projs)); w = 0.27
fig, ax = plt.subplots(figsize=(11, 4.6))
for i, (key, lab, col) in enumerate([("single", "1 thread, machine idle", "#d4561b"),
                                     ("loaded", "1 thread, all 17 at once", "#e8a27a"),
                                     ("mt", "6 threads (P-cores)", "#3b6ea5")]):
    v = [speedup(R[key], p) for p in projs]
    ax.bar(x + (i - 1) * w, v, w, label=lab, color=col)
ax.axhline(1, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(projs, rotation=40, ha="right")
ax.set_ylabel("speedup vs upstream PhysiCell 1.14.2 (×)")
ax.set_title("Sample projects: time(upstream) / time(this fork), median of 3")
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "sample_projects_speedup.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
for ax, p in zip(axes, R["sweep"]):
    ns = sorted(int(n) for n in R["sweep"][p])
    b = [med(R["sweep"][p][str(n)]["base"]) for n in ns]
    o = [med(R["sweep"][p][str(n)]["ours"]) for n in ns]
    ax.plot(ns, b, "o-", color=BASE, label="upstream"); ax.plot(ns, o, "o-", color=OURS, label="this fork")
    ax.plot(ns, [b[0] / n for n in ns], ":", color=BASE, lw=1, label="upstream, ideal")
    for n, bb, oo in zip(ns, b, o): ax.annotate(f"{bb/oo:.1f}×", (n, oo), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color=OURS)
    ax.set_title(p); ax.set_xlabel("OpenMP threads (physical P-cores)"); ax.set_xticks(ns)
    ax.set_ylim(0, None); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("wall time (s), same workload"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "sample_projects_threads.png", dpi=150); plt.close(fig)
print("ok")
