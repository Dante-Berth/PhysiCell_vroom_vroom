"""BioFVM-only vs full fork vs upstream. Reads results/biofvm_1t.json, biofvm_6t.json; writes docs/img/sample_projects_biofvm*.png
and prints the markdown table rows."""
import json, math, statistics as st
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "docs/img"
med = lambda xs: st.median([x for x in xs if x == x])
D = {k: json.loads((HERE / f"results/biofvm_{k}.json").read_text()) for k in ("1t", "6t")}
def sp(r, p, tree): return med(r[p]["base"]) / med(r[p][tree])
projs = sorted(D["1t"], key=lambda p: -sp(D["1t"], p, "biofvm"))
BF, FULL, UP = "#3b6ea5", "#d4561b", "#7a7f87"
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, k, title in zip(axes, ("1t", "6t"), ("1 thread", "6 threads (P-cores)")):
    x = np.arange(len(projs)); w = 0.38
    ax.bar(x - w/2, [sp(D[k], p, "biofvm") for p in projs], w, color=BF, label="BioFVM changes only (upstream core + modules)")
    ax.bar(x + w/2, [sp(D[k], p, "ours") for p in projs], w, color=FULL, label="full fork (BioFVM + core)")
    ax.axhline(1, color="k", lw=0.8); ax.set_title(title)
    ax.set_xticks(x); ax.set_xticklabels(projs, rotation=60, ha="right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("speedup vs upstream PhysiCell 1.14.2 (×)"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "sample_projects_biofvm.png", dpi=150); plt.close(fig)

# share of the full speedup that BioFVM alone delivers (log scale)
fig, ax = plt.subplots(figsize=(7, 4.4))
share = {p: math.log(sp(D["1t"], p, "biofvm")) / math.log(sp(D["1t"], p, "ours")) * 100 if sp(D["1t"], p, "ours") > 1.05 else float("nan") for p in projs}
ps = [p for p in projs if share[p] == share[p]]
ax.barh(range(len(ps)), [share[p] for p in ps], color=BF)
ax.axvline(100, color="k", lw=0.8); ax.set_yticks(range(len(ps))); ax.set_yticklabels(ps, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("share of the full-fork speedup (log scale) that comes from the BioFVM changes alone, %  (1 thread)")
ax.xaxis.label.set_size(8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "sample_projects_biofvm_share.png", dpi=150); plt.close(fig)

gm = lambda k, tree: math.exp(sum(math.log(sp(D[k], p, tree)) for p in projs) / len(projs))
for p in projs:
    a = med(D["1t"][p]["base"]); b = med(D["1t"][p]["biofvm"]); c = med(D["1t"][p]["ours"])
    a6 = med(D["6t"][p]["base"]); b6 = med(D["6t"][p]["biofvm"]); c6 = med(D["6t"][p]["ours"])
    print(f"| {p} | {a:.2f} → {b:.2f} (**{a/b:.1f}×**) | {a:.2f} → {c:.2f} ({a/c:.1f}×) | {a6:.2f} → {b6:.2f} ({a6/b6:.1f}×) | {a6:.2f} → {c6:.2f} ({a6/c6:.1f}×) |")
print(f"| **geometric mean** | **{gm('1t','biofvm'):.2f}×** | {gm('1t','ours'):.2f}× | {gm('6t','biofvm'):.2f}× | {gm('6t','ours'):.2f}× |")
print("min/max biofvm 1t:", min(sp(D['1t'],p,'biofvm') for p in projs), max(sp(D['1t'],p,'biofvm') for p in projs))
print("median share %:", st.median(share[p] for p in ps))
