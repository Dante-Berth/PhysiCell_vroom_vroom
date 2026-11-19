"""Seed study: upstream vs fork, final agent counts over many seeds. Reads results/seeds.json, writes
results/seeds_summary.json and docs/img/sample_projects_seeds*.png."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "docs/img"
R = json.loads((HERE / "results/seeds.json").read_text())
BASE, OURS = "#7a7f87", "#d4561b"
rng = np.random.default_rng(0)

def arr(p, tree):
    d = R[p][tree]; seeds = sorted(d, key=int)
    return seeds, np.array([d[s]["agents"] if d[s]["agents"] is not None else np.nan for s in seeds], float)

rows = {}
for p in sorted(R):
    s, a = arr(p, "base"); _, b = arr(p, "ours")
    ok = ~np.isnan(a) & ~np.isnan(b); a, b = a[ok], b[ok]
    row = dict(n=int(ok.sum()), base_mean=float(a.mean()), ours_mean=float(b.mean()),
               base_sd=float(a.std(ddof=1)), ours_sd=float(b.std(ddof=1)),
               same_seed_equal=int((a == b).sum()),
               distinct_base=int(len(set(a))), distinct_ours=int(len(set(b))))
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    if sd == 0 and a.mean() == b.mean():
        row.update(d=0.0, d_lo=0.0, d_hi=0.0, p_mwu=1.0, p_ks=1.0, const=True)
    else:
        d = (b.mean() - a.mean()) / sd if sd > 0 else np.inf
        boots = []
        for _ in range(2000):
            i = rng.integers(0, len(a), len(a)); j = rng.integers(0, len(b), len(b))
            s2 = np.sqrt((a[i].var(ddof=1) + b[j].var(ddof=1)) / 2)
            if s2 > 0: boots.append((b[j].mean() - a[i].mean()) / s2)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        row.update(d=float(d), d_lo=float(lo), d_hi=float(hi),
                   p_mwu=float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue),
                   p_ks=float(stats.ks_2samp(a, b).pvalue), const=False)
    row["rel_diff_mean_pct"] = float(100 * (b.mean() - a.mean()) / a.mean())
    rows[p] = row
(HERE / "results/seeds_summary.json").write_text(json.dumps(rows, indent=1))

# Figure 1: paired per-seed difference (fork - upstream, same seed) in units of the SD over seeds
def paired(p):
    _, a = arr(p, "base"); _, b = arr(p, "ours"); ok = ~np.isnan(a) & ~np.isnan(b)
    return a[ok], b[ok]
for p in rows:
    a, b = paired(p); dd = b - a
    rows[p]["paired_mean_diff"] = float(dd.mean()); rows[p]["paired_max_abs_diff"] = float(np.abs(dd).max())
    rows[p]["p_wilcoxon"] = float(stats.wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0
(HERE / "results/seeds_summary.json").write_text(json.dumps(rows, indent=1))
ps = sorted(rows, key=lambda p: -rows[p]["paired_max_abs_diff"] / max(rows[p]["base_sd"], 1e-9))
fig, ax = plt.subplots(figsize=(8, 5.2)); y = np.arange(len(ps))
for k, p in enumerate(ps):
    a, b = paired(p); sd = a.std(ddof=1)
    z = (b - a) / sd if sd > 0 else np.zeros(len(a))
    ax.scatter(z, np.full(len(z), k) + rng.uniform(-0.18, 0.18, len(z)), s=14, color=OURS, alpha=0.6, linewidths=0)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(y); ax.set_yticklabels([f"{p}  ({rows[p]['same_seed_equal']}/{rows[p]['n']} identical)" for p in ps])
ax.set_xlabel("(fork − upstream) / SD over seeds, one dot per seed")
ax.set_title("Same seed, both builds: difference in final agent count")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "sample_projects_seeds_effect.png", dpi=150); plt.close(fig)

# Figure 2: per-seed scatter, fork vs upstream, same seed
fig, axes = plt.subplots(3, 6, figsize=(12.5, 6.4))
for ax, p in zip(axes.ravel(), sorted(R)):
    _, a = arr(p, "base"); _, b = arr(p, "ours")
    lo, hi = np.nanmin([a, b]), np.nanmax([a, b])
    pad = max(1, 0.05 * (hi - lo)); ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=BASE, lw=1)
    jit = rng.normal(0, 0.0, len(a))
    ax.scatter(a, b, s=12, color=OURS, alpha=0.8)
    ax.set_title(p, fontsize=8); ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axes.ravel()[len(R):]: ax.axis("off")
fig.supxlabel("upstream: final agents (seed s)", fontsize=9); fig.supylabel("fork: final agents (same seed s)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "sample_projects_seeds_scatter.png", dpi=150); plt.close(fig)

ps_all = [rows[p]["p_mwu"] for p in rows if not rows[p]["const"]]
print(f"{len(rows)} projects; {sum(r['const'] for r in rows.values())} constant & equal")
for p, r in rows.items():
    print(f"{p:18s} n={r['n']} up {r['base_mean']:9.1f}±{r['base_sd']:7.1f} fork {r['ours_mean']:9.1f}±{r['ours_sd']:7.1f} "
          f"d={r['d']:+.2f} [{r['d_lo']:+.2f},{r['d_hi']:+.2f}] MWU p={r['p_mwu']:.3f} KS p={r['p_ks']:.3f} same-seed equal {r['same_seed_equal']}/{r['n']}")
print("MWU p<0.05:", sum(p < 0.05 for p in ps_all), "of", len(ps_all), "| min p", min(ps_all))
