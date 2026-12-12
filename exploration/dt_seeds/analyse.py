"""Compare the two dt_diffusion arms of the seed study.
usage: analyse.py RUNS_DIR [ARM_A ARM_B]   (ARM = run-dir suffix after "_dt", e.g. 0.025 or 0.025_exp_strang)
Per seed both arms share IC, seed and action sequence; trajectories still diverge, so the test is on distributions.
Reports Welch t, Mann-Whitney, KS, the paired-by-seed difference, and the 95% CI of the difference in SD units (d)."""
import glob, os, re, sys
import numpy as np
from scipy import stats

runs = sys.argv[1]
dta, dtb = (sys.argv[2:4] if len(sys.argv) > 3 else ["0.01", "0.025"])
OBS = ["tumor", "t_cell", "M1", "M2"]
NORM = 512

def load(dt):
    out = {}
    for f in glob.glob(f"{runs}/s*_dt{dt}/out.npz"):
        seed = int(re.search(r"/s(\d+)_dt", f).group(1))
        z = np.load(f)
        out[seed] = {k: z[k] for k in ("obs", "rew", "steps", "wall")}
    return out

A, B = load(dta), load(dtb)
seeds = sorted(set(A) & set(B))
fails = sorted(set().union(A, B) ^ set(seeds))
print(f"episodes: {len(A)} at dt {dta}, {len(B)} at dt {dtb}; {len(seeds)} complete pairs; unpaired seeds: {fails or 'none'}")
K = min(min(int(A[s]["steps"]), int(B[s]["steps"])) for s in seeds)  # every episode is at least K steps long
print(f"common prefix: K = {K} gym steps\n")

def counts(ep, i):  # observation slot back to a cell count
    return (ep["obs"][:, i] + 1.0) * NORM

metrics = {
    "episode length (steps)": lambda e: float(e["steps"]),
    f"return, first {K} steps": lambda e: float(e["rew"][:K].sum()),
    "return, full episode": lambda e: float(e["rew"].sum()),
}
for i, name in enumerate(OBS):
    metrics[f"{name} count at step {K}"] = (lambda i: lambda e: float(counts(e, i)[K]))(i)
    metrics[f"{name} count, mean over first {K}"] = (lambda i: lambda e: float(counts(e, i)[:K + 1].mean()))(i)
metrics["M2 fraction of macrophages, mean"] = lambda e: float(np.mean(counts(e, 3)[:K + 1] / np.maximum(counts(e, 2)[:K + 1] + counts(e, 3)[:K + 1], 1)))

print(f"{'metric':42s} {'mean ' + dta:>11s} {'mean ' + dtb:>11s} {'diff':>9s} {'95% CI of diff':>20s} {'d CI':>15s} {'rho':>5s} {'p_welch':>8s} {'p_MW':>7s} {'p_KS':>7s}")
for name, f in metrics.items():
    a = np.array([f(A[s]) for s in seeds]); b = np.array([f(B[s]) for s in seeds])
    if a.std() == 0 and b.std() == 0:
        print(f"{name:42s} constant"); continue
    diff = b - a
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    lo, hi = diff.mean() - 1.96 * se, diff.mean() + 1.96 * se
    rho = np.corrcoef(a, b)[0, 1]
    print(f"{name:42s} {a.mean():11.3f} {b.mean():11.3f} {diff.mean():9.3f} [{lo:8.3f}, {hi:8.3f}] [{lo / pooled:+.2f}, {hi / pooled:+.2f}] {rho:5.2f} "
          f"{stats.ttest_ind(a, b, equal_var=False).pvalue:8.3f} {stats.mannwhitneyu(a, b).pvalue:7.3f} {stats.ks_2samp(a, b).pvalue:7.3f}")

ms_a = np.array([1e3 * A[s]["wall"] / A[s]["steps"] for s in seeds])
ms_b = np.array([1e3 * B[s]["wall"] / B[s]["steps"] for s in seeds])
ratio = ms_a / ms_b
print(f"\nspeed (wall time from reset to episode end, 1 thread, one worker per physical P-core):")
print(f"  ms per gym step: dt {dta} median {np.median(ms_a):.1f} (IQR {np.percentile(ms_a, 25):.1f}-{np.percentile(ms_a, 75):.1f}), "
      f"dt {dtb} median {np.median(ms_b):.1f} (IQR {np.percentile(ms_b, 25):.1f}-{np.percentile(ms_b, 75):.1f})")
print(f"  paired speedup per seed: median {np.median(ratio):.2f}x (IQR {np.percentile(ratio, 25):.2f}-{np.percentile(ratio, 75):.2f}x)")
print(f"  total episode time: {sum(A[s]['wall'] for s in seeds) / 60:.1f} vs {sum(B[s]['wall'] for s in seeds) / 60:.1f} min "
      f"({sum(A[s]['wall'] for s in seeds) / sum(B[s]['wall'] for s in seeds):.2f}x)")
