"""Data of the 12 Dec 2026 update of the dt_diffusion / solver report (section F).

usage: update_data.py REPORT_DIR STUDY_RUNS BENCH_DIR

STUDY_RUNS: exploration/output/accel_2026-12-12/runs (launch.py, five arms, seeds 1001-1300, default extension with
the faster UniformRandom). BENCH_DIR: exploration/perf_bench/rebench_2026-12-12 (ladder_*.json, results_projects.json).

Writes into REPORT_DIR/data/:
  episodes_update.csv  one row per (arm, seed), same metrics as episodes.csv plus the length in simulated minutes
  identity_update.csv  arms 0.01 and 0.025 of STUDY_RUNS vs episodes.csv of the report: same length and return
  bench_*.json         copies of the benchmark results
"""
import csv, os, shutil, sys
import numpy as np

out, runs, bench = sys.argv[1], sys.argv[2], sys.argv[3]
data = os.path.join(out, "data")
SEEDS = range(1001, 1301)
NORM = 512
ARMS = {"lod_0.01": ("0.01", 0.01), "lod_0.025": ("0.025", 0.025), "lod_es_0.05": ("0.05_exp_strang", 0.05),
        "lod_es_0.1": ("0.1_exp_strang", 0.1), "skipv5_0.025": ("0.025_skipv5", 0.025)}
eps = {a: {s: np.load(f"{runs}/s{s}_dt{suf}/out.npz") for s in SEEDS} for a, (suf, _) in ARMS.items()}
K = min(int(z["steps"]) for a in ARMS for z in eps[a].values())
with open(os.path.join(data, "episodes_update.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "seed", "steps", "minutes", "minutes_cap7200", "return_full", "return_K", "K", "tumor_K",
                "tumor_meanK", "M1_meanK", "M2_meanK", "M2_frac_meanK", "ms_per_step", "dt"])
    for a, (_, dt) in ARMS.items():
        for s, z in eps[a].items():
            c = (z["obs"] + 1.0) * NORM
            m2f = np.mean(c[:K + 1, 3] / np.maximum(c[:K + 1, 2] + c[:K + 1, 3], 1))
            n = int(z["steps"])
            minutes = n * (15.0 + dt)  # each physicell_step call runs dt_gym/dt + 1 diffusion steps (section F)
            w.writerow([a, s, n, minutes, min(minutes, 7200.0), z["rew"].sum(), z["rew"][:K].sum(), K, c[K, 0],
                        c[:K + 1, 0].mean(), c[:K + 1, 2].mean(), c[:K + 1, 3].mean(), m2f,
                        1e3 * float(z["wall"]) / n, dt])

old = {(r["arm"], int(r["seed"])): r for r in csv.DictReader(open(os.path.join(data, "episodes.csv")))}
with open(os.path.join(data, "identity_update.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "seed", "identical"])
    for a in ("lod_0.01", "lod_0.025"):
        for s, z in eps[a].items():
            r = old[(a, s)]
            same = int(z["steps"]) == int(r["steps"]) and repr(float(z["rew"].sum())) == r["return_full"]
            w.writerow([a, s, int(same)])

for name in ("ladder_enh_vs_enh2.json", "ladder_orig_vs_enh2.json", "ladder_enh_vs_enh2_optin.json",
             "results_projects.json"):
    p = os.path.join(bench, name)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(data, "bench_" + name.replace("results_", "")))
print("K =", K)
