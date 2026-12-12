"""Collect the data of the dt_diffusion / solver report into CSV files (reports/<date>/dt_solver/data/).

usage: report_data.py OUT_DIR STUDY_DIR HARNESS_GUARDED HARNESS_NO_GUARD

STUDY_DIR holds runs/ (arms dt 0.01 and 0.025, HEAD extension), runs2/ (dt 0.025 default and exp_strang,
cell-step extension) and runs3/ (dt 0.05 exp_strang cn_adi, extension with the gradient fix), written by launch.py.
HARNESS_* are builds of BioFVM/tests/test_cell_step.cpp, with and without the CN_ADI_MAX_R guard.

Writes:
  episodes.csv   one row per (arm, seed): length, returns, counts, ms per gym step
  identity.csv   runs2 dt 0.025 vs runs dt 0.025, obs and rewards bit-identical or not
  accuracy.csv   field error vs dt for 4 (solver, cell step) pairs, without and with the drug_1 wall (T = 15 min)
  stability.csv  cn_adi + exp_strang without the guard: wall on for 1440 min, and wall off at 7.5 min (T = 15 min)
"""
import csv, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

out, study, h_guard, h_raw = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3]), os.path.abspath(sys.argv[4])
os.makedirs(out, exist_ok=True)
work = os.path.join(out, "_bin")
os.makedirs(work, exist_ok=True)
SEEDS = range(1001, 1301)
NORM = 512
ARMS = {  # arm id -> run-dir pattern
    "lod_0.01": "runs/s{}_dt0.01",
    "lod_0.025": "runs/s{}_dt0.025",
    "lod_es_0.025": "runs2/s{}_dt0.025_exp_strang",
    "cn_es_0.05": "runs3/s{}_dt0.05_exp_strang_cn_adi",
}

def load(arm, s):
    return np.load(os.path.join(study, ARMS[arm].format(s), "out.npz"))

# ---- episodes -------------------------------------------------------------------------------------------
eps = {a: {s: load(a, s) for s in SEEDS} for a in ARMS}
K = min(int(z["steps"]) for a in ARMS for z in eps[a].values())  # every episode of every arm is at least K steps
with open(os.path.join(out, "episodes.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "seed", "steps", "steps_cap479", "return_479", "return_full", "K", "tumor_K", "tumor_meanK",
                "M1_meanK", "M2_meanK", "M2_frac_meanK", "ms_per_step", "dt"])
    for a in ARMS:
        for s, z in eps[a].items():
            c = (z["obs"] + 1.0) * NORM
            m2f = np.mean(c[:K + 1, 3] / np.maximum(c[:K + 1, 2] + c[:K + 1, 3], 1))
            w.writerow([a, s, int(z["steps"]), min(int(z["steps"]), 479), z["rew"][:479].sum(), z["rew"].sum(), K,
                        c[K, 0], c[:K + 1, 0].mean(), c[:K + 1, 2].mean(), c[:K + 1, 3].mean(), m2f,
                        1e3 * float(z["wall"]) / int(z["steps"]), float(z["dt"])])

with open(os.path.join(out, "identity.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "identical"])
    for s in SEEDS:
        a = np.load(os.path.join(study, f"runs/s{s}_dt0.025/out.npz"))
        b = np.load(os.path.join(study, f"runs2/s{s}_dt0.025/out.npz"))
        same = a["obs"].shape == b["obs"].shape and np.array_equal(a["obs"], b["obs"]) and np.array_equal(a["rew"], b["rew"])
        w.writerow([s, int(same)])

# ---- harness --------------------------------------------------------------------------------------------
NV, NS = 63 * 63, 5
SUBS = ["anti", "pro", "drug_1", "tumor_molecule", "cytokine"]

def run(job):
    binary, solver, mode, dt, T, wall, t_off, tag = job
    path = f"{work}/{tag}_{solver}_{mode}_{dt}_{T}.bin"
    env = dict(os.environ, BIOFVM_CELL_STEP=mode, OMP_NUM_THREADS="1")
    env.pop("BIOFVM_SOLVER", None)
    if solver == "cn_adi":
        env["BIOFVM_SOLVER"] = "cn_adi"
    extra = ["10", "10", str(wall), str(t_off)] if wall else []
    subprocess.run(["taskset", "-c", "0-11", binary, str(dt), str(T), path, *extra], env=env, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    z = np.fromfile(path, dtype=np.float64)
    return job, z[:-1].reshape(NV, NS)

PAIRS = [("lod", "implicit"), ("lod", "exp_strang"), ("cn_adi", "implicit"), ("cn_adi", "exp_strang")]
DTS = [0.01, 0.025, 0.05, 0.1]
jobs = []
for case, wall in (("nowall", 0), ("wall", 1)):
    jobs.append((h_guard, "cn_adi", "exp_strang", 0.0005, 15, wall, 1e9, "ref_" + case))
    jobs += [(h_guard, s, m, dt, 15, wall, 1e9, case) for s, m in PAIRS for dt in DTS]
STAB_ON = [0.1, 0.125, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2]
STAB_OFF = [0.1, 0.2, 0.5, 1.0]
jobs += [(h_raw, "cn_adi", "exp_strang", dt, 1440, 1, 1e9, "stab_on") for dt in STAB_ON]
jobs += [(h_raw, "cn_adi", "exp_strang", dt, 15, 1, 7.5, "stab_off") for dt in STAB_OFF]
jobs += [(h_raw, "lod", "implicit", dt, 15, 1, 7.5, "stab_off") for dt in STAB_OFF]
with ThreadPoolExecutor(6) as ex:
    R = dict(ex.map(run, jobs))

with open(os.path.join(out, "accuracy.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "solver", "cell_step", "dt", "err_max", "err_drug_1", "min_drug_1"])
    for case, wall in (("nowall", 0), ("wall", 1)):
        ref = R[(h_guard, "cn_adi", "exp_strang", 0.0005, 15, wall, 1e9, "ref_" + case)]
        scale = np.maximum(np.abs(ref).max(axis=0), 1e-300)
        for s, m in PAIRS:
            for dt in DTS:
                fld = R[(h_guard, s, m, dt, 15, wall, 1e9, case)]
                e = np.abs(fld - ref).max(axis=0) / scale
                w.writerow([case, s, m, dt, e.max(), e[2], fld[:, 2].min()])

with open(os.path.join(out, "stability.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "solver", "dt", "r", "T", "min_drug_1", "max_drug_1"])
    for dt in STAB_ON:
        fld = R[(h_raw, "cn_adi", "exp_strang", dt, 1440, 1, 1e9, "stab_on")][:, 2]
        w.writerow(["wall_on", "cn_adi", dt, 30 * dt, 1440, np.nanmin(fld), np.nanmax(fld)])
    for s, m in (("cn_adi", "exp_strang"), ("lod", "implicit")):
        for dt in STAB_OFF:
            fld = R[(h_raw, s, m, dt, 15, 1, 7.5, "stab_off")][:, 2]
            w.writerow(["wall_off", s, dt, 30 * dt, 15, np.nanmin(fld), np.nanmax(fld)])
print("wrote", out, "K =", K)
