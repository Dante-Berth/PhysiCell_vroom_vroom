"""Accuracy of the BIOFVM_CELL_STEP modes in the classic `project` (moving cells, no drug actions).
usage: run_accuracy.py WORK_DIR BASE_PROJECT MOD_PROJECT [n_ic] [--static]
--static: dt_mechanics = dt_phenotype = 1e6 min and 15 min runs, so cells neither move nor change rates;
the field error is then purely numerical (moving cells diverge between runs, which swamps it).
BASE_PROJECT: binary built from the commit before BIOFVM_CELL_STEP; MOD_PROJECT: binary with it.
Runs every (IC, mode, dt) on the E-cores (12-19), then writes WORK_DIR/results.json for analyse_accuracy.py.
Reference per IC: exp_strang at dt 0.001 (implicit at dt 0.001 is also run, to measure the reference's own error)."""
import json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(f"{HERE}/../..")
work, base_bin, mod_bin = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
STATIC = "--static" in sys.argv
args = [a for a in sys.argv if a != "--static"]
n_ic = int(args[4]) if len(args) > 4 else 3
MAX_TIME, SAVE = (15.0, 5.0) if STATIC else (60.0, 15.0)
CPUS = list(range(12, 20))
MODES = ["implicit", "exp", "implicit_strang", "exp_strang"]
DTS = [0.01, 0.025, 0.05, 0.1]
COUNTS = {"tumor": 64, "t_cell": 8, "macrophage": 32}  # physigym generation counts

def make_ic(path, seed):
    rng = np.random.default_rng(seed)
    with open(path, "w") as f:
        f.write("x,y,z,type\n")
        for typ, n in COUNTS.items():
            for x, y in rng.uniform(1.0, 62.0, size=(n, 2)):
                f.write(f"{x:.6f},{y:.6f},0.000000,{typ}\n")

def make_dir(name, dt, seed, ic):
    d = f"{work}/runs/{name}"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(f"{d}/config")
    shutil.copy(f"{REPO}/config/cell_rules.csv", f"{d}/config/")
    shutil.copy(ic, f"{d}/config/ic.csv")
    x = open(f"{REPO}/config/PhysiCell_settings.xml").read()
    subs = [
        (r'(<dt_diffusion units="min">)[^<]*<', rf"\g<1>{dt}<"),
        (r'(<max_time units="min">)[^<]*<', rf"\g<1>{MAX_TIME}<"),
        (r"(<random_seed>)[^<]*<", rf"\g<1>{seed}<"),
        (r"(<omp_num_threads>)[^<]*<", r"\g<1>1<"),
        (r'(<full_data>\s*<interval units="min">)[^<]*(</interval>\s*<enable>)[^<]*<', rf"\g<1>{SAVE}\g<2>true<"),
        (r'(<cell_positions type="csv" enabled="true">\s*<folder>)[^<]*(</folder>\s*<filename>)[^<]*<', r"\g<1>./config\g<2>ic.csv<"),
    ]
    if STATIC:
        subs += [(r'(<dt_mechanics units="min">)[^<]*<', r"\g<1>1e6<"), (r'(<dt_phenotype units="min">)[^<]*<', r"\g<1>1e6<")]
    for pat, rep in subs:
        x, n = re.subn(pat, rep, x)
        assert n == 1, pat
    open(f"{d}/config/PhysiCell_settings.xml", "w").write(x)
    return d

def run(job):
    name, binary, mode, dt, seed, ic = job
    d = make_dir(name, dt, seed, ic)
    env = dict(os.environ, PHYSICELL_N_EPISODES="1", OMP_NUM_THREADS="1")
    env.pop("BIOFVM_CELL_STEP", None)
    if mode != "base":
        env["BIOFVM_CELL_STEP"] = mode
    with open(f"{d}/stdout.txt", "w") as log:
        rc = subprocess.call(["taskset", "-c", "12-19", binary, "config/PhysiCell_settings.xml"], cwd=d, env=env,
                             stdout=log, stderr=subprocess.STDOUT)
    print(name, "rc", rc, flush=True)
    return name, rc

os.makedirs(f"{work}/ics", exist_ok=True)
jobs = []
for i in range(n_ic):
    ic = f"{work}/ics/ic{i}.csv"
    make_ic(ic, 1000 + i)
    seed = 7 + i
    jobs.append((f"ic{i}_ref_exp_strang_0.001", mod_bin, "exp_strang", 0.001, seed, ic))
    jobs.append((f"ic{i}_ref_implicit_0.001", mod_bin, "implicit", 0.001, seed, ic))
    jobs.append((f"ic{i}_base_0.01", base_bin, "base", 0.01, seed, ic))
    for mode in MODES:
        for dt in DTS:
            jobs.append((f"ic{i}_{mode}_{dt}", mod_bin, mode, dt, seed, ic))
with ThreadPoolExecutor(len(CPUS)) as ex:
    res = dict(ex.map(run, jobs))
json.dump({"static": STATIC, "jobs": [list(j) for j in jobs], "rc": res, "max_time": MAX_TIME, "save": SAVE}, open(f"{work}/results.json", "w"), indent=1)
print("ALLDONE")
