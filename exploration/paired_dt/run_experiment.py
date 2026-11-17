import os, sys, json, glob, shutil
import numpy as np
import scipy.io as sio
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_run import make_run, run, RUNS

MAX_TIME = 7200.0
SNAP = 60.0  # full_data interval (min)

def parse(d):
    out = d + "/output/episode00000000"
    res = {"t": [], "n": [], "tm_mean": [], "tm_max": [], "vol": []}
    files = sorted(glob.glob(out + "/output*_cells.mat"))
    for f in files:
        i = int(os.path.basename(f)[6:14])
        c = sio.loadmat(f)["cells"]
        typ = c[5].astype(int)
        res["t"].append(i * SNAP)
        res["n"].append([int((typ == k).sum()) for k in range(3)])
        res["vol"].append(float(c[4].sum()))
        m = sio.loadmat(f.replace("_cells.mat", "_microenvironment0.mat"))["multiscale_microenvironment"]
        res["tm_mean"].append(float(m[7].mean())); res["tm_max"].append(float(m[7].max()))
    return res

def job(args):
    name, dt, seed, ic = args
    d = make_run(name, dt, seed, MAX_TIME, ic)
    rc = run(d)
    if rc != 0:
        return {"name": name, "rc": rc}
    r = parse(d)
    r.update({"name": name, "dt": dt, "seed": seed, "ic": ic, "rc": rc})
    shutil.rmtree(d, ignore_errors=True)
    return r

if __name__ == "__main__":
    jobs = []
    for s in range(1, 13):            # design A: IC and seed vary together (like RL training)
        for dt in (0.01, 0.025):
            jobs.append((f"A_s{s}_dt{dt}", dt, s, s))
    for s in range(101, 113):         # design B: fixed IC, only the random seed varies
        for dt in (0.01, 0.025):
            jobs.append((f"B_s{s}_dt{dt}", dt, s, 1))
    out = []
    with ProcessPoolExecutor(18) as ex:
        for r in ex.map(job, jobs):
            out.append(r); print(r["name"], r["rc"], flush=True)
    json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/exp_results.json", "w"))
