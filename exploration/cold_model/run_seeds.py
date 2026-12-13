"""Gate 1/2 over seeds: untreated, ring_drug=1 and no-ring arms, one single-thread process per run (vroom vec-env style).
usage: python run_seeds.py WORKTREE OUTROOT N_SEEDS [max_time]   -> prints mean +- sd over seeds of n_tumor and phi at fixed times"""
import subprocess, sys, os, shutil, numpy as np
from concurrent.futures import ThreadPoolExecutor
import make_config as mc, analyse

W, O, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); T = sys.argv[4] if len(sys.argv) > 4 else "2880"
ARMS = {"untreated": (0.0, True), "ring_drug": (1.0, True), "no_ring": (0.0, False)}
os.makedirs(f"{W}/config/cold", exist_ok=True)

def one(arm, seed):
    d = f"{O}/{arm}_s{seed}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    cfg = f"{W}/config/cold/{arm}_s{seed}.xml"; drug, ring = ARMS[arm]
    mc.build(f"{W}/config/PhysiCell_settings.xml", cfg, drug, ring, seed, float(T))
    env = dict(os.environ, PHYSICELL_N_EPISODES="1", OMP_NUM_THREADS="1")
    subprocess.run([f"{W}/project", cfg], cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return arm, seed, analyse.series(f"{d}/output/episode00000000")

with ThreadPoolExecutor(max_workers=min(15, len(ARMS) * N)) as ex:
    res = list(ex.map(lambda a: one(*a), [(a, s) for a in ARMS for s in range(1, N + 1)]))
for arm in ARMS:
    runs = [np.array(r) for a, s, r in res if a == arm]
    print(f"== {arm} (n={len(runs)} seeds); cols: t, tumor, phi (mean ± sd)")
    for i in range(0, runs[0].shape[0], max(1, runs[0].shape[0] // 8)):
        t = runs[0][i, 0]; nt = [r[i, 1] for r in runs]; ph = [r[i, 4] for r in runs]
        print(f"  t={t:5.0f}  tumor {np.mean(nt):6.1f} ± {np.std(nt, ddof=1):5.1f}   phi {np.mean(ph):.3f} ± {np.std(ph, ddof=1):.3f}")
