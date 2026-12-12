"""Run the dt_diffusion seed study: every seed in both arms, one worker per physical P-core.
usage: launch.py RUNS_DIR EXT_DIR SEED_FIRST SEED_LAST [ARM ...]
ARM is DT[:CELL_STEP[:SOLVER[:TAG@K=V,K=V]]], CELL_STEP a BIOFVM_CELL_STEP value, SOLVER a BIOFVM_SOLVER value,
TAG@... extra environment for the episode (e.g. skipv5@PHYSICELL_SKIP_ZERO_DRAWS=1,PHYSICELL_MECH_VOXEL=5; TAG names the dir)
(default arms: 0.01 0.025). Each episode runs in RUNS_DIR/s{seed}_dt{DT}[_{CELL_STEP}][_{SOLVER}][_{TAG}]/; its physigym output is deleted, out.npz and log.txt are kept."""
import os, sys, queue, shutil, subprocess, threading

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(f"{HERE}/../..")
PY = os.path.abspath(f"{REPO}/../PhysiCell/.venv/bin/python")
CPUS = [int(c) for c in os.environ.get("LAUNCH_CPUS", "0,2,4,6,8,10").split(",")]  # i7-13800H: one logical CPU per physical P-core (12-19 are E-cores)

runs, ext, first, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
arms = sys.argv[5:] or ["0.01", "0.025"]
jobs = queue.Queue()
for seed in range(first, last + 1):
    for arm in arms:  # all arms of a seed back to back, so they see the same machine state
        jobs.put((seed, arm))

def worker(cpu):
    env = dict(os.environ, REPO=REPO, EXT=ext, PHYSIGYM_QUIET="1", OMP_NUM_THREADS="1")
    while True:
        try:
            seed, arm = jobs.get_nowait()
        except queue.Empty:
            return
        dt, mode, solver, extra = (arm.split(":") + ["", "", ""])[:4]
        tag, _, assigns = extra.partition("@")
        d = f"{runs}/s{seed}_dt{dt}" + "".join(f"_{x}" for x in (mode, solver, tag) if x)
        job_env = {k: v for k, v in env.items() if k not in ("BIOFVM_CELL_STEP", "BIOFVM_SOLVER")}
        if mode: job_env["BIOFVM_CELL_STEP"] = mode
        if solver: job_env["BIOFVM_SOLVER"] = solver
        for kv in filter(None, assigns.split(",")):
            k, v = kv.split("=", 1); job_env[k] = v
        if os.path.exists(f"{d}/out.npz"):
            continue
        os.makedirs(d, exist_ok=True)
        with open(f"{d}/log.txt", "w") as log:
            rc = subprocess.call(["taskset", "-c", str(cpu), PY, f"{HERE}/gym_driver.py", "out.npz", str(seed), dt],
                                 cwd=d, env=job_env, stdout=log, stderr=subprocess.STDOUT)
        shutil.rmtree(f"{d}/out", ignore_errors=True)
        shutil.rmtree(f"{d}/config", ignore_errors=True)
        print(f"s{seed} {arm} cpu{cpu} rc={rc}", flush=True)

threads = [threading.Thread(target=worker, args=(c,)) for c in CPUS]
for t in threads: t.start()
for t in threads: t.join()
print("ALLDONE", flush=True)
