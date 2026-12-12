"""Field error of each BIOFVM_CELL_STEP mode vs dt, with static agents at the config's rates (BioFVM/tests/test_cell_step.cpp).
usage: cell_step_harness.py TEST_BINARY WORK_DIR [T] [MACRO_PRO MACRO_ANTI]
Reference: exp_strang at dt 0.0005; its own error is estimated against dt 0.00025.
Error = max over voxels |rho - rho_ref| / max |rho_ref|, per substrate (as exploration/test_dt_ideas.py)."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

binary, work = os.path.abspath(sys.argv[1]), sys.argv[2]
T = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
macro = sys.argv[4:6] if len(sys.argv) > 5 else ["10", "10"]
SUBS = ["anti", "pro", "drug_1", "tumor_mol", "cytokine"]
MODES = ["implicit", "exp", "implicit_strang", "exp_strang"]
DTS = [0.005, 0.01, 0.025, 0.05, 0.1]
NV, NS = 63 * 63, 5
os.makedirs(work, exist_ok=True)

def run(job):
    mode, dt = job
    out = f"{work}/{mode}_{dt}.bin"
    env = dict(os.environ, BIOFVM_CELL_STEP=mode, OMP_NUM_THREADS="1")
    subprocess.run(["taskset", "-c", "12-19", binary, str(dt), str(T), out, *macro], env=env, check=True)
    z = np.fromfile(out, dtype=np.float64)
    return job, (z[:-1].reshape(NV, NS), z[-1])

jobs = [("exp_strang", 0.0005), ("exp_strang", 0.00025), ("implicit", 0.0005)] + [(m, dt) for m in MODES for dt in DTS]
with ThreadPoolExecutor(8) as ex:
    R = dict(ex.map(run, jobs))

ref = R[("exp_strang", 0.0005)][0]
def err(f):
    return np.abs(f - ref).max(axis=0) / np.maximum(np.abs(ref).max(axis=0), 1e-300)

print(f"T = {T} min, macrophage pro/anti secretion = {macro[0]}/{macro[1]} 1/min (x V_cell/V_voxel = 2)")
print(f"reference error (exp_strang 0.0005 vs 0.00025): {err(R[('exp_strang', 0.00025)][0]).max():.1e}; "
      f"implicit 0.0005 vs ref: {err(R[('implicit', 0.0005)][0]).max():.1e}")
print(f"field max per substrate in ref: " + ", ".join(f"{s} {v:.3g}" for s, v in zip(SUBS, np.abs(ref).max(axis=0))))
print(f"\nmax over substrates of max|drho|/max|rho_ref|   (worst substrate at dt 0.025)")
print(f"{'mode':16s}" + "".join(f"{dt:>10}" for dt in DTS))
tab = {}
for m in MODES:
    for dt in DTS:
        tab[(m, dt)] = err(R[(m, dt)][0])
    print(f"{m:16s}" + "".join(f"{tab[(m, dt)].max():10.2e}" for dt in DTS) + f"   ({SUBS[int(tab[(m, 0.025)].argmax())]})")
print("\nper substrate at dt 0.01 / 0.025 / 0.1:")
for m in MODES:
    print(f"  {m:16s}" + "  ".join("/".join(f"{tab[(m, dt)][s]:.1e}" for dt in (0.01, 0.025, 0.1)) + f" {SUBS[s]}" for s in range(NS)))
base = tab[("implicit", 0.01)].max()
print(f"\ntoday = implicit at dt 0.01: {base:.2e}. Largest tested dt with error <= today / <= 2x today:")
for m in MODES:
    a = [dt for dt in DTS if tab[(m, dt)].max() <= base * 1.0001]
    b = [dt for dt in DTS if tab[(m, dt)].max() <= 2 * base]
    print(f"  {m:16s} {max(a) if a else '-':>6} {max(b) if b else '-':>6}")
print("\nsolve wall time per step (us, E-cores, 8 runs in parallel: compare modes only):")
for m in MODES:
    print(f"  {m:16s} " + "  ".join(f"{1e6 * R[(m, dt)][1] / round(T / dt):6.1f}" for dt in DTS))
