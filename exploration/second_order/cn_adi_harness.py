"""LOD_2D vs CN-ADI (BIOFVM_SOLVER=cn_adi), each with the default and the exp_strang cell step, on
BioFVM/tests/test_cell_step.cpp (static agents at the config's rates, macrophage rule maxima).
usage: cn_adi_harness.py TEST_BINARY WORK_DIR [T [INFLUX T_OFF]]
INFLUX > 0: drug_1 gets D = 30 and a Dirichlet wall value INFLUX on x_min from t = 0 to T_OFF (influx config).
Reference: cn_adi + exp_strang at dt 0.0005 (second order); checked against dt 0.001 and against LOD + exp_strang at 0.00025.
Then times one step per solver on one E-core (CPU 19), sequentially, 3 repeats, T = 15 min at dt 0.01."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

binary, work = os.path.abspath(sys.argv[1]), sys.argv[2]
T = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
extra = ["10", "10", sys.argv[4], sys.argv[5]] if len(sys.argv) > 5 else []
SUBS = ["anti", "pro", "drug_1", "tumor_mol", "cytokine"]
NV, NS = 63 * 63, 5
DTS = [0.01, 0.025, 0.05, 0.1, 0.2]
ARMS = [("lod", "implicit"), ("lod", "exp_strang"), ("cn_adi", "implicit"), ("cn_adi", "exp_strang")]
os.makedirs(work, exist_ok=True)

def run(job, cpus="12-18"):
    solver, mode, dt = job[:3]
    out = f"{work}/{solver}_{mode}_{dt}{job[3] if len(job) > 3 else ''}.bin"
    env = dict(os.environ, BIOFVM_CELL_STEP=mode, OMP_NUM_THREADS="1")
    env.pop("BIOFVM_SOLVER", None)
    if solver == "cn_adi":
        env["BIOFVM_SOLVER"] = "cn_adi"
    subprocess.run(["taskset", "-c", cpus, binary, str(dt), str(T), out, *extra], env=env, check=True, stdout=subprocess.DEVNULL)
    z = np.fromfile(out, dtype=np.float64)
    return job[:3], (z[:-1].reshape(NV, NS), z[-1])

jobs = [("cn_adi", "exp_strang", 0.0005), ("cn_adi", "exp_strang", 0.001), ("lod", "exp_strang", 0.00025)]
jobs += [(s, m, dt) for s, m in ARMS for dt in DTS]
with ThreadPoolExecutor(7) as ex:
    R = dict(ex.map(run, jobs))

ref = R[("cn_adi", "exp_strang", 0.0005)][0]
def err(f):
    return np.abs(f - ref).max(axis=0) / np.maximum(np.abs(ref).max(axis=0), 1e-300)

print(f"wall influx {extra[2]} on x_min until t = {extra[3]} min, drug_1 D = 30" if extra else "no wall influx")
print(f"T = {T} min. reference cn_adi+exp_strang dt 0.0005: vs dt 0.001 {err(R[('cn_adi', 'exp_strang', 0.001)][0]).max():.1e}, "
      f"vs LOD+exp_strang dt 0.00025 {err(R[('lod', 'exp_strang', 0.00025)][0]).max():.1e}")
print(f"\nmax over substrates of max|drho|/max|rho_ref|; then min field value at dt 0.1 and 0.2 (negative = overshoot)")
print(f"{'solver + cell step':24s}" + "".join(f"{dt:>10}" for dt in DTS) + f"{'min@0.1':>11s}{'min@0.2':>11s}")
tab = {}
for s, m in ARMS:
    e = [err(R[(s, m, dt)][0]).max() for dt in DTS]
    tab[(s, m)] = e
    print(f"{s + ' + ' + m:24s}" + "".join(f"{v:10.2e}" for v in e) + f"{R[(s, m, 0.1)][0].min():11.2e}{R[(s, m, 0.2)][0].min():11.2e}")
print("\ndrug_1 only: error, and min value (negative = overshoot), per dt")
for s, m in ARMS:
    print(f"{s + ' + ' + m:24s}" + "".join(f"{err(R[(s, m, dt)][0])[2]:9.1e}/{R[(s, m, dt)][0][:, 2].min():+8.1e}" for dt in DTS))
base = tab[("lod", "implicit")][0]
print(f"\ntoday = lod + implicit at dt 0.01: {base:.2e}; dt with the same error (log-log interpolation) and observed order 0.025->0.1:")
for k, e in tab.items():
    e = np.array(e); ok = np.nonzero(e <= base)[0]
    if len(ok) == 0:
        print(f"  {k[0] + ' + ' + k[1]:24s} none"); continue
    i = ok.max()
    dt_eq = DTS[i] if i + 1 == len(DTS) else DTS[i] * (base / e[i]) ** (np.log(DTS[i + 1] / DTS[i]) / np.log(e[i + 1] / e[i]))
    print(f"  {k[0] + ' + ' + k[1]:24s} dt {dt_eq:.3f}   order {np.log(e[3] / e[1]) / np.log(DTS[3] / DTS[1]):.2f}")

print("\nwall time per step, CPU 19 alone, dt 0.01, 1500 steps, 3 repeats (us; includes the 104-agent cell pass):")
for s, m in ARMS:
    ts = [run((s, m, 0.01, f"_t{r}"), cpus="19")[1][1] / round(T / 0.01) * 1e6 for r in range(3)]
    print(f"  {s + ' + ' + m:24s} " + "  ".join(f"{t:6.1f}" for t in ts) + f"   min {min(ts):.1f}")
