"""Compare the runs of run_accuracy.py against the dt 0.001 exp_strang reference.
usage: analyse_accuracy.py WORK_DIR
Error = max over voxels |rho - rho_ref| / max |rho_ref|, per substrate, at each full save (same measure as test_dt_ideas.py)."""
import filecmp, glob, json, os, sys
import numpy as np
import scipy.io as sio

work = sys.argv[1]
meta = json.load(open(f"{work}/results.json"))
SUBS = ["anti_tumoral_factor", "pro_tumoral_factor", "drug_1", "tumor_molecule", "cytokine"]
bad = {k: v for k, v in meta["rc"].items() if v != 0}
print("failed runs:", bad or "none")

def out(name):
    return f"{work}/runs/{name}/output/episode00000000"

def fields(name):
    fs = sorted(glob.glob(f"{out(name)}/output*_microenvironment0.mat"))
    return [sio.loadmat(f)["multiscale_microenvironment"][4:] for f in fs]

def cells(name):
    fs = sorted(glob.glob(f"{out(name)}/output*_cells.mat"))
    res = []
    for f in fs:
        c = sio.loadmat(f)["cells"]
        res.append({int(i): c[1:3, j] for j, i in enumerate(c[0])})
    return res

def err(a, b):  # per substrate, worst save time
    e = np.zeros(len(SUBS))
    for fa, fb in zip(a, b):
        scale = np.maximum(np.abs(fb).max(axis=1), 1e-300)
        e = np.maximum(e, np.abs(fa - fb).max(axis=1) / scale)
    return e

def cell_drift(a, b):  # max position difference (um) of cells present in both, and count of IDs present in only one
    dmax, only = 0.0, 0
    for ca, cb in zip(a, b):
        common = ca.keys() & cb.keys()
        only += len(ca.keys() ^ cb.keys())
        if common:
            dmax = max(dmax, max(float(np.abs(ca[i] - cb[i]).max()) for i in common))
    return dmax, only

ics = sorted({j[0].split("_")[0] for j in meta["jobs"]})
modes = ["implicit", "exp", "implicit_strang", "exp_strang"]
dts = sorted({j[3] for j in meta["jobs"] if j[2] in modes and j[3] > 0.001})

# 1. default path unchanged: base binary vs BIOFVM_CELL_STEP=implicit, every output .mat byte for byte
for ic in ics:
    a, b = out(f"{ic}_base_0.01"), out(f"{ic}_implicit_0.01")
    mats = sorted(os.path.basename(f) for f in glob.glob(f"{a}/*.mat"))
    diff = [m for m in mats if not filecmp.cmp(f"{a}/{m}", f"{b}/{m}", shallow=False)]
    print(f"{ic}: base vs implicit (mod binary), {len(mats)} .mat files, differing: {diff or 'none'}")

# 2. reference quality and error table
print(f"\nmax over ICs, save times and substrates of max|drho|/max|rho_ref|, ref = exp_strang dt 0.001")
ref_err = max(err(fields(f"{ic}_ref_implicit_0.001"), fields(f"{ic}_ref_exp_strang_0.001")).max() for ic in ics)
print(f"reference self-check: implicit 0.001 vs exp_strang 0.001 = {ref_err:.2e}\n")
print(f"{'mode':18s}" + "".join(f"{dt:>10}" for dt in dts) + "    worst substrate at largest dt, cell drift (um, max) / IDs differing")
table = {}
for mode in modes:
    row = []
    for dt in dts:
        per = np.max([err(fields(f"{ic}_{mode}_{dt}"), fields(f"{ic}_ref_exp_strang_0.001")) for ic in ics], axis=0)
        drift = [cell_drift(cells(f"{ic}_{mode}_{dt}"), cells(f"{ic}_ref_exp_strang_0.001")) for ic in ics]
        table[(mode, dt)] = (per, max(d[0] for d in drift), sum(d[1] for d in drift))
        row.append(per.max())
    per, dmax, only = table[(mode, dts[-1])]
    print(f"{mode:18s}" + "".join(f"{v:10.2e}" for v in row) + f"    {SUBS[int(per.argmax())]}, {dmax:.2e} / {only}")

print("\nper substrate (max over ICs and times):")
print(f"{'mode, dt':26s}" + "".join(f"{s[:12]:>14s}" for s in SUBS))
for (mode, dt), (per, _, _) in table.items():
    print(f"{mode + ', ' + str(dt):26s}" + "".join(f"{v:14.2e}" for v in per))
base = table[("implicit", 0.01)][0].max()
print(f"\ntoday (implicit, dt 0.01) = {base:.2e}; largest dt per mode with error <= today and <= 2x today:")
for mode in modes:
    ok1 = [dt for dt in dts if table[(mode, dt)][0].max() <= base * 1.0001]
    ok2 = [dt for dt in dts if table[(mode, dt)][0].max() <= 2 * base]
    print(f"  {mode:18s} {max(ok1) if ok1 else '-':>6}  {max(ok2) if ok2 else '-':>6}")
