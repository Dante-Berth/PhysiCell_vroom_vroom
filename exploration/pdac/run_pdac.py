"""Stop test, path B: 16 PDAC tissues x 8 therapy variants of grammar_samples/pdac_therapy, T = 7 simulated days (10080 min, as in the paper).
Measures per run: tumor final/initial (paper's clearance threshold < 50 %), CD8 count, contact score Phi (CD8 within 20 um of a living tumor cell).
usage: python run_pdac.py BUILD OUTROOT [max_time] [tissues comma list]   (BUILD holds ./project and ./config/ic_cells)"""
import subprocess, sys, os, shutil, re, glob, numpy as np, pcdl
from concurrent.futures import ThreadPoolExecutor
import queue
CORES = queue.Queue(); [CORES.put(c) for c in (0, 2, 4, 6, 8, 10)]   # P-cores only, one pinned process each (skill accelerate-physicell-model)
B, O = sys.argv[1], sys.argv[2]; T = sys.argv[3] if len(sys.argv) > 3 else "10080"
VARS = ["", "_GVAX", "_ICI", "_URU", "_GVAX_ICI", "_GVAX_URU", "_ICI_URU", "_GVAX_ICI_URU"]
tissues = sorted({re.sub(r"(_GVAX|_ICI|_URU).*|\.csv", "", os.path.basename(f)) for f in glob.glob(f"{B}/config/ic_cells/PDAC_TISSUE_*.csv")})
if len(sys.argv) > 4: tissues = [t for t in tissues if t.replace("PDAC_TISSUE_", "") in sys.argv[4].split(",")]

def score(xml):
    m = pcdl.TimeStep(xml, settingxml=None, verbose=False); df = m.get_cell_df(); df = df[~df["dead"].astype(bool)]
    ct = df["cell_type"].astype(float).astype(int)   # ids of the settings XML: 0,1 tumor; 3-6 CD8
    tum = df[ct.isin([0, 1])]; cd8 = df[ct.isin([3, 4, 5, 6])]
    phi = 0.0
    if len(cd8) and len(tum):
        d = np.hypot(cd8.position_x.values[:, None] - tum.position_x.values[None], cd8.position_y.values[:, None] - tum.position_y.values[None])
        phi = float((d.min(1) < 20).mean())
    return len(tum), len(cd8), phi

def one(a):
    t, v = a; d = f"{O}/{t}{v}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    cfg = open(f"{B}/config/PhysiCell_settings.xml").read()
    cfg = cfg.replace("<filename>PDAC_TISSUE_1.csv</filename>", f"<filename>{t}{v}.csv</filename>")
    cfg = re.sub(r"<max_time units=\"min\">[^<]*", f'<max_time units="min">{T}', cfg)
    cfg = re.sub(r"<dt_diffusion units=\"min\">[^<]*", '<dt_diffusion units="min">0.1', cfg)   # arm C of the paired-seed study
    cfg = re.sub(r"<interval units=\"min\">60<", f'<interval units="min">{T}<', cfg)   # first and last output only: 0.5 GB per run otherwise, disk full on 2026-12-13
    cfg = re.sub(r"<omp_num_threads>\d+", "<omp_num_threads>1", cfg)
    cfg = re.sub(r"<folder>outputs/pdac_therapy", f"<folder>{d}/out", cfg)
    open(f"{d}/cfg.xml", "w").write(cfg); os.symlink(f"{B}/config", f"{d}/config")
    c = CORES.get()
    try: subprocess.run(["taskset", "-c", str(c), f"{B}/project", "cfg.xml"], cwd=d, env=dict(os.environ, OMP_NUM_THREADS="1", BIOFVM_CELL_STEP="exp_strang"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally: CORES.put(c)
    xs = sorted(glob.glob(f"{d}/out/output0*.xml"))  # first = t0, last = t_end
    s0, s1 = score(xs[0]), score(xs[-1])
    return t, v, s0, s1

if __name__ == "__main__":
    done = set()
    if os.environ.get("DONE"):   # csv of already scored rows: skip them
        for l in open(os.environ["DONE"]).read().splitlines()[1:]: a = l.split(","); done.add((a[0], "" if a[1] == "none" else "_" + a[1]))
    jobs = [(t, v) for t in tissues for v in VARS if (t, v) not in done]
    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(one, jobs))
    print("tissue,variant,tumor0,tumor_end,ratio,cd8_0,cd8_end,phi_end")
    for t, v, s0, s1 in res:
        print(f"{t},{v.strip('_') or 'none'},{s0[0]},{s1[0]},{s1[0] / max(s0[0], 1):.3f},{s0[1]},{s1[1]},{s1[2]:.3f}")
