"""(time-varying variant: POLICIES env "id=t:v;t:v|id=..." sets COLD_PULSES per policy, id used in the dose column)
Stop test, path A: 30 varied layouts x constant ring_drug doses (initial concentration, decays at 0.001/min, so nearly constant) x seeds.
usage: python stop_test_A.py WORKTREE OUTDIR SEEDS(comma) CORES(comma) [max_time] [configs a-b]   -> OUTDIR/series.csv (config,dose,seed,t,tumor,cd8,fib,phi)
One single-thread process per listed core (P-cores only). Raw outputs are deleted after analysis (disk)."""
import subprocess, sys, os, shutil, queue, csv
from concurrent.futures import ThreadPoolExecutor
import make_config as mc, analyse, gen_layouts as gl
W, O = sys.argv[1], sys.argv[2]; SEEDS = [int(s) for s in sys.argv[3].split(",")]; CORES = [int(c) for c in sys.argv[4].split(",")]
T = float(sys.argv[5]) if len(sys.argv) > 5 else 2880.0
lo, hi = (map(int, sys.argv[6].split("-")) if len(sys.argv) > 6 else (0, 29))
POL = dict((int(p.split('=')[0]), p.split('=')[1].replace(';', ',')) for p in os.environ['POLICIES'].split('|')) if os.environ.get('POLICIES') else None
DOSES = [float(k) for k in POL] if POL else [float(x) for x in os.environ.get('DOSES', '0,0.05,0.1,0.25,0.5,1.0').split(',')]
LAYOUTS = [int(x) for x in os.environ['LAYOUTS'].split(',')] if os.environ.get('LAYOUTS') else None
os.makedirs(O, exist_ok=True); os.makedirs(f"{W}/config/cold", exist_ok=True)
q = queue.Queue(); [q.put(c) for c in CORES]
done = set()
if os.path.exists(f"{O}/series.csv"):
    for r in csv.DictReader(open(f"{O}/series.csv")): done.add((int(r["config"]), float(r["dose"]), int(r["seed"])))

def one(a):
    cfgi, dose, seed = a
    if (cfgi, dose, seed) in done: return
    core = q.get()
    try:
        name = f"{os.environ.get('TAG', '')}A{cfgi}_d{dose}_s{seed}"; d = f"{O}/{name}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        rows, meta = gl.make(cfgi); xml = f"{W}/config/cold/{name}.xml"
        mc.build(f"{W}/config/PhysiCell_settings.xml", xml, 0.0 if POL else dose, True, seed, T, rows=rows)
        subprocess.run(["taskset", "-c", str(core), f"{W}/project", xml], cwd=d, env=dict(os.environ, PHYSICELL_N_EPISODES="1", OMP_NUM_THREADS="1", COLD_PULSES=(POL[int(dose)] if POL else "")),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        s = analyse.series(f"{d}/output/episode00000000")
        shutil.rmtree(d, ignore_errors=True); os.remove(xml); os.remove(xml.replace(".xml", "_cells.csv")); os.remove(xml.replace(".xml", "_rules.csv"))
        return [(cfgi, dose, seed, t, nt, nc, nf, p) for t, nt, nc, nf, p, _ in s]
    finally: q.put(core)

jobs = [(c, d, s) for s in SEEDS for c in (LAYOUTS or range(lo, hi + 1)) for d in DOSES]
new = not os.path.exists(f"{O}/series.csv")
with open(f"{O}/series.csv", "a", newline="") as f, ThreadPoolExecutor(len(CORES)) as ex:
    w = csv.writer(f)
    if new: w.writerow(["config", "dose", "seed", "t", "tumor", "cd8", "fib", "phi"])
    for res in ex.map(one, jobs):
        if res: w.writerows(res); f.flush()
