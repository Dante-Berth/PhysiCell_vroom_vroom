"""Stop test C: reformation + CD8 toxicity + hidden per-layout fibroblast division rate. Fixed policies vs feedback controllers.
usage: python stop_test_C.py WORKTREE OUTDIR SEEDS CORES [max_time]   env: LAYOUTS=a,b,..  TAG=x  POLICIES overrides POL below.
Policy ids: P = pulses "t:v;t:v" (open loop), C = controller "period,fib_threshold,value" (reads the living fibroblast count).
Writes OUTDIR/series.csv (config,dose=policy id,seed,t,tumor,cd8,fib,phi) and OUTDIR/cost.csv (config,policy,seed,cost = integral of mean ring_drug dt / 1000 min)."""
import subprocess, sys, os, shutil, queue, csv
from concurrent.futures import ThreadPoolExecutor
import make_config as mc, analyse, gen_layouts as gl
W, O = sys.argv[1], sys.argv[2]; SEEDS = [int(s) for s in sys.argv[3].split(",")]; CORES = [int(c) for c in sys.argv[4].split(",")]
T = float(sys.argv[5]) if len(sys.argv) > 5 else 2880.0
RATES = [float(x) for x in os.environ.get("RATES", "0,7e-4,2e-3").split(",")]                      # hidden fibroblast division rate (1/min), by (layout // 3) % 3
POL = {0: ("P", ""), 1: ("P", "0:1.0"), 2: ("P", "0:0.5"), 3: ("P", "0:0.5,960:0.5,1920:0.5"), 4: ("P", "0:0.5,480:0.5,960:0.5,1440:0.5,1920:0.5,2400:0.5"),
       5: ("P", "0:1.0,1440:1.0"), 6: ("P", "0:2.0"),
       7: ("C", "240,60,0.5"), 8: ("C", "240,20,0.5"), 9: ("C", "240,20,1.0"), 10: ("C", "120,5,0.5")}
if os.environ.get("POLICIES"): POL = {int(p.split("=")[0]): tuple(p.split("=")[1].split("/", 1)) for p in os.environ["POLICIES"].split("|")}
LAYOUTS = [int(x) for x in os.environ["LAYOUTS"].split(",")] if os.environ.get("LAYOUTS") else list(range(30))
TAG = os.environ.get("TAG", "")
os.makedirs(O, exist_ok=True); os.makedirs(f"{W}/config/cold", exist_ok=True)
q = queue.Queue(); [q.put(c) for c in CORES]
done = set()
if os.path.exists(f"{O}/series.csv"):
    for r in csv.DictReader(open(f"{O}/series.csv")): done.add((int(r["config"]), int(r["dose"]), int(r["seed"])))

def one(a):
    cfgi, pid, seed = a
    if a in done: return
    core = q.get()
    try:
        name = f"{TAG}C{cfgi}_p{pid}_s{seed}"; d = f"{O}/{name}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        rows, meta = gl.make(cfgi); xml = f"{W}/config/cold/{name}.xml"
        mc.build(f"{W}/config/PhysiCell_settings.xml", xml, 0.0, True, seed, T, rows=rows, fib_rate=RATES[(cfgi // 3) % 3])
        kind, spec = POL[pid]; env = dict(os.environ, PHYSICELL_N_EPISODES="1", OMP_NUM_THREADS="1")
        env.pop("COLD_PULSES", None); env.pop("COLD_CTRL", None)
        if kind == "P" and spec: env["COLD_PULSES"] = spec.replace(";", ",")
        if kind == "C": env["COLD_CTRL"] = spec
        subprocess.run(["taskset", "-c", str(core), f"{W}/project", xml], cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        s = analyse.series(f"{d}/output/episode00000000"); cost = float(open(f"{d}/cost.txt").read()) / 1000.0
        shutil.rmtree(d, ignore_errors=True)
        for ext in (".xml", "_cells.csv", "_rules.csv"): os.remove(xml.replace(".xml", ext))
        return [(cfgi, pid, seed, t, nt, nc, nf, p) for t, nt, nc, nf, p, _ in s], (cfgi, pid, seed, cost)
    finally: q.put(core)

jobs = [(c, p, s) for s in SEEDS for c in LAYOUTS for p in POL]
new = not os.path.exists(f"{O}/series.csv")
with open(f"{O}/series.csv", "a", newline="") as f, open(f"{O}/cost.csv", "a", newline="") as g, ThreadPoolExecutor(len(CORES)) as ex:
    w, wc = csv.writer(f), csv.writer(g)
    if new: w.writerow(["config", "dose", "seed", "t", "tumor", "cd8", "fib", "phi"]); wc.writerow(["config", "policy", "seed", "cost"])
    for res in ex.map(one, jobs):
        if res: w.writerows(res[0]); wc.writerow(res[1]); f.flush(); g.flush()
