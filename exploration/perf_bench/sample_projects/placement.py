import json, os, re, shutil, statistics, subprocess, time, sys
from pathlib import Path
ROOT = Path(sys.argv[1]); single = json.loads((ROOT/"results.json").read_text())
PROJS = sys.argv[2].split(","); TREE = sys.argv[3] if len(sys.argv)>3 else "ours"
P6 = "0,2,4,6,8,10"
CFG = {"1t":("0",1,{}), "6P":(P6,6,{}), "6P_bind":(P6,6,{"OMP_PROC_BIND":"true"}),
       "6P_active":(P6,6,{"OMP_PROC_BIND":"true","OMP_WAIT_POLICY":"active"}),
       "12HT":("0-11",12,{"OMP_PROC_BIND":"true"}), "14phys":(P6+",12-19",14,{"OMP_PROC_BIND":"true"}),
       "20all":("0-19",20,{"OMP_PROC_BIND":"true"})}
def run(proj, M, cpus, n, extra):
    d = ROOT/"run"/TREE/proj; t = (d/"config/PhysiCell_settings.xml").read_text()
    t = re.sub(r"(<max_time[^>]*>)[^<]*(</max_time>)", rf"\g<1>{M}\2", t, count=1)
    t = re.sub(r"(<omp_num_threads>)[^<]*(</omp_num_threads>)", rf"\g<1>{n}\2", t, count=1)
    def save(m):
        s = m.group(0)
        s = re.sub(r"(<save>\s*<folder>)[^<]*", r"\g<1>out_pl", s, count=1)
        s = re.sub(r"(<full_data>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>true", s, count=1)
        s = re.sub(r"(<SVG>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>false", s, count=1)
        return s
    t = re.sub(r"<save>.*?</save>", save, t, count=1, flags=re.S); (d/"config/bench_pl.xml").write_text(t)
    shutil.rmtree(d/"out_pl", ignore_errors=True); prog = (d/"PROG").read_text().strip()
    env = dict(os.environ, PATH=str(ROOT/"fakebin")+":"+os.environ["PATH"], OMP_NUM_THREADS=str(n), **extra)
    t0 = time.perf_counter()
    r = subprocess.run(["taskset","-c",cpus,f"./{prog}","config/bench_pl.xml"], cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800)
    dt = time.perf_counter()-t0; shutil.rmtree(d/"out_pl", ignore_errors=True)
    return dt if r.returncode == 0 else float("nan")
if os.environ.get("SCHED"):
    base = {k:CFG[k] for k in ("6P_bind","14phys","20all")}; CFG = {}
    for k,(c,n,e) in base.items():
        for sch in os.environ["SCHED"].split(";"): CFG[f"{k}|{sch}"] = (c,n,dict(e, OMP_SCHEDULE=sch))
out = {}
for proj in PROJS:
    M = 2*single[proj]["max_time"]; ts = {k:[] for k in CFG}
    for _ in range(3):
        for k,(c,n,e) in CFG.items(): ts[k].append(run(proj, M, c, n, e))
    out[proj] = ts
    print(proj, " ".join(f"{k}={statistics.median(v):.2f}" for k,v in ts.items()), flush=True)
(ROOT/f"placement_{TREE}.json").write_text(json.dumps(out, indent=1))
