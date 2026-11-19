"""All projects at once, one CPU each; base and ours alternate on the SAME cpu (fair even on E-cores)."""
import json, os, re, shutil, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent
single = json.loads((ROOT / "results.json").read_text())
projs = [p for p in sorted(single) if "error" not in single[p]]
REPS = 3
def cfg(tree, proj, M, out):
    d = ROOT / "run" / tree / proj
    t = (d / "config/PhysiCell_settings.xml").read_text()
    t = re.sub(r"(<max_time[^>]*>)[^<]*(</max_time>)", rf"\g<1>{M}\2", t, count=1)
    t = re.sub(r"(<omp_num_threads>)[^<]*(</omp_num_threads>)", r"\g<1>1\2", t, count=1)
    def save(m):
        s = m.group(0)
        s = re.sub(r"(<save>\s*<folder>)[^<]*", rf"\g<1>{out}", s, count=1)
        s = re.sub(r"(<full_data>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>true", s, count=1)
        s = re.sub(r"(<SVG>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>false", s, count=1)
        return s
    t = re.sub(r"<save>.*?</save>", save, t, count=1, flags=re.S)
    (d / "config/bench_par.xml").write_text(t)
    return d
def work(i_proj):
    i, proj = i_proj
    M = single[proj]["max_time"]; cpu = str(i)
    times = {"base": [], "ours": []}
    for rep in range(REPS):
        for tree in ("base", "ours"):
            out = f"out_par_{tree}"
            d = cfg(tree, proj, M, out)
            shutil.rmtree(d / out, ignore_errors=True)
            prog = (d / "PROG").read_text().strip()
            t0 = time.perf_counter()
            r = subprocess.run(["taskset", "-c", cpu, f"./{prog}", "config/bench_par.xml"], cwd=d,
                               env=dict(os.environ, PATH=str(ROOT / "fakebin") + ":" + os.environ["PATH"], OMP_NUM_THREADS="1"), stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=1800)
            times[tree].append(time.perf_counter() - t0 if r.returncode == 0 else float("nan"))
            shutil.rmtree(d / out, ignore_errors=True)
    return proj, {"cpu": int(cpu), "max_time": M, **times}
with ThreadPoolExecutor(len(projs)) as ex:
    res = dict(ex.map(work, enumerate(projs)))
(ROOT / "results_par.json").write_text(json.dumps(res, indent=1))
for p, r in res.items():
    b, o = statistics.median(r["base"]), statistics.median(r["ours"])
    print(f"{p:18s} cpu{r['cpu']:2d} base {b:6.2f}s ours {o:6.2f}s x{b/o:.2f}", flush=True)
