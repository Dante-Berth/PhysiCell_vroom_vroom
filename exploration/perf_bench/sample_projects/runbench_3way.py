"""base (upstream) vs biofvm (upstream core + fork BioFVM) vs ours (full fork), alternating on the same CPUs.
usage: runbench_3way.py THREADS CPULIST OUT.json   (workload = simulated minutes of the single-thread table)"""
import json, os, re, shutil, statistics, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
THREADS, CPU, OUT = sys.argv[1], sys.argv[2], ROOT / sys.argv[3]
single = json.loads((ROOT / "results.json").read_text())
TREES = ("base", "biofvm", "ours"); REPS = 3
res = json.loads(OUT.read_text()) if OUT.exists() else {}
def run(tree, proj, M):
    d = ROOT / "run" / tree / proj
    t = (d / "config/PhysiCell_settings.xml").read_text()
    t = re.sub(r"(<max_time[^>]*>)[^<]*(</max_time>)", rf"\g<1>{M}\2", t, count=1)
    t = re.sub(r"(<omp_num_threads>)[^<]*(</omp_num_threads>)", rf"\g<1>{THREADS}\2", t, count=1)
    def save(m):
        s = m.group(0)
        s = re.sub(r"(<save>\s*<folder>)[^<]*", r"\g<1>out_3w", s, count=1)
        s = re.sub(r"(<full_data>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>true", s, count=1)
        s = re.sub(r"(<SVG>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>false", s, count=1)
        return s
    t = re.sub(r"<save>.*?</save>", save, t, count=1, flags=re.S)
    (d / "config/bench_3w.xml").write_text(t)
    shutil.rmtree(d / "out_3w", ignore_errors=True)
    prog = (d / "PROG").read_text().strip()
    t0 = time.perf_counter()
    r = subprocess.run(["taskset", "-c", CPU, f"./{prog}", "config/bench_3w.xml"], cwd=d,
                       env=dict(os.environ, PATH=str(ROOT / "fakebin") + ":" + os.environ["PATH"], OMP_NUM_THREADS=THREADS), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800)
    dt = time.perf_counter() - t0
    shutil.rmtree(d / "out_3w", ignore_errors=True)
    return dt if r.returncode == 0 else float("nan")
for proj in sorted(single):
    if "error" in single[proj] or proj in res: continue
    M = single[proj]["max_time"]; ts = {t: [] for t in TREES}
    for _ in range(REPS):
        for t in TREES: ts[t].append(run(t, proj, M))
    res[proj] = {"max_time": M, **ts}; OUT.write_text(json.dumps(res, indent=1))
    m = {t: statistics.median([x for x in ts[t] if x == x]) for t in TREES}
    print(f"{proj:18s} base {m['base']:6.2f}  biofvm {m['biofvm']:6.2f} (x{m['base']/m['biofvm']:.2f})  ours {m['ours']:6.2f} (x{m['base']/m['ours']:.2f})", flush=True)
