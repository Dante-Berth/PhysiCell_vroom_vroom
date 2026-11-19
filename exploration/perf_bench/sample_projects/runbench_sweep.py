import json, os, re, shutil, statistics, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
single = json.loads((ROOT / "results.json").read_text())
PROJS = ["biorobots", "heterogeneity", "template"]
THREADS = [1, 2, 3, 4, 6]; PCPU = [0, 2, 4, 6, 8, 10]; REPS = 3
def run(tree, proj, M, n):
    d = ROOT / "run" / tree / proj
    t = (d / "config/PhysiCell_settings.xml").read_text()
    t = re.sub(r"(<max_time[^>]*>)[^<]*(</max_time>)", rf"\g<1>{M}\2", t, count=1)
    t = re.sub(r"(<omp_num_threads>)[^<]*(</omp_num_threads>)", rf"\g<1>{n}\2", t, count=1)
    def save(m):
        s = m.group(0)
        s = re.sub(r"(<save>\s*<folder>)[^<]*", r"\g<1>out_sw", s, count=1)
        s = re.sub(r"(<full_data>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>true", s, count=1)
        s = re.sub(r"(<SVG>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>false", s, count=1)
        return s
    t = re.sub(r"<save>.*?</save>", save, t, count=1, flags=re.S)
    (d / "config/bench_sw.xml").write_text(t)
    shutil.rmtree(d / "out_sw", ignore_errors=True)
    prog = (d / "PROG").read_text().strip()
    t0 = time.perf_counter()
    r = subprocess.run(["taskset", "-c", ",".join(map(str, PCPU[:n])), f"./{prog}", "config/bench_sw.xml"], cwd=d,
                       env=dict(os.environ, PATH=str(ROOT / "fakebin") + ":" + os.environ["PATH"], OMP_NUM_THREADS=str(n)), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800)
    dt = time.perf_counter() - t0
    shutil.rmtree(d / "out_sw", ignore_errors=True)
    return dt if r.returncode == 0 else float("nan")
out = {}
for proj in PROJS:
    M = single[proj]["max_time"]; out[proj] = {}
    for n in THREADS:
        ts = {"base": [], "ours": []}
        for _ in range(REPS):
            for tree in ("base", "ours"): ts[tree].append(run(tree, proj, M, n))
        out[proj][n] = ts
        print(proj, n, statistics.median(ts["base"]), statistics.median(ts["ours"]), flush=True)
    (ROOT / "results_sweep.json").write_text(json.dumps(out, indent=1))
