import json, os, re, shutil, statistics, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
CPU, TARGET, REPS = "0,2,4,6,8,10", 10.0, 3
THREADS = "6"
projs = sorted(p.name for p in (ROOT / "run/base").iterdir() if p.is_dir())
if len(sys.argv) > 1: projs = sys.argv[1:]
res_file = ROOT / "results_mt.json"
results = json.loads(res_file.read_text()) if res_file.exists() else {}

def write_cfg(tree, proj, M):
    d = ROOT / "run" / tree / proj
    t = (d / "config/PhysiCell_settings.xml").read_text()
    t = re.sub(r"(<max_time[^>]*>)[^<]*(</max_time>)", rf"\g<1>{M}\2", t, count=1)
    t = re.sub(r"(<omp_num_threads>)[^<]*(</omp_num_threads>)", rf"\g<1>{THREADS}\2", t, count=1)
    def save(m):
        s = m.group(0)
        s = re.sub(r"<folder>[^<]*</folder>", "<folder>OUTDIR</folder>", s, count=1)
        s = re.sub(r"(<full_data>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>true", s, count=1)
        s = re.sub(r"(<SVG>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>false", s, count=1)
        return s
    t = re.sub(r"<save>.*?</save>", save, t, count=1, flags=re.S)
    return d, t

def run(tree, proj, M, tag):
    d, t = write_cfg(tree, proj, M)
    out = f"out_{tag}"
    shutil.rmtree(d / out, ignore_errors=True)
    (d / "config/bench.xml").write_text(t.replace("OUTDIR", out))
    prog = (d / "PROG").read_text().strip()
    env = dict(os.environ, OMP_NUM_THREADS=THREADS)
    t0 = time.perf_counter()
    try:
        p = subprocess.run(["taskset", "-c", CPU, f"./{prog}", "config/bench.xml"], cwd=d, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=900)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = -9
    return time.perf_counter() - t0, rc, d / out

for proj in projs:
    if proj in results: continue
    base_cfg = (ROOT / "run/base" / proj / "config/PhysiCell_settings.xml").read_text()
    default = float(re.search(r"<max_time[^>]*>([^<]*)<", base_cfg).group(1))
    cap = 600.0 if proj == "physimess" else default
    M0 = min(cap, 120.0)
    dt, rc, out = run("base", proj, int(M0), "probe")
    shutil.rmtree(out, ignore_errors=True)
    if rc != 0:
        results[proj] = {"error": f"base probe rc={rc}"}; res_file.write_text(json.dumps(results, indent=1)); print(proj, results[proj], flush=True); continue
    M = int(min(cap, max(6, M0 * TARGET / max(dt, 0.05))))
    times = {"base": [], "ours": []}; rcs = {"base": [], "ours": []}; outs = {}
    for rep in range(REPS):
        for tree in ("base", "ours"):
            dt, rc, out = run(tree, proj, M, f"{tree}{rep}")
            times[tree].append(dt); rcs[tree].append(rc); outs[tree] = out
    same = diff = 0; names = []
    ob, oo = outs["base"], outs["ours"]
    for f in sorted(ob.glob("*.mat")):
        g = oo / f.name
        if g.exists() and f.read_bytes() == g.read_bytes(): same += 1
        else: diff += 1; names.append(f.name)
    results[proj] = {"max_time": M, "default_max_time": default, "base": times["base"], "ours": times["ours"],
                     "rc": rcs, "mat_same": same, "mat_diff": diff, "diff_files": names[:6]}
    for tree in ("base", "ours"):
        for rep in range(REPS): shutil.rmtree(ROOT / "run" / tree / proj / f"out_{tree}{rep}", ignore_errors=True)
    res_file.write_text(json.dumps(results, indent=1))
    b, o = statistics.median(times["base"]), statistics.median(times["ours"])
    print(f"{proj:18s} M={M:6d} base {b:6.2f}s ours {o:6.2f}s  x{b/o:.2f}  mat same/diff {same}/{diff} rc {rcs}", flush=True)
