"""Wall time of each sample project at its project setting (LOD, dt 0.01) and at the largest dt that
passes steps 1-3 of dt_check.py (any scheme; ties broken by the harness speed). Same workload as the thesis
benchmark (calibration max_time, one full save at the end, no SVG), one thread on core BENCH_CORE (default 4), the two arms
alternated, R repeats.
    python bench_accepted.py ROOT SUMMARY.json OUT.json [R]
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dt_check import SCHEMES

root, summary, out_path = Path(sys.argv[1]).expanduser(), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
R = int(sys.argv[4]) if len(sys.argv) > 4 else 3
calib = json.loads((HERE.parent / "perf_bench/sample_projects/results/calibration_single_thread.json").read_text())


def choose(o):
    ok = [r for r in o["rows"] if not r["step1"] and r["step3"]]
    return max(ok, key=lambda r: (r["dt"], r.get("speed") or 0))


def run(d, T, dt, scheme):
    x = (d / "config/PhysiCell_settings.xml").read_text()
    x = re.sub(r"(<max_time[^>]*>)[^<]*(</max_time>)", rf"\g<1>{T}\2", x, count=1)
    x = re.sub(r"(<dt_diffusion[^>]*>)[^<]*(</dt_diffusion>)", rf"\g<1>{dt}\2", x, count=1)
    x = re.sub(r"(<omp_num_threads>)[^<]*(</omp_num_threads>)", r"\g<1>1\2", x, count=1)

    def save(m):
        s = re.sub(r"(<save>\s*<folder>)[^<]*", r"\g<1>out_dtcheck", m.group(0), count=1)
        s = re.sub(r"(<full_data>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{T}\g<2>true", s, count=1)
        return re.sub(r"(<SVG>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{T}\g<2>false", s, count=1)
    x = re.sub(r"<save>.*?</save>", save, x, count=1, flags=re.S)
    (d / "config/dtcheck.xml").write_text(x)
    shutil.rmtree(d / "out_dtcheck", ignore_errors=True)
    (d / "out_dtcheck").mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BIOFVM_", "PHYSICELL_"))}
    env.update(SCHEMES[scheme], OMP_NUM_THREADS="1")
    prog = (d / "PROG").read_text().strip()
    t0 = time.perf_counter()
    r = subprocess.run(["taskset", "-c", os.environ.get("BENCH_CORE", "4"), f"./{prog}", "config/dtcheck.xml"], cwd=d, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3600)
    t = time.perf_counter() - t0
    shutil.rmtree(d / "out_dtcheck", ignore_errors=True)
    (d / "config/dtcheck.xml").unlink()
    return t if r.returncode == 0 else None


res = {}
for p, o in summary.items():
    best = choose(o)
    arm = {"scheme": best["scheme"], "dt": best["dt"]}
    if best["dt"] <= o["dt_project"] + 1e-12:                     # no larger dt accepted: nothing to gain
        res[p] = {"accepted": arm, "base": [], "new": [], "gain": 1.0}
        continue
    T = calib[p]["max_time"]
    base, new = [], []
    for i in range(R):
        order = [("base", "default", o["dt_project"]), ("new", arm["scheme"], arm["dt"])]
        for tag, sc, dt in (order if i % 2 == 0 else order[::-1]):
            (base if tag == "base" else new).append(run(root / p, T, dt, sc))
    ok = all(v is not None for v in base + new)
    g = sorted(base)[len(base) // 2] / sorted(new)[len(new) // 2] if ok else None
    res[p] = {"accepted": arm, "T": T, "base": base, "new": new, "gain": g}
    print(p, arm, base, new, g, flush=True)
out_path.write_text(json.dumps(res, indent=1))
print("BENCHDONE")
