"""Many seeds, upstream vs fork: distribution of final agent counts (total and per cell type).
Same workload (simulated minutes) as the single-thread timing table. Not a timing run."""
import json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
single = json.loads((ROOT / "results.json").read_text())
SEEDS = list(range(1, int(sys.argv[1]) + 1)) if len(sys.argv) > 1 else list(range(1, 31))
WORKERS = 16
def run(args):
    proj, tree, seed = args
    d = ROOT / "run" / tree / proj
    M = single[proj]["max_time"]
    out = f"out_ms_{tree}_{seed}"
    t = (d / "config/PhysiCell_settings.xml").read_text()
    t = re.sub(r"(<max_time[^>]*>)[^<]*(</max_time>)", rf"\g<1>{M}\2", t, count=1)
    t = re.sub(r"(<omp_num_threads>)[^<]*(</omp_num_threads>)", r"\g<1>1\2", t, count=1)
    t = re.sub(r"(<random_seed[^>]*>)[^<]*(</random_seed>)", rf"\g<1>{seed}\2", t, count=1)
    def save(m):
        s = m.group(0)
        s = re.sub(r"(<save>\s*<folder>)[^<]*", rf"\g<1>{out}", s, count=1)
        s = re.sub(r"(<full_data>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>true", s, count=1)
        s = re.sub(r"(<SVG>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{M}\g<2>false", s, count=1)
        return s
    t = re.sub(r"<save>.*?</save>", save, t, count=1, flags=re.S)
    cfgf = d / f"config/ms_{tree}_{seed}.xml"; cfgf.write_text(t)
    prog = (d / "PROG").read_text().strip()
    r = subprocess.run([f"./{prog}", str(cfgf.relative_to(d))], cwd=d, env=dict(os.environ, OMP_NUM_THREADS="1"),
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=1800)
    a = re.findall(r"total agents: (\d+)", r.stdout)
    types = None
    mat = d / out / "final_cells.mat"
    if mat.exists() and proj != "episode":
        try:
            from scipy.io import loadmat
            c = loadmat(mat)["cells"]
            u, n = np.unique(c[5].astype(int), return_counts=True)
            types = {int(k): int(v) for k, v in zip(u, n)}
        except Exception:
            pass
    shutil.rmtree(d / out, ignore_errors=True); cfgf.unlink(missing_ok=True)
    return proj, tree, seed, (int(a[-1]) if a and r.returncode == 0 else None), types, r.returncode
jobs = [(p, t, s) for s in SEEDS for p in single if "error" not in single[p] for t in ("base", "ours")]
res = {}
with ThreadPoolExecutor(WORKERS) as ex:
    for i, (p, t, s, n, ty, rc) in enumerate(ex.map(run, jobs)):
        res.setdefault(p, {}).setdefault(t, {})[s] = {"agents": n, "types": ty, "rc": rc}
        if i % 40 == 0: print(i, len(jobs), flush=True)
(ROOT / "results_seeds.json").write_text(json.dumps(res))
print("done", flush=True)
