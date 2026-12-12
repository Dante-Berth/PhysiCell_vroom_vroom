"""17 PhysiCell sample projects: original 1.14.2, vroom of the manuscript (9-10 Dec), new vroom (12 Dec).

Same method as phd/figures/bench_projects.py (same run() function, same calibration, same cores),
with three builds instead of two. The order of the builds rotates at each repeat. An optional
fourth arm runs the new build with PHYSICELL_SKIP_ZERO_DRAWS=1 (changes the random stream).

    python bench_projects3.py --threads 1 6 12 --repeats 3 --out results_projects.json
"""
import argparse, importlib.util, json, os, statistics as st
from pathlib import Path

G = Path.home() / "Documents/Git"
spec = importlib.util.spec_from_file_location("bp", G / "phd/figures/bench_projects.py")
bp = importlib.util.module_from_spec(spec); spec.loader.exec_module(bp)

ARMS = {"orig": (G / "bench_projects/orig", {}),
        "enh": (G / "bench_projects/enh", {}),
        "enh2": (G / "bench_projects2/enh", {}),
        "enh2skip": (G / "bench_projects2/enh", {"PHYSICELL_SKIP_ZERO_DRAWS": "1"})}


def run(arm, p, M, t):
    d, env = ARMS[arm]
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return bp.run(d / p, M, t)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 6, 12])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=["orig", "enh", "enh2", "enh2skip"])
    ap.add_argument("--projects", nargs="*")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results_projects.json")))
    a = ap.parse_args()
    calib = json.loads(bp.CALIB.read_text())
    projs = a.projects or sorted(p.name for p in (G / "bench_projects/orig").iterdir() if (p / "PROG").exists())
    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for t in a.threads:
        for p in projs:
            key = f"{p}|{t}"
            if key in out:
                continue
            M = calib[p]["max_time"]
            ts = {k: [] for k in a.arms}
            for rep in range(a.repeats):
                k = rep % len(a.arms)
                for arm in a.arms[k:] + a.arms[:k]:
                    ts[arm].append(run(arm, p, M, t))
            out[key] = {"project": p, "threads": t, "max_time": M, **ts}
            Path(a.out).write_text(json.dumps(out, indent=1))
            m = {k: st.mean([x for x in v if x is not None]) if any(x is not None for x in v) else float("nan")
                 for k, v in ts.items()}
            print(f"t={t:2d} {p:20s} " + "  ".join(f"{k} {m[k]:7.2f}s" for k in a.arms)
                  + "  gain enh2/enh " + f"{m['enh'] / m['enh2']:.3f}" * ("enh" in m and "enh2" in m), flush=True)


if __name__ == "__main__":
    main()
