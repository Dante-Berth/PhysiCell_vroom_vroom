#!/usr/bin/env python
"""Throughput of the PhysiGym vector env (our model, new build) for several core layouts.

One OpenMP thread per env, synchronous vector env (each step waits for the slowest env), no learner.
The parent process is pinned to CPU 19, which no layout uses. i7-13800H: logical CPUs 2c and 2c+1 are the
two hyperthreads of P-core c (c = 0..5); CPUs 12..19 are E-cores.

    12_HT  12 envs x 1 thread on CPUs 0-11: 6 P-cores, 2 envs per core (the pinning of vectorized.py, rl_threads=0)
    12_PE  12 envs x 1 thread, one per physical core: 6 P-cores (0,2,..,10) + 6 E-cores (12-17)
    6_P    6 envs x 1 thread, one per P-core (0,2,..,10)
    6_P2   6 envs x 2 threads, both hyperthreads of one P-core each ({0,1},{2,3},..)

vectorized.py sets threads_per_env = (cpu_count - rl_threads) // num_envs and ignores the value asked for, so
rl_threads is set to cpu_count - n*t here; each env process is then re-pinned (every thread) to its CPU set.
Reuses cfg_for/paths/WARMUP of phd/figures/bench_ladder.py (same model, IC seed 200, random actions).
"""
import argparse, json, os, subprocess, statistics as st, sys, time

G = os.path.expanduser("~/Documents/Git")
sys.path.insert(0, f"{G}/phd/figures")
import bench_ladder as BL  # noqa: E402

P = [0, 2, 4, 6, 8, 10]
LAYOUTS = {"12_HT": (12, 1, [[c] for c in range(12)]),
           "12_PE": (12, 1, [[c] for c in P + [12, 13, 14, 15, 16, 17]]),
           "6_P": (6, 1, [[c] for c in P]),
           "6_P2": (6, 2, [[c, c + 1] for c in P])}
PARENT_CPU = 19


def worker(layout, tree, steps):
    os.chdir(tree)
    sys.path[:0] = BL.paths(tree)
    import numpy as np
    import psutil
    from vectorized import vec_envs
    n, threads, cpus = LAYOUTS[layout]
    os.sched_setaffinity(0, {PARENT_CPU})
    envs = vec_envs(BL.cfg_for(n, threads, os.cpu_count() - n * threads))
    envs.reset()
    kids = [p for p in psutil.Process().children()
            if "resource_tracker" not in " ".join(p.cmdline())]
    kids.sort(key=lambda p: p.pid)
    assert len(kids) == n, f"{len(kids)} env processes, expected {n}"
    for k, c in zip(kids, cpus):
        for tid in os.listdir(f"/proc/{k.pid}/task"):
            os.sched_setaffinity(int(tid), set(c))
    placed = sorted(sorted(os.sched_getaffinity(k.pid)) for k in kids)
    act = lambda: np.array([envs.action_space.sample() for _ in range(n)], dtype=np.float32)
    for _ in range(BL.WARMUP):
        envs.step(act())
    k = max(1, steps // n)
    t0 = time.perf_counter()
    for _ in range(k):
        envs.step(act())
    sec = time.perf_counter() - t0
    nthreads = sorted(len(os.listdir(f"/proc/{k.pid}/task")) for k in kids)
    envs.close()
    print("RES " + json.dumps({"layout": layout, "n_envs": n, "steps": k * n, "seconds": sec,
                               "steps_per_s": k * n / sec, "cpus": placed, "os_threads": nthreads}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=f"{G}/vroom_bench_enh2")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--layouts", nargs="+", default=list(LAYOUTS))
    ap.add_argument("--out")
    ap.add_argument("--_worker", nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._worker:
        return worker(a._worker[0], a._worker[1], int(a._worker[2]))
    runs = {l: [] for l in a.layouts}
    env = dict(os.environ, PYTHONPATH=":".join(BL.paths(a.tree)), OMP_NUM_THREADS="1")
    for rep in range(a.repeats):
        order = a.layouts[rep % len(a.layouts):] + a.layouts[:rep % len(a.layouts)]
        for l in order:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--_worker", l, a.tree, str(a.steps)],
                               capture_output=True, text=True, env=env)
            line = [x for x in p.stdout.splitlines() if x.startswith("RES ")]
            if not line:
                sys.exit(f"{l} failed:\n{p.stderr[-3000:]}")
            r = json.loads(line[-1][4:])
            runs[l].append(r)
            print(f"rep {rep + 1} {l:11s} {r['steps_per_s']:7.2f} steps/s  cpus {r['cpus']} threads {r['os_threads']}", flush=True)
    summary = {l: {"n_envs": LAYOUTS[l][0], "threads": LAYOUTS[l][1], "mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else 0.0,
                   "ms_per_step_one_env": 1000 * LAYOUTS[l][0] / st.mean(v)}
               for l, v in ((l, [r["steps_per_s"] for r in runs[l]]) for l in a.layouts)}
    print(f"\n{'layout':11s} {'envs':>4s} {'steps/s total':>16s} {'ms/step per env':>16s}")
    for l, s in summary.items():
        print(f"{l:11s} {s['n_envs']:4d} {s['mean']:8.2f} ± {s['sd']:5.2f} {s['ms_per_step_one_env']:16.1f}")
    json.dump({"host": os.uname().nodename, "tree": a.tree, "steps": a.steps, "repeats": a.repeats,
               "runs": runs, "summary": summary}, open(a.out, "w"), indent=2)
    print(f"\nwritten: {a.out}\nLAYOUTDONE")


if __name__ == "__main__":
    main()
