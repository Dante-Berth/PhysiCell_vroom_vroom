#!/usr/bin/env python
"""layout.json (bench_layout.py) -> reports/2026-12-12/dt_solver/layout_macros.tex."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(f"{HERE}/../../..")
src = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/layout.json"
dst = f"{ROOT}/reports/2026-12-12/dt_solver/layout_macros.tex"
d = json.load(open(src))
S = d["summary"]
NAME = {"12_HT": "HT", "12_PE": "PE", "6_P": "P", "6_P2": "PT"}


def num(x, k):
    return f"{x:.{k}f}".replace(".", r"\dsep{}").replace("-", r"\minus{}")


out = ["% written by exploration/perf_bench/layout_2026-12-12/make_macros.py; do not edit"]
mac = lambda k, v: out.append(rf"\newcommand{{\lay{k}}}{{{v}}}")
mac("Reps", d["repeats"])
mac("Steps", d["steps"])
for l, s in S.items():
    n = NAME[l]
    mac(f"{n}Sps", num(s["mean"], 1))
    mac(f"{n}Sd", num(s["sd"], 1))
    mac(f"{n}Ms", num(s["ms_per_step_one_env"], 0))
    mac(f"{n}Rel", num(s["mean"] / S["12_HT"]["mean"], 2))
for l, n in NAME.items():
    r = [x["steps_per_s"] / y["steps_per_s"] for x, y in zip(d["runs"][l], d["runs"]["12_HT"])]
    mac(f"{n}RelMin", num(min(r), 2))
    mac(f"{n}RelMax", num(max(r), 2))
mac("PTvsP", num(S["6_P2"]["mean"] / S["6_P"]["mean"], 2))
mac("PTvsPPct", num(100 * (S["6_P2"]["mean"] / S["6_P"]["mean"] - 1), 0))
open(dst, "w").write("\n".join(out) + "\n")
print(open(dst).read())
