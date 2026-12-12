#!/usr/bin/env python3
"""Figure and number macros of section G (algorithm to choose dt) of the dt_solver report.

    python exploration/dt_check/make_figures.py reports/2026-12-12/dt_solver [exploration/output/dt_check]

Copies the dt_check results into <report>/data/dtcheck_*.json, then writes <report>/fig_dtcheck.{pdf,png}
and <report>/dtcheck_macros.tex. Same conventions as exploration/dt_seeds/make_update_figures.py.
"""
import json, os, shutil, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.abspath(sys.argv[1])
SRC = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "../output/dt_check"))
DATA = os.path.join(OUT, "data")
BLUE, ORANGE, GREEN, RED, GREY, VIOLET = "#2f7ed8", "#ef6c3a", "#2e9e5b", "#d64545", "#8a8a8a", "#7b4fb0"
plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
W = 6.5
SCHEMES = ["default", "exp_strang", "cn_adi"]
LABEL = {"default": "LOD, implicit (default)", "exp_strang": "LOD + exp_strang", "cn_adi": "CN-ADI + exp_strang"}
COLOR = {"default": GREY, "exp_strang": GREEN, "cn_adi": VIOLET}
MARK = {"default": "o", "exp_strang": "s", "cn_adi": "D"}
DTS = [0.01, 0.02, 0.025, 0.05, 0.1]
MACROS = []


def num(x, d):
    return f"{x:.{d}f}".replace(".", r"\dsep{}").replace("-", r"\minus{}")


def mac(name, value):
    MACROS.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def pct(x):
    x = 100 * x
    return num(x, 2 if x < 1 else (1 if x < 100 else 0))


# ---- copy the data next to the report -----------------------------------------------------------------------
os.makedirs(DATA, exist_ok=True)
for src, dst in [("prop_worst/dt_check.json", "dtcheck_prop.json"), ("prop_worst_T5/dt_check.json", "dtcheck_prop_T5.json"),
                 ("prop_worst_T60/dt_check.json", "dtcheck_prop_T60.json"), ("samples/summary.json", "dtcheck_samples.json"),
                 ("samples/bench_accepted.json", "dtcheck_bench.json")]:
    if os.path.exists(os.path.join(SRC, src)):
        shutil.copy(os.path.join(SRC, src), os.path.join(DATA, dst))
for name in ("worm", "interactions", "cancer_biorobots"):
    p = os.path.join(SRC, f"refcheck/{name}_0.0002/dt_check.json")
    if os.path.exists(p):
        shutil.copy(p, os.path.join(DATA, f"dtcheck_refcheck_{name}.json"))
load = lambda n: json.load(open(os.path.join(DATA, n)))
P = load("dtcheck_prop.json")
S = load("dtcheck_samples.json")
B = load("dtcheck_bench.json")


def rows(o):
    return {(r["scheme"], r["dt"]): r for r in o["rows"]}


# ---- our model ----------------------------------------------------------------------------------------------
rp = rows(P)
mac("dcThr", pct(P["threshold"]))
mac("dcRefErr", pct(P["reference"]["error_of_h_run"]))
mac("dcRefDt", num(P["reference"]["ref_dt"], 3))
mac("dcT", num(P["T"], 0))
mac("dcNcellsProp", str(P["n_cells"]))
for sc, tag in (("default", "Def"), ("exp_strang", "Es"), ("cn_adi", "Cn")):
    for dt, dtag in zip(DTS, ("a", "b", "c", "d", "e")):
        mac(f"dc{tag}{dtag}", pct(rp[(sc, dt)]["e"]))
    mac(f"dcBest{tag}", num(P["largest_dt"][sc], 3 if P["largest_dt"][sc] in (0.025,) else 2))
for T in (5, 60):
    o = load(f"dtcheck_prop_T{T}.json")
    mac(f"dcThrT{['', 'five', 'sixty'][1 if T == 5 else 2]}", pct(o["threshold"]))
    same = all(o["largest_dt"][s] == P["largest_dt"][s] for s in SCHEMES)
    mac(f"dcSameT{'five' if T == 5 else 'sixty'}", "the same" if same else "different")
mac("dcHarnessSpeedEsTen", num(rp[("exp_strang", 0.1)]["speed"], 1))

# ---- sample projects ----------------------------------------------------------------------------------------
names = sorted(S)
mac("dcN", str(len(names)))
triv = [p for p in names if S[p]["e_project"] < 1e-12]
none = [p for p in names if p not in triv and all((S[p]["largest_dt"][s] or 0) <= S[p]["dt_project"] + 1e-12 for s in SCHEMES)]
es = [p for p in names if p not in triv and (S[p]["largest_dt"]["exp_strang"] or 0) > S[p]["dt_project"] + 1e-12]
cn = [p for p in names if p not in triv and (S[p]["largest_dt"]["cn_adi"] or 0) > S[p]["dt_project"] + 1e-12]
rbig = [p for p in names if max(s["r"] for s in S[p]["indicators"][repr(S[p]["dt_project"])]["substrates"]) > 1]
mac("dcNTriv", str(len(triv)))
mac("dcNNone", str(len(none)))
mac("dcNEs", str(len(es)))
mac("dcNCn", str(len(cn)))
mac("dcNGain", str(len(triv) + len(set(es) | set(cn))))
mac("dcNRbig", str(len(rbig)))
code = lambda L: ", ".join(r"\code{" + p.replace("_", r"\_") + "}" for p in L)
mac("dcListTriv", code(triv))
mac("dcListNone", code(none))
mac("dcListCn", code(cn))
eproj = {p: S[p]["e_project"] for p in names if p not in triv}
mac("dcEprojMin", pct(min(eproj.values())))
mac("dcEprojMax", pct(max(eproj.values())))
mac("dcEprojMaxName", r"\code{" + max(eproj, key=eproj.get).replace("_", r"\_") + "}")
mac("dcEprojMed", pct(float(np.median(list(eproj.values())))))
ref_ratio = max(S[p]["reference"]["error_of_h_run"] / S[p]["threshold"] for p in names if p not in triv)
mac("dcRefRatioMax", num(ref_ratio, 2))
for name, tag in (("worm", "Worm"), ("interactions", "Inter"), ("cancer_biorobots", "Cbr")):
    p = os.path.join(DATA, f"dtcheck_refcheck_{name}.json")
    if os.path.exists(p):
        o = json.load(open(p))
        mac(f"dcFine{tag}", pct(o["e_project"]))
        mac(f"dcCoarse{tag}", pct(S[name]["e_project"]))
mac("dcWallMax", num(max(S[p]["wall_s"] for p in names), 0))
mac("dcWallMaxName", r"\code{" + max(names, key=lambda p: S[p]["wall_s"]).replace("_", r"\_") + "}")
mac("dcNcellsMax", str(max(S[p]["n_cells"] for p in names)))
cb = rows(S["cancer_biorobots"])
mac("dcCbrEsA", pct(cb[("exp_strang", 0.01)]["e"]))
mac("dcCbrDefA", pct(cb[("default", 0.01)]["e"]))

# measured gains at the accepted setting
gains = {p: B[p]["gain"] for p in names if p in B and B[p]["gain"]}
run = [p for p in gains if B[p]["new"]]
mac("dcGainGeoAll", num(float(np.exp(np.mean(np.log([gains[p] for p in names])))), 2))
mac("dcGainGeoRun", num(float(np.exp(np.mean(np.log([gains[p] for p in run])))), 2))
mac("dcNRun", str(len(run)))
best_p = max(run, key=lambda p: gains[p])
mac("dcGainMax", num(gains[best_p], 1))
mac("dcGainMaxName", r"\code{" + best_p.replace("_", r"\_") + "}")
for p, tag in (("biorobots", "Bio"), ("pred_prey_farmer", "Ppf"), ("episode", "Epi"), ("physimess", "Pmess"),
               ("mechano", "Mech"), ("template", "Templ"), ("virus_macrophage", "Virus"), ("immune_function", "Immune")):
    if p in gains:
        mac(f"dcGain{tag}", num(gains[p], 2))
        a = B[p]["accepted"]
        mac(f"dcAcc{tag}", f"{LABEL[a['scheme']]}, $\\Delta t={a['dt']:g}$".replace("exp_strang", r"\code{exp\_strang}"))

# ---- figure -------------------------------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
for sc in SCHEMES:
    x = [dt for dt in DTS if (sc, dt) in rp and "e" in rp[(sc, dt)]]
    y = [100 * rp[(sc, dt)]["e"] for dt in x]
    ok = [rp[(sc, dt)]["step3"] for dt in x]
    ax1.plot(x, y, "-", color=COLOR[sc], lw=1.2, label=LABEL[sc])
    for xi, yi, o in zip(x, y, ok):
        ax1.plot(xi, yi, MARK[sc], color=COLOR[sc], mfc=COLOR[sc] if o else "white", ms=5)
ax1.axhline(100 * P["threshold"], color=RED, ls="--", lw=1)
ax1.text(0.0205, 100 * P["threshold"] * 0.85, "threshold $e_0$", color=RED, fontsize=7, ha="left", va="top")
ax1.plot([0.05, 0.1], [100 * rp[("exp_strang", d)]["e"] for d in (0.05, 0.1)], "*", color=GREEN, ms=11, mfc="none",
         mew=0.9, ls="none", label="accepted by step 4 (Section F)")
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xticks([0.01, 0.02, 0.05, 0.1]); ax1.set_xticklabels(["0.01", "0.02", "0.05", "0.1"])
ax1.minorticks_off()
ax1.set_xlabel("$\\Delta t$ (min)"); ax1.set_ylabel("field error $e$ (%)")
ax1.set_title("(a) our model, worst-case cells")
ax1.legend(fontsize=6.5, loc="lower right", frameon=False)

order = sorted(names, key=lambda p: (p in triv, max((S[p]["largest_dt"][s] or 0) for s in SCHEMES), p))
ypos = {p: i for i, p in enumerate(order)}
off = {"default": -0.27, "exp_strang": 0.0, "cn_adi": 0.27}
CAT = [None] + DTS
xc = lambda v: CAT.index(v)
for sc in SCHEMES:
    for p in order:
        v = S[p]["largest_dt"][sc]
        ax2.plot(xc(v), ypos[p] + off[sc], "x" if v is None else MARK[sc], color=COLOR[sc], ms=3.8)
for p in order:
    g = gains.get(p, 1.0)
    ax2.text(len(CAT) - 0.35, ypos[p], f"{g:.2f}$\\times$" if B.get(p, {}).get("new") else "--", va="center", fontsize=6.5)
ax2.text(len(CAT) - 0.35, len(order) - 0.3, "measured", fontsize=6.5, va="bottom")
ax2.set_xticks(range(len(CAT))); ax2.set_xticklabels(["none"] + [f"{d:g}" for d in DTS], fontsize=7)
ax2.set_xlim(-0.5, len(CAT) + 0.4)
ax2.set_ylim(-0.6, len(order) - 0.1)
ax2.set_yticks(range(len(order))); ax2.set_yticklabels([p.replace("_", " ") for p in order], fontsize=7)
ax2.set_xlabel("largest $\\Delta t$ passing steps 1--3 (min)")
ax2.set_title(f"(b) {len(names)} sample projects, snapshot cells")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_dtcheck.{ext}"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote fig_dtcheck.pdf")

with open(os.path.join(OUT, "dtcheck_macros.tex"), "w") as f:
    f.write("% written by exploration/dt_check/make_figures.py\n" + "\n".join(MACROS) + "\n")
print(f"wrote dtcheck_macros.tex ({len(MACROS)} macros)")
