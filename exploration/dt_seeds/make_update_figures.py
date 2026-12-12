#!/usr/bin/env python3
"""Figures and number macros of section F (update of 12 Dec 2026) of the dt_diffusion / solver report.

    ../PhysiCell/.venv/bin/python exploration/dt_seeds/make_update_figures.py reports/2026-12-12/dt_solver

Reads <dir>/data/{episodes_update,identity_update}.csv and bench_*.json (written by update_data.py), writes
<dir>/fig_upd_*.{pdf,png} and <dir>/update_macros.tex. Same conventions as make_report_figures.py.
"""
import csv, json, os, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT = os.path.abspath(sys.argv[1])
DATA = os.path.join(OUT, "data")
BLUE, ORANGE, GREEN, RED, GREY, VIOLET = "#2f7ed8", "#ef6c3a", "#2e9e5b", "#d64545", "#8a8a8a", "#7b4fb0"
plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
W = 6.5
ARMS = ["lod_0.01", "lod_0.025", "skipv5_0.025", "lod_es_0.05", "lod_es_0.1"]
TAG = {"lod_0.01": "A", "lod_0.025": "B", "skipv5_0.025": "SV", "lod_es_0.05": "ESf", "lod_es_0.1": "ESt"}
SHORT = {"lod_0.01": "A", "lod_0.025": "B", "skipv5_0.025": "SV", "lod_es_0.05": "ES5", "lod_es_0.1": "ES10"}
LABEL = {"lod_0.01": "LOD, $\\Delta t=0.01$", "lod_0.025": "LOD, $\\Delta t=0.025$",
         "skipv5_0.025": "LOD, $\\Delta t=0.025$, skip + 5 µm", "lod_es_0.05": "LOD + exp_strang, $\\Delta t=0.05$",
         "lod_es_0.1": "LOD + exp_strang, $\\Delta t=0.1$"}
COLOR = {"lod_0.01": GREY, "lod_0.025": BLUE, "skipv5_0.025": ORANGE, "lod_es_0.05": GREEN, "lod_es_0.1": VIOLET}
MACROS = []

def num(x, d):
    return f"{x:.{d}f}".replace(".", r"\dsep{}").replace("-", r"\minus{}")

def mac(name, value):
    MACROS.append(f"\\newcommand{{\\{name}}}{{{value}}}")

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"fig_{name}.pdf")

def read(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))

def gmean(x):
    return float(np.exp(np.mean(np.log(x))))

# ---- seed study ---------------------------------------------------------------------------------------------
EP = defaultdict(dict)
for r in read("episodes_update.csv"):
    EP[r["arm"]][int(r["seed"])] = {k: float(v) for k, v in r.items() if k != "arm"}
SEEDS = sorted(EP["lod_0.01"])
K = int(EP["lod_0.01"][SEEDS[0]]["K"])
col = lambda arm, key: np.array([EP[arm][s][key] for s in SEEDS])
IDENT = read("identity_update.csv")
mac("updK", K); mac("updIdent", sum(int(r["identical"]) for r in IDENT)); mac("updIdentN", len(IDENT))

METRICS = [("minutes_cap7200", "$L_{\\min}$"), ("return_K", "$G_K$"), ("tumor_K", "$N_{\\mathrm{tum}}(K)$"),
           ("tumor_meanK", "$\\bar N_{\\mathrm{tum}}$"), ("M1_meanK", "$\\bar N_{\\mathrm{M1}}$"),
           ("M2_meanK", "$\\bar N_{\\mathrm{M2}}$"), ("M2_frac_meanK", "$\\bar f_{\\mathrm{M2}}$")]

def compare(a, b):
    diff = b - a
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    lo, hi = diff.mean() - 1.96 * se, diff.mean() + 1.96 * se
    return dict(ma=a.mean(), mb=b.mean(), lo=lo, hi=hi, dlo=lo / pooled, dhi=hi / pooled,
                pw=stats.ttest_ind(a, b, equal_var=False).pvalue, pmw=stats.mannwhitneyu(a, b).pvalue,
                pks=stats.ks_2samp(a, b).pvalue)

NEW = ["skipv5_0.025", "lod_es_0.05", "lod_es_0.1"]
RES = {a: {k: compare(col("lod_0.01", k), col(a, k)) for k, _ in METRICS} for a in NEW}
RES_SV_B = {k: compare(col("lod_0.025", k), col("skipv5_0.025", k)) for k, _ in METRICS}
dmax = max(max(abs(r["dlo"]), abs(r["dhi"])) for a in RES for r in RES[a].values())
dmax_svb = max(max(abs(r["dlo"]), abs(r["dhi"])) for r in RES_SV_B.values())
pmin = min(min(r["pw"], r["pmw"]) for a in RES for r in RES[a].values())
pks_min = min(r["pks"] for a in RES for r in RES[a].values())
mac("updDMax", num(dmax, 2)); mac("updDMaxSVB", num(dmax_svb, 2)); mac("updPMin", num(pmin, 2)); mac("updPKSMin", num(pks_min, 2))
for a in ARMS:
    t = TAG[a]
    mac(f"updL{t}", num(col(a, "minutes_cap7200").mean(), 0))
    mac(f"updG{t}", num(col(a, "return_K").mean(), 1))
    mac(f"updSteps{t}", int(col(a, "steps").max()))
    mac(f"updTrunc{t}", int((col(a, "minutes") >= 7200).sum()))
for a in NEW:
    r = RES[a]["minutes_cap7200"]
    mac(f"updLlo{TAG[a]}", num(r["dlo"], 2)); mac(f"updLhi{TAG[a]}", num(r["dhi"], 2))
# raw lengths in steps: the KS test that looked like a difference at dt 0.1
mac("updKSrawESt", num(stats.ks_2samp(col("lod_0.01", "steps"), col("lod_es_0.1", "steps")).pvalue, 4)
    if stats.ks_2samp(col("lod_0.01", "steps"), col("lod_es_0.1", "steps")).pvalue >= 1e-4 else r"<10^{-4}")
mac("updKSminESt", num(RES["lod_es_0.1"]["minutes_cap7200"]["pks"], 2))

MS = {a: col(a, "ms_per_step") for a in ARMS}
for a in ARMS:
    mac(f"updMs{TAG[a]}", num(np.median(MS[a]), 1))
    if a != "lod_0.01":
        sp = MS["lod_0.01"] / MS[a]
        mac(f"updSp{TAG[a]}", num(np.median(sp), 2))
        mac(f"updSpLo{TAG[a]}", num(np.percentile(sp, 25), 2)); mac(f"updSpHi{TAG[a]}", num(np.percentile(sp, 75), 2))
sp_svb = MS["lod_0.025"] / MS["skipv5_0.025"]
mac("updSpSVvsB", num(np.median(sp_svb), 2))
sp_10_5 = MS["lod_es_0.05"] / MS["lod_es_0.1"]
mac("updSpTenVsFive", num(np.median(sp_10_5), 2))
# cost model of this study (5 arms at once, one worker per P-core: slower than the first study)
DTG = 15.0
nA, nB = DTG / 0.01, DTG / 0.025
mA, mB = np.median(MS["lod_0.01"]), np.median(MS["lod_0.025"])
C = (mA - mB) / (nA - nB); Rc = mA - C * nA
mac("updC", num(1e3 * C, 0)); mac("updR", num(Rc, 1))
mac("updRSV", num(np.median(MS["skipv5_0.025"]) - C * nB, 1))
mac("updPredTen", num(Rc + C * DTG / 0.1, 1))

# measured earlier on 12 Dec 2026 (session log): instrumented build, seeds 0-2, dt 0.025, P-core 10, ms per gym step
PROF = [("diffusion", 16.6), ("velocity", 10.2), ("cell_cell", 9.5), ("python", 2.8), ("secretion", 2.1), ("rest", 3.1)]
for k, v in PROF:
    mac("prof" + k.replace("_", "").capitalize(), num(v, 1))
mac("profTotal", num(sum(v for _, v in PROF), 1))
mac("rngOld", "44--51"); mac("rngNew", "33--36"); mac("rngGlobal", r"16\dsep{}5"); mac("rngDraws", r"2\cdot10^{8}")
mac("cciOld", "543"); mac("cciSkip", "102--125")
VOX = [(30, 541), (15, 430), (10, 382), (5, 370), (3.5, 385)]
for v, ns in VOX:
    mac("vox" + {30: "Thirty", 15: "Fifteen", 10: "Ten", 5: "Five", 3.5: "ThreeHalf"}[v], str(ns))
# thesis appendix app_b_vroom.tex (phd repo), measured on 9-10 Dec 2026
mac("thGainOne", r"3\dsep{}5"); mac("thGainSix", r"2\dsep{}3"); mac("thGainTwelve", r"1\dsep{}9")
mac("thVroomSps", "23"); mac("thOrigSps", r"5\dsep{}07"); mac("thLadderOne", r"4\dsep{}5"); mac("thLadderTwelve", r"4\dsep{}9")
mac("maxInteraction", r"2\dsep{}8"); mac("nCellsMean", "160"); mac("nCellsReset", "104")

# ---- benchmarks ---------------------------------------------------------------------------------------------
def ladder(name):
    p = os.path.join(DATA, f"bench_{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None

def sps(L, lev):
    v = [r["steps_per_s"] for r in L["runs"][lev]]
    return np.mean(v), (np.std(v, ddof=1) if len(v) > 1 else 0.0)

LO = ladder("ladder_orig_vs_enh2"); LE = ladder("ladder_enh_vs_enh2"); LS = ladder("ladder_enh_vs_enh2_optin")
if LE:
    a, sa = sps(LE, "A"); b, sb = sps(LE, "B")
    mac("ldOldOne", num(a, 2)); mac("ldOldOneSd", num(sa, 2)); mac("ldNewOne", num(b, 2)); mac("ldNewOneSd", num(sb, 2))
    mac("ldNewVsOld", num(b / a, 3)); mac("ldNewVsOldPct", num(100 * (b / a - 1), 1))
    mac("ldIdentPrefix", LE["same_rewards_A_B"]["A_vs_B"]["identical_prefix"]); mac("ldSteps", LE["steps"])
if LO:
    for lev in "ABCE":
        m, s = sps(LO, lev)
        mac(f"ldO{lev}", num(m, 2 if m < 50 else 1)); mac(f"ldO{lev}Sd", num(s, 2 if m < 50 else 1))
    mac("ldOGainOne", num(sps(LO, "B")[0] / sps(LO, "A")[0], 2))
    mac("ldOGainTwelve", num(sps(LO, "C")[0] / sps(LO, "E")[0], 2))
    mac("ldOmsA", num(1e3 / sps(LO, "A")[0], 0)); mac("ldOmsB", num(1e3 / sps(LO, "B")[0], 1))
if LS:
    a, _ = sps(LS, "A"); b, sb = sps(LS, "B"); c, sc = sps(LS, "C")
    mac("ldSOld", num(a, 2)); mac("ldSOne", num(b, 2)); mac("ldSOneSd", num(sb, 2)); mac("ldSTwelve", num(c, 1))
    mac("ldSTwelveSd", num(sc, 1)); mac("ldSVsOld", num(b / a, 2))
    if LO:
        mac("ldSGainOne", num(b / sps(LO, "A")[0], 2)); mac("ldSGainTwelve", num(c / sps(LO, "E")[0], 2))

PJ = None
p = os.path.join(DATA, "bench_projects.json")
if os.path.exists(p):
    PJ = json.load(open(p))
    THREADS = sorted({v["threads"] for v in PJ.values()})
    PROJ = sorted({v["project"] for v in PJ.values()})
    mean = lambda v: np.mean([x for x in v if x is not None]) if any(x is not None for x in v) else np.nan
    G = {(pr, t): {arm: mean(PJ[f"{pr}|{t}"][arm]) for arm in ("orig", "enh", "enh2", "enh2skip")}
         for pr in PROJ for t in THREADS if f"{pr}|{t}" in PJ}
    for t in THREADS:
        keys = [k for k in G if k[1] == t]
        g_new = np.array([G[k]["orig"] / G[k]["enh2"] for k in keys])
        g_old = np.array([G[k]["orig"] / G[k]["enh"] for k in keys])
        r_new_old = np.array([G[k]["enh"] / G[k]["enh2"] for k in keys])
        r_skip = np.array([G[k]["enh2"] / G[k]["enh2skip"] for k in keys])
        w = {1: "One", 6: "Six", 12: "Twelve"}[t]
        mac(f"pjGNew{w}", num(gmean(g_new), 2)); mac(f"pjGOld{w}", num(gmean(g_old), 2))
        mac(f"pjGNewMin{w}", num(g_new.min(), 1)); mac(f"pjGNewMax{w}", num(g_new.max(), 1))
        mac(f"pjNewOld{w}", num(gmean(r_new_old), 3)); mac(f"pjNewOldMin{w}", num(r_new_old.min(), 2))
        mac(f"pjNewOldMax{w}", num(r_new_old.max(), 2)); mac(f"pjSkip{w}", num(gmean(r_skip), 3))
        mac(f"pjSkipMax{w}", num(r_skip.max(), 2))
        mac(f"pjFaster{w}", int((g_new > 1.05).sum()))
    mac("pjN", len(PROJ))

# ---- figures ------------------------------------------------------------------------------------------------
def fig_upd_equivalence():
    fig, ax = plt.subplots(figsize=(W, 2.9))
    off = {a: (i - 1) * 0.22 for i, a in enumerate(NEW)}
    for j, (key, lab) in enumerate(METRICS):
        for a in NEW:
            r = RES[a][key]
            y = -j + off[a]
            ax.plot([r["dlo"], r["dhi"]], [y, y], color=COLOR[a], lw=2.2, solid_capstyle="butt",
                    label=LABEL[a] if j == 0 else None)
            ax.plot([(r["dlo"] + r["dhi"]) / 2], [y], "o", color=COLOR[a], ms=3)
    ax.axvspan(-0.25, 0.25, color=GREY, alpha=0.12, lw=0)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks([-j for j in range(len(METRICS))], [lab for _, lab in METRICS])
    ax.set(xlabel="$d$ (95% CI) against LOD, $\\Delta t=0.01$", xlim=(-0.45, 0.45))
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, "upd_equivalence")

def fig_upd_speed():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    bp = ax.boxplot([MS[a] for a in ARMS], widths=0.55, showfliers=False, patch_artist=True)
    for patch, a in zip(bp["boxes"], ARMS):
        patch.set(facecolor=COLOR[a], alpha=0.35, edgecolor=COLOR[a])
    for m in bp["medians"]:
        m.set(color="k")
    ax.set_xticks(range(1, len(ARMS) + 1), [SHORT[a] for a in ARMS])
    ax.set(ylabel="ms / gym step", title="(a)", ylim=(0, None))
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    left = 0
    cols = [BLUE, VIOLET, ORANGE, GREY, GREEN, "#bbbbbb"]
    for (k, v), c in zip(PROF, cols):
        ax.barh([0], [v], left=left, color=c, height=0.6)
        if v > 9:
            ax.text(left + v / 2, 0, f"{k.replace('_', ' ')}\n{v:.1f}", ha="center", va="center", fontsize=6.5, color="w")
        else:
            ax.text(left + v / 2, 0.36, f"{k} {v:.1f}", ha="center", va="bottom", fontsize=6, rotation=90)
        left += v
    ax.set(xlabel="ms / gym step, $\\Delta t=0.025$", title="(b)", yticks=[], xlim=(0, left * 1.02), ylim=(-0.6, 1.6))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "upd_speed")

def fig_upd_projects():
    if not PJ:
        return
    fig, axes = plt.subplots(2, 1, figsize=(W, 4.6), sharex=True)
    xs = np.arange(len(PROJ))
    tc = {1: BLUE, 6: GREEN, 12: VIOLET}
    for i, t in enumerate(THREADS):
        g = [G[(pr, t)]["orig"] / G[(pr, t)]["enh2"] for pr in PROJ]
        axes[0].bar(xs + (i - 1) * 0.27, g, 0.26, color=tc[t], label=f"$t={t}$")
        r = [G[(pr, t)]["enh"] / G[(pr, t)]["enh2"] for pr in PROJ]
        axes[1].plot(xs + (i - 1) * 0.27, r, "o", color=tc[t], ms=3.5, label=f"$t={t}$")
    axes[0].axhline(1, color="k", lw=0.8)
    axes[0].set(ylabel="$T_{orig}/T_{new}$", title="(a)  original 1.14.2 / new vroom", yscale="log")
    axes[0].legend(fontsize=7, frameon=False, ncol=3)
    axes[1].axhline(1, color="k", lw=0.8)
    axes[1].set(ylabel="$T_{old}/T_{new}$", title="(b)  manuscript vroom / new vroom")
    axes[1].set_xticks(xs, PROJ, rotation=55, ha="right", fontsize=7)
    fig.tight_layout()
    save(fig, "upd_projects")

for f in (fig_upd_equivalence, fig_upd_speed, fig_upd_projects):
    f()
with open(os.path.join(OUT, "update_macros.tex"), "w") as f:
    f.write("% written by exploration/dt_seeds/make_update_figures.py; do not edit\n")
    f.write("\n".join(MACROS) + "\n")
print(len(MACROS), "macros")
