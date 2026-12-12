#!/usr/bin/env python3
"""Figures, tables and number macros of the dt_diffusion / solver report (skill rapport-cours).

    ../PhysiCell/.venv/bin/python exploration/dt_seeds/make_report_figures.py reports/2026-12-12/dt_solver

Reads <dir>/data/*.csv (written by report_data.py) and writes <dir>/fig_*.{pdf,png} and <dir>/dtsolver_macros.tex.
No number is typed in the .tex files: they \\input the macros. Inside the figures: symbols and code names only.
Decimal separator in the macros is \\dsep (the French document defines it as {,}).
"""
import csv, os, sys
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
ARMS = ["lod_0.01", "lod_0.025", "lod_es_0.025", "cn_es_0.05"]
ARM_LABEL = {"lod_0.01": "LOD, $\\Delta t=0.01$", "lod_0.025": "LOD, $\\Delta t=0.025$",
             "lod_es_0.025": "LOD + exp_strang, $\\Delta t=0.025$", "cn_es_0.05": "CN-ADI + exp_strang, $\\Delta t=0.05$"}
ARM_COLOR = {"lod_0.01": GREY, "lod_0.025": BLUE, "lod_es_0.025": GREEN, "cn_es_0.05": VIOLET}
PAIR_LABEL = {("lod", "implicit"): "LOD + implicit", ("lod", "exp_strang"): "LOD + exp_strang",
              ("cn_adi", "implicit"): "CN-ADI + implicit", ("cn_adi", "exp_strang"): "CN-ADI + exp_strang"}
PAIR_COLOR = {("lod", "implicit"): GREY, ("lod", "exp_strang"): GREEN, ("cn_adi", "implicit"): ORANGE,
              ("cn_adi", "exp_strang"): VIOLET}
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

# ---- data ---------------------------------------------------------------------------------------------------
EP = defaultdict(dict)
for r in read("episodes.csv"):
    EP[r["arm"]][int(r["seed"])] = {k: float(v) for k, v in r.items() if k != "arm"}
SEEDS = sorted(EP["lod_0.01"])
K = int(EP["lod_0.01"][SEEDS[0]]["K"])
col = lambda arm, key: np.array([EP[arm][s][key] for s in SEEDS])
ACC = read("accuracy.csv")
STAB = read("stability.csv")
IDENT = read("identity.csv")
mac("nSeeds", len(SEEDS)); mac("Kprefix", K)
mac("nIdentical", sum(int(r["identical"]) for r in IDENT))

# Measured outside report_data.py, earlier on 2026-12-12 (session log): classic-project checks.
mac("nMatMoving", "45"); mac("nMatStatic", "39"); mac("nMatFix", "15")
mac("driftLODa", r"2\dsep{}1\cdot10^{-2}"); mac("driftCNa", r"2\dsep{}1\cdot10^{-3}")
mac("driftLODb", r"1\dsep{}1\cdot10^{-1}"); mac("driftCNb", r"1\dsep{}0\cdot10^{-2}")
mac("driftBug", r"0\dsep{}13")
# physigym influx episodes, 3 seeds per arm, E-cores (session log, 2026-12-12)
mac("influxRetA", r"$-$309\dsep{}5, $-$352\dsep{}6, $-$309\dsep{}9"); mac("influxRetB", r"$-$334\dsep{}5, $-$351\dsep{}6, $-$334\dsep{}7")
mac("influxSpeed", r"2\dsep{}1--2\dsep{}4")
mac("bugSteps", "80--190"); mac("bugEpisodes", "6")  # first CN-ADI physigym episodes, before the gradient fix

# ---- statistics of the seed study ---------------------------------------------------------------------------
METRICS = [("steps_cap479", "$L$"), ("return_479", "$G$"), ("tumor_K", "$N_{\\mathrm{tum}}(K)$"),
           ("tumor_meanK", "$\\bar N_{\\mathrm{tum}}$"), ("M1_meanK", "$\\bar N_{\\mathrm{M1}}$"),
           ("M2_meanK", "$\\bar N_{\\mathrm{M2}}$"), ("M2_frac_meanK", "$\\bar f_{\\mathrm{M2}}$")]
TAG = {"lod_0.025": "B", "lod_es_0.025": "ES", "cn_es_0.05": "CN"}

def compare(a, b):
    diff = b - a
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    lo, hi = diff.mean() - 1.96 * se, diff.mean() + 1.96 * se
    return dict(ma=a.mean(), mb=b.mean(), d=diff.mean(), lo=lo, hi=hi, dlo=lo / pooled, dhi=hi / pooled,
                pw=stats.ttest_ind(a, b, equal_var=False).pvalue, pmw=stats.mannwhitneyu(a, b).pvalue,
                pks=stats.ks_2samp(a, b).pvalue)

RES = {arm: {k: compare(col("lod_0.01", k), col(arm, k)) for k, _ in METRICS} for arm in TAG}
dmax = max(max(abs(r["dlo"]), abs(r["dhi"])) for arm in RES for r in RES[arm].values())
pmin = min(min(r["pw"], r["pmw"]) for arm in RES for r in RES[arm].values())
mac("dMax", num(dmax, 2)); mac("pMinWM", num(pmin, 3))
for arm, t in TAG.items():
    for key, short in (("steps_cap479", "L"), ("return_479", "G"), ("tumor_K", "N")):
        r = RES[arm][key]
        if arm == "lod_0.025":
            mac(f"m{short}A", num(r["ma"], 1 if short != "G" else 2))
        mac(f"m{short}{t}", num(r["mb"], 1 if short != "G" else 2))
        mac(f"lo{short}{t}", num(r["lo"], 1 if short != "G" else 2))
        mac(f"hi{short}{t}", num(r["hi"], 1 if short != "G" else 2))
        mac(f"p{short}{t}", num(r["pw"], 2))
raw_len_ks = stats.ks_2samp(col("lod_0.01", "steps"), col("cn_es_0.05", "steps")).pvalue
mac("pKSrawCN", r"10^{%d}" % int(np.floor(np.log10(max(raw_len_ks, 1e-300)))) if raw_len_ks < 1e-3 else num(raw_len_ks, 3))
mac("pKSGcn", num(RES["cn_es_0.05"]["return_479"]["pks"], 3))
mac("nTests", 3 * len(METRICS) * 3)

trunc = {a: col(a, "steps") >= 479 for a in ARMS}
at480 = {a: int((col(a, "steps") == 480).sum()) for a in ARMS}
at479 = {a: int((col(a, "steps") == 479).sum()) for a in ARMS}
for a, t in zip(ARMS, ["A", "B", "ES", "CN"]):
    mac(f"nTrunc{t}", int(trunc[a].sum())); mac(f"nAtEighty{t}", at480[a]); mac(f"nAtSeventyNine{t}", at479[a])
ta, tb = int(trunc["lod_0.01"].sum()), int(trunc["cn_es_0.05"].sum())
mac("pFisherTrunc", num(stats.fisher_exact([[ta, len(SEEDS) - ta], [tb, len(SEEDS) - tb]])[1], 2))

MS = {a: col(a, "ms_per_step") for a in ARMS}
for a, t in zip(ARMS, ["A", "B", "ES", "CN"]):
    mac(f"ms{t}", num(np.median(MS[a]), 1))
    if a != "lod_0.01":
        sp = MS["lod_0.01"] / MS[a]
        mac(f"sp{t}", num(np.median(sp), 2)); mac(f"spLo{t}", num(np.percentile(sp, 25), 2)); mac(f"spHi{t}", num(np.percentile(sp, 75), 2))
sp_es_vs_b = MS["lod_0.025"] / MS["lod_es_0.025"]
mac("spESvsB", num(np.median(sp_es_vs_b), 2)); mac("costES", num(100 * (1 / np.median(sp_es_vs_b) - 1), 1))
mac("gainCNvsB", num(100 * (np.median(MS["lod_0.025"]) / np.median(MS["cn_es_0.05"]) - 1), 0))

# cost model: T = R + C n, n = dt_gym / dt diffusion steps per gym step (LOD medians at dt 0.01 and 0.025)
DTG = 15.0
nA, nB = DTG / 0.01, DTG / 0.025
mA, mB = np.median(MS["lod_0.01"]), np.median(MS["lod_0.025"])
C = (mA - mB) / (nA - nB); Rc = mA - C * nA
nCN = DTG / 0.05
c_cn = (np.median(MS["cn_es_0.05"]) - Rc) / nCN
mac("costC", num(1e3 * C, 0)); mac("costR", num(Rc, 1)); mac("amdahl", num(mA / Rc, 2))
mac("predLODfive", num(Rc + C * nCN, 1)); mac("spPredLODfive", num(mA / (Rc + C * nCN), 2))
mac("costCN", num(1e3 * c_cn, 0)); mac("ratioCN", num(c_cn / C, 1))
mac("nA", int(nA)); mac("nB", int(nB)); mac("nCN", int(nCN))
mac("shareA", num(100 * C * nA / mA, 0)); mac("shareB", num(100 * C * nB / mB, 0))

# ---- harness ------------------------------------------------------------------------------------------------
def acc(case, s, m, key="err_max"):
    rows = [r for r in ACC if r["case"] == case and r["solver"] == s and r["cell_step"] == m]
    return np.array([float(r["dt"]) for r in rows]), np.array([float(r[key]) for r in rows])

dts, e_lod = acc("nowall", "lod", "implicit")
_, e_lodes = acc("nowall", "lod", "exp_strang")
_, e_cnimp = acc("nowall", "cn_adi", "implicit")
_, e_cn = acc("nowall", "cn_adi", "exp_strang")
order = lambda e, i, j: np.log(e[j] / e[i]) / np.log(dts[j] / dts[i])
for i, t in enumerate(["a", "b", "c", "d"]):
    mac(f"eLOD{t}", num(100 * e_lod[i], 2)); mac(f"eLODES{t}", num(100 * e_lodes[i], 2))
    mac(f"eCNimp{t}", num(100 * e_cnimp[i], 2)); mac(f"eCN{t}", num(100 * e_cn[i], 2))
mac("ordLOD", num(order(e_lod, 0, 2), 2)); mac("ordCN", num(order(e_cn, 0, 2), 2)); mac("ordCNimp", num(order(e_cnimp, 0, 2), 2))
mac("ordLODES", num(order(e_lodes, 0, 2), 2))
def dt_equal(e, target):  # dt at which the error equals target, log-log interpolation
    ld, le = np.log(dts), np.log(e)
    return float(np.exp(np.interp(np.log(target), le, ld)))
mac("dtEqCN", num(dt_equal(e_cn, e_lod[0]), 3)); mac("dtEqLODES", num(dt_equal(e_lodes, e_lod[0]), 3))
_, w_lod = acc("wall", "lod", "implicit", "err_drug_1")
_, w_cn = acc("wall", "cn_adi", "exp_strang", "err_drug_1")
_, wmin_cn = acc("wall", "cn_adi", "exp_strang", "min_drug_1")
for i, t in enumerate(["a", "b", "c", "d"]):
    mac(f"wLOD{t}", num(100 * w_lod[i], 2)); mac(f"wCN{t}", num(100 * w_cn[i], 2))
mac("ordWallCN", num(order(w_cn, 0, 2), 2)); mac("ordWallLOD", num(order(w_lod, 0, 2), 2))
mac("wMinCN", num(wmin_cn.min(), 3))

st = [r for r in STAB if r["case"] == "wall_on"]
st_r = np.array([float(r["r"]) for r in st]); st_dt = np.array([float(r["dt"]) for r in st])
st_amp = np.array([max(abs(float(r["min_drug_1"])), abs(float(r["max_drug_1"]))) for r in st])
ok = st_amp < 1.01
mac("rStable", num(st_r[ok].max(), 1)); mac("dtStable", num(st_dt[ok].max(), 2))
mac("rUnstable", num(st_r[~ok].min(), 1)); mac("dtUnstable", num(st_dt[~ok].min(), 2))
mac("ampUnstable", r"10^{%d}" % int(np.log10(st_amp[~ok][0])))
mac("ampStableMax", num(st_amp[ok].max(), 4))
mac("guardR", "4"); mac("guardDt", num(4 / 30, 3)); mac("Ddrug", "30")
mac("marginGuard", num(4 / (30 * 0.05), 1)); mac("rFive", num(30 * 0.05, 1))
mac("marginUnstable", num(st_r[ok].max() / (30 * 0.05), 1))
off = [r for r in STAB if r["case"] == "wall_off" and r["solver"] == "cn_adi" and float(r["dt"]) <= 0.2]
mac("minOffCN", num(min(float(r["min_drug_1"]) for r in off), 3))

# ---- time scales of the configuration (config/PhysiCell_settings.xml; drug_1 D = 30 in the influx configuration) ----
SUBST = [("Anti", 3.0, 0.001), ("Pro", 3.0, 0.001), ("Drug", 30.0, 0.05), ("Tmol", 2.0, 0.1), ("Cyto", 0.003, 0.01)]
for tag, D, lam in SUBST:
    mac(f"tauD{tag}", num(1.0 / D, 3) if 1.0 / D < 10 else num(1.0 / D, 0))
    mac(f"tauL{tag}", num(1.0 / lam, 0))
    mac(f"rB{tag}", num(D * 0.025, 3) if D * 0.025 < 0.01 else num(D * 0.025, 3))
    mac(f"tauDom{tag}", num(63.0 ** 2 / (np.pi ** 2 * D), 0))
mac("kMac", "20"); mac("tauK", num(1 / 20, 2)); mac("khB", num(20 * 0.025, 2)); mac("khBhalf", num(20 * 0.0125, 2))
mac("implB", num(1 / (1 + 20 * 0.025), 3)); mac("exactB", num(np.exp(-20 * 0.025), 3))

# ---- figures ------------------------------------------------------------------------------------------------
def fig_accuracy():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6))
    for ax, case, key, title in ((axes[0], "nowall", "err_max", "(a)  $\\mathrm{max}_s\\, e_s$"),
                                 (axes[1], "wall", "err_drug_1", "(b)  $e_{\\mathrm{drug\\_1}}$, $\\rho_{\\mathrm{wall}}=1$")):
        for pair in PAIR_LABEL:
            x, y = acc(case, *pair, key)
            ax.loglog(x, y, "o-", color=PAIR_COLOR[pair], ms=3.5, lw=1.4, label=PAIR_LABEL[pair])
        ref = acc(case, "lod", "implicit", key)[1][0]
        ax.axhline(ref, color=GREY, lw=0.8, ls=":")
        x0 = np.array([0.01, 0.1])
        ax.loglog(x0, 3e-3 * (x0 / 0.01), color="k", lw=0.6, ls="--")
        ax.loglog(x0, 1e-4 * (x0 / 0.01) ** 2, color="k", lw=0.6, ls="--")
        ax.text(0.106, 3e-2, "$\\propto\\Delta t$", fontsize=8, ha="left", va="center")
        ax.text(0.106, 1e-2, "$\\propto\\Delta t^2$", fontsize=8, ha="left", va="center")
        ax.set(xlabel="$\\Delta t$ (min)", title=title, xlim=(0.008, 0.17))
    axes[0].set_ylabel("$e$")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "accuracy")

def fig_stability():
    fig, ax = plt.subplots(figsize=(W, 2.2))
    ax.semilogy(st_r[ok], st_amp[ok], "o", color=VIOLET, ms=4)
    ax.semilogy(st_r[~ok], st_amp[~ok], "x", color=RED, ms=6, mew=1.6)
    ax.axvline(4, color=GREEN, lw=1.2)
    ax.text(4.05, 1e100, "CN_ADI_MAX_R $=4$", color=GREEN, fontsize=8, va="center")
    ax.axvspan(st_r[ok].max(), st_r[~ok].min(), color=RED, alpha=0.12, lw=0)
    ax.set_yticks([1, 1e50, 1e100, 1e150])
    ax.set(xlabel="$r=D\\,\\Delta t/\\Delta x^2$", ylabel="$\\max_x|\\rho_{\\mathrm{drug\\_1}}|$, $t=1440$", xlim=(2.8, 6.2))
    fig.tight_layout()
    save(fig, "stability")

def fig_equivalence():
    fig, ax = plt.subplots(figsize=(W, 2.9))
    arms = list(TAG)
    off = {a: (i - 1) * 0.22 for i, a in enumerate(arms)}
    for j, (key, lab) in enumerate(METRICS):
        for a in arms:
            r = RES[a][key]
            y = -j + off[a]
            ax.plot([r["dlo"], r["dhi"]], [y, y], color=ARM_COLOR[a], lw=2.2, solid_capstyle="butt",
                    label=ARM_LABEL[a] if j == 0 else None)
            ax.plot([(r["dlo"] + r["dhi"]) / 2], [y], "o", color=ARM_COLOR[a], ms=3)
    ax.axvspan(-0.25, 0.25, color=GREY, alpha=0.12, lw=0)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks([-j for j in range(len(METRICS))], [lab for _, lab in METRICS])
    ax.set(xlabel="$d$ (95% CI)", xlim=(-0.45, 0.45))
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, "equivalence")

def fig_length():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for a in ARMS:
        x = np.sort(col(a, "steps"))
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=ARM_COLOR[a], lw=1.3)
    ax.set(xlabel="$L$ (gym steps)", ylabel="ECDF", title="(a)", xlim=(280, 490))
    ax = axes[1]
    xs = np.arange(len(ARMS))
    ax.bar(xs - 0.2, [at479[a] for a in ARMS], 0.38, color=[ARM_COLOR[a] for a in ARMS], alpha=0.5, label="$L=479$")
    ax.bar(xs + 0.2, [at480[a] for a in ARMS], 0.38, color=[ARM_COLOR[a] for a in ARMS], label="$L=480$")
    for x, a in zip(xs, ARMS):
        ax.text(x - 0.2, at479[a] + 1, str(at479[a]), ha="center", fontsize=7)
        ax.text(x + 0.2, at480[a] + 1, str(at480[a]), ha="center", fontsize=7)
    ax.set_xticks(xs, ["A", "B", "ES", "CN"])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREY, alpha=0.5, label="$L=479$"), Patch(color=GREY, label="$L=480$")],
              fontsize=7, frameon=False, loc="upper right")
    ax.set(title="(b)", ylabel="$n$", ylim=(0, 95))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "length")

def fig_speed():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    bp = ax.boxplot([MS[a] for a in ARMS], widths=0.55, showfliers=False, patch_artist=True)
    for patch, a in zip(bp["boxes"], ARMS):
        patch.set(facecolor=ARM_COLOR[a], alpha=0.35, edgecolor=ARM_COLOR[a])
    for m in bp["medians"]:
        m.set(color="k")
    ax.set_xticks(range(1, 5), ["A", "B", "ES", "CN"])
    ax.set(ylabel="ms / gym step", title="(a)", ylim=(0, None))
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    n = np.linspace(0, 1600, 50)
    ax.plot(n, Rc + C * n, color=GREY, lw=1.2)
    ax.axhline(Rc, color=GREY, lw=0.8, ls=":")
    for a, nn in (("lod_0.01", nA), ("lod_0.025", nB), ("lod_es_0.025", nB), ("cn_es_0.05", nCN)):
        ax.plot([nn], [np.median(MS[a])], "o", color=ARM_COLOR[a], ms=5)
    ax.text(1000, Rc + C * 1000 - 9, "$R+c\\,n$", color=GREY, fontsize=8)
    ax.text(30, Rc + 2, "$R$", color=GREY, fontsize=8)
    ax.set(xlabel="$n=\\Delta t_{\\mathrm{gym}}/\\Delta t$", ylabel="ms / gym step", title="(b)", ylim=(0, 90), xlim=(0, 1600))
    fig.tight_layout()
    save(fig, "speed")

for f in (fig_accuracy, fig_stability, fig_equivalence, fig_length, fig_speed):
    f()
with open(os.path.join(OUT, "dtsolver_macros.tex"), "w") as f:
    f.write("% written by exploration/dt_seeds/make_report_figures.py; do not edit\n\\providecommand{\\dsep}{.}\\providecommand{\\minus}{\\ensuremath{-}}\n")
    f.write("\n".join(MACROS) + "\n")
print(len(MACROS), "macros")
