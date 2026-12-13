"""Decision of the path A stop test (criterion fixed before the data, see README_pathA section 'Criterion').
J(c) = mean_t Phi(t) - lam * c, per layout and seed. Oracle: best dose per layout chosen on one seed, scored on the OTHER seed (no winner's curse).
Single: best one dose for all layouts, chosen on one seed, scored on the other. gap = oracle - single. Stop (a constant dose suffices) if gap < 0.05 at lam = 0.25.
usage: python analyse_stop_A.py series.csv"""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]); doses = sorted(d.dose.unique()); seeds = sorted(d.seed.unique()); cfgs = sorted(d.config.unique())
phibar = d.groupby(["config", "dose", "seed"]).phi.mean().unstack("seed")           # mean over snapshots
last = d[d.t == d.t.max()]; ratio = last.set_index(["config", "dose", "seed"]).tumor
n0 = d[d.t == 0].groupby("config").tumor.first()
print("layouts", len(cfgs), "doses", doses, "seeds", seeds, "| mean Phi_bar by dose:", phibar.mean(axis=1).groupby("dose").mean().round(3).to_dict())
rr = ratio.groupby(["config", "dose"]).mean().reset_index(); rr["r"] = rr.tumor / rr.config.map(n0); tr = rr.groupby("dose").r.mean().round(2).to_dict()
print("tumor end / start by dose (mean over layouts and seeds):", tr)
G = {}
for lam in (0.1, 0.25, 0.5):
    J = phibar.sub(lam * np.array([x for x in phibar.index.get_level_values("dose")]), axis=0)
    gaps, orc_all, sing_all = [], [], []
    for a in seeds:
        b = [s for s in seeds if s != a][0]
        Ja = J[a].unstack("dose"); Jb = J[b].unstack("dose")
        orc = np.mean([Jb.loc[c, Ja.loc[c].idxmax()] for c in cfgs])                  # dose picked on seed a, scored on seed b
        c1 = Ja.mean().idxmax(); sing = Jb[c1].mean()
        gaps.append(orc - sing); orc_all.append(orc); sing_all.append(sing)
    best = J.mean(axis=1).unstack("dose")
    cstar = best.idxmax(axis=1)
    print(f"lam={lam}: oracle {np.mean(orc_all):.3f}  single-dose {np.mean(sing_all):.3f}  gap {np.mean(gaps):.3f} (per fold {np.round(gaps,3).tolist()})  best-dose histogram {cstar.value_counts().sort_index().to_dict()}")
    G[lam] = np.mean(gaps)
print("DECISION at lam=0.25 (gap %.3f):" % G[0.25], "STOP (constant suffices)" if G[0.25] < 0.05 else "GO (dose depends on the layout)")
