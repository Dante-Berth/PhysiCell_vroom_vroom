"""Stop test D (fast reformation 0, 2e-3, 6e-3 /min; horizon 6000 min), revised reward (no new simulation; re-scores the runs of stop_test_D_data/).
R(run) = mean_t Phi_abs(t) + KAPPA*(1 - tumor_end/tumor_0) - lam*cost,   Phi_abs = (CD8 in contact with tumor)/(CD8 at t=0) = phi*cd8/cd8_0.
Rationale: Phi (a fraction of living CD8) was gamed by CD8 toxicity (stop_test_C result). Phi_abs cannot be raised by killing CD8, and the kill term
rewards the tumor actually shrinking. Constants fixed BEFORE this analysis: KAPPA = 0.5, primary lam = 0.1 (sensitivity 0.05, 0.25).
Caveat disclosed: Phi_abs at lam 0.1/0.25/0.5 had already been seen (exploratory), so this is not a blind test.
Same constants and criterion as stop test C, fixed before the data of D. Policy specs in stop_test_D.sh. Criterion: GO if best controller - best fixed policy > 0.05 at lam = 0.1, both chosen on one seed and scored on the other. usage: python analyse_stop_C2.py DATADIR"""
import sys, numpy as np, pandas as pd, glob
KAPPA = 0.5
D = sys.argv[1]
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/series_*.csv"))]); c = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/cost_*.csv"))])
d["p"] = d.dose.astype(int); n0 = d[d.t == 0].groupby("config")[["cd8", "tumor"]].first(); d["pa"] = d.phi * d.cd8 / d.config.map(n0.cd8)
g = d.groupby(["config", "p", "seed"]); r = g.pa.mean().rename("pa").to_frame()
r["shrink"] = 1 - g.tumor.last() / d.config.map(n0.tumor).groupby([d.config, d.p, d.seed]).first().reindex(r.index)
r = r.reset_index().merge(c.rename(columns={"policy": "p"}), on=["config", "p", "seed"])
FIXED = {0: "none", 1: "1.0@0", 2: "0.5@0", 3: "0.5 per2000", 4: "0.5 per1000", 5: "1.0@0,3000", 6: "2.0@0"}; CTRL = {7: "C240/60/.5", 8: "C240/20/.5", 9: "C240/20/1", 10: "C120/5/.5"}
NM = {**FIXED, **CTRL}; seeds = sorted(r.seed.unique()); cfgs = sorted(r.config.unique())
print("policy: Phi_abs | shrink | cost")
for p, nm in NM.items(): x = r[r.p == p]; print(f"  {nm:11s} {x.pa.mean():.3f} | {x.shrink.mean():.2f} | {x.cost.mean():.2f}")
res = {}
for lam in (0.05, 0.1, 0.25):
    r["J"] = r.pa + KAPPA * r.shrink - lam * r.cost; J = r.pivot_table(index=["config", "seed"], columns="p", values="J"); gc, go, bf_, bc_ = [], [], [], []
    for a in seeds:
        b = [s for s in seeds if s != a][0]; Ja = J.xs(a, level="seed"); Jb = J.xs(b, level="seed")
        bf = Ja[list(FIXED)].mean().idxmax(); bc = Ja[list(CTRL)].mean().idxmax()
        gc.append(Jb[bc].mean() - Jb[bf].mean()); go.append(np.mean([Jb.loc[k, Ja.loc[k, list(FIXED)].idxmax()] for k in cfgs]) - Jb[bf].mean()); bf_.append(NM[bf]); bc_.append(NM[bc])
    res[lam] = np.mean(gc)
    print(f"lam={lam}: controller minus fixed {res[lam]:.3f} (folds {np.round(gc,3).tolist()}) | oracle-fixed minus fixed {np.mean(go):.3f} | best fixed {bf_} best ctrl {bc_}")
print("DECISION at lam=0.1 (gap %.3f):" % res[0.1], "GO" if res[0.1] > 0.05 else "STOP")
