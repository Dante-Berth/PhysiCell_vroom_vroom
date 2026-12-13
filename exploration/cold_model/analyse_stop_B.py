"""Decision of the time-varying stop test. Policies = ring_drug pulses (time:value); cost c = sum of pulse values.
Criterion fixed before the data: J(p) = mean_t Phi(t) - lam*c(p); oracle picks the best policy per layout on one seed, scored on the other;
single = best one policy for all layouts (same cross-seed rule). STOP (a fixed policy suffices, timing does not depend on the layout)
if gap = oracle - single < 0.05 at lam = 0.25, else GO. usage: python analyse_stop_B.py series.csv"""
import sys, numpy as np, pandas as pd
POL = {0: ("none", 0), 1: ("0.5@0", .5), 2: ("0.5@480", .5), 3: ("0.5@960", .5), 4: ("0.5@1440", .5),
       5: ("1.0@0", 1.), 6: ("1.0@480", 1.), 7: ("1.0@960", 1.), 8: ("1.0@1440", 1.)}
d = pd.read_csv(sys.argv[1]); d["p"] = d.dose.astype(int); seeds = sorted(d.seed.unique()); cfgs = sorted(d.config.unique())
pb = d.groupby(["config", "p", "seed"]).phi.mean().unstack("seed")
n0 = d[d.t == 0].groupby("config").tumor.first(); last = d[d.t == d.t.max()].groupby(["config", "p"]).tumor.mean().reset_index()
last["r"] = last.tumor / last.config.map(n0)
print("policy: mean Phi_bar | tumor end/start")
for p, (nm, c) in POL.items(): print(f"  {nm:9s} {pb.xs(p, level='p').mean().mean():.3f} | {last[last.p==p].r.mean():.2f}")
G = {}
for lam in (0.1, 0.25, 0.5):
    cost = np.array([POL[p][1] for p in pb.index.get_level_values("p")])
    J = pb.sub(lam * cost, axis=0); gaps, orc_all, sing_all = [], [], []
    for a in seeds:
        b = [s for s in seeds if s != a][0]; Ja = J[a].unstack("p"); Jb = J[b].unstack("p")
        orc = np.mean([Jb.loc[c, Ja.loc[c].idxmax()] for c in cfgs]); sing = Jb[Ja.mean().idxmax()].mean()
        gaps.append(orc - sing); orc_all.append(orc); sing_all.append(sing)
    cstar = J.mean(axis=1).unstack("p").idxmax(axis=1).map(lambda p: POL[p][0])
    G[lam] = np.mean(gaps)
    print(f"lam={lam}: oracle {np.mean(orc_all):.3f} single {np.mean(sing_all):.3f} gap {G[lam]:.3f} per fold {np.round(gaps,3).tolist()} best-policy histogram {cstar.value_counts().to_dict()}")
print("DECISION at lam=0.25 (gap %.3f):" % G[0.25], "STOP (a fixed policy suffices)" if G[0.25] < 0.05 else "GO (the best policy depends on the layout)")
