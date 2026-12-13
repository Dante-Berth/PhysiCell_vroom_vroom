"""Decision of stop test C (reformation, CD8 toxicity, hidden fibroblast division rate; fixed policies vs feedback controllers).
J(p) = mean_t Phi(t) - lam*cost(p), cost = measured integral of mean ring_drug dt / 1000 min (cost.csv), per layout and seed.
Criterion fixed before the data: GO (feedback matters) if, at lam = 0.25, the best CONTROLLER beats the best single FIXED policy by more than 0.05,
both chosen on one seed and scored on the other (mean over layouts, both folds). Otherwise STOP. Also printed: the oracle over fixed policies per layout.
usage: python analyse_stop_C.py OUTDIR [OUTDIR2 ...]"""
import sys, numpy as np, pandas as pd
FIXED = {0: "none", 1: "1.0@0", 2: "0.5@0", 3: "0.5 x3", 4: "0.5 x6", 5: "1.0 x2", 6: "2.0@0"}
CTRL = {7: "C 240/60/0.5", 8: "C 240/20/0.5", 9: "C 240/20/1.0", 10: "C 120/5/0.5"}
d = pd.concat([pd.read_csv(f"{o}/series.csv") for o in sys.argv[1:]]); c = pd.concat([pd.read_csv(f"{o}/cost.csv") for o in sys.argv[1:]])
d["p"] = d.dose.astype(int); seeds = sorted(d.seed.unique()); cfgs = sorted(d.config.unique())
pb = d.groupby(["config", "p", "seed"]).phi.mean().rename("phi").reset_index().merge(c.rename(columns={"policy": "p"}), on=["config", "p", "seed"])
n0 = d[d.t == 0].groupby("config").tumor.first(); last = d[d.t == d.t.max()].groupby(["config", "p"]).agg(tumor=("tumor", "mean"), cd8=("cd8", "mean"), fib=("fib", "mean")).reset_index()
print("policy: Phi_bar | cost | tumor end/start | cd8 end | fib end")
for p, nm in {**FIXED, **CTRL}.items():
    x = pb[pb.p == p]; l = last[last.p == p]
    print(f"  {nm:13s} {x.phi.mean():.3f} | {x.cost.mean():.2f} | {(l.tumor / l.config.map(n0)).mean():.2f} | {l.cd8.mean():.0f} | {l.fib.mean():.0f}")
G = {}
for lam in (0.1, 0.25, 0.5):
    pb["J"] = pb.phi - lam * pb.cost; J = pb.pivot_table(index=["config", "seed"], columns="p", values="J")
    gc, go = [], []
    for a in seeds:
        b = [s for s in seeds if s != a][0]; Ja = J.xs(a, level="seed"); Jb = J.xs(b, level="seed")
        bf = Ja[list(FIXED)].mean().idxmax(); bc = Ja[list(CTRL)].mean().idxmax()
        orc = np.mean([Jb.loc[k, Ja.loc[k, list(FIXED)].idxmax()] for k in cfgs])
        gc.append(Jb[bc].mean() - Jb[bf].mean()); go.append(orc - Jb[bf].mean())
    G[lam] = np.mean(gc)
    print(f"lam={lam}: best controller minus best fixed {G[lam]:.3f} (folds {np.round(gc,3).tolist()}); oracle-fixed minus best fixed {np.mean(go):.3f}")
print("DECISION at lam=0.25 (gap %.3f):" % G[0.25], "GO (feedback beats every fixed policy)" if G[0.25] > 0.05 else "STOP (a fixed policy is as good)")
