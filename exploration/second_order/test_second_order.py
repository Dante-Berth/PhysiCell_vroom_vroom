#!/usr/bin/env python3
"""Second-order-in-time diffusion schemes vs BioFVM's LOD (numpy, on top of exploration/test_dt_ideas.py's Model).

BioFVM's LOD is implicit Euler per direction: first order in time, so the cell-step Strang splitting
(BIOFVM_CELL_STEP=exp_strang) still leaves an error ~ dt. Diffusion schemes tested here:
  LOD     BioFVM (reference point: what runs today)
  CN-ADI  Peaceman-Rachford ADI = Crank-Nicolson in each direction (decay split by 2). Second order,
          A-stable but not L-stable: modes with D*dt*k/2 > 1 change sign, so it can overshoot near cells.
  RICH    Richardson extrapolation of LOD: 2*L(dt/2)L(dt/2) - L(dt). Second order, 3 LOD solves per step.
  EXACT   exact DCT step (cost ~5x LOD in C++, see speedup_notes 5b): the best any diffusion step can do.
Cell steps: IMP (today) / EXP (exact), splitting LIE (today) / STR (Strang), as in test_dt_ideas.py.
Cells: the config's static rates plus the rule maxima for macrophages (pro and anti secretion 10/min),
as in BioFVM/tests/test_cell_step.cpp.

usage: python3 exploration/second_order/test_second_order.py [--T 15]
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from test_dt_ideas import Model, errors, load_config  # noqa: E402


class Model2(Model):
    def _lap(self, n):
        L = np.diag(np.full(n, -2.0)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
        L[0, 0] = L[-1, -1] = -1.0  # zero flux
        return L / self.dx**2

    def diff_ops(self, kind, dt):
        if kind in ("LOD", "EXACT"):
            return super().diff_ops(kind, dt)
        key = (kind, dt)
        if key in self._cache:
            return self._cache[key]
        ops = []
        for s in range(self.ns):
            D, lam = self.D[s], self.lam[s]
            if kind == "CN-ADI":
                if D == 0:
                    ops.append(("pt", (1 - lam * dt / 2) / (1 + lam * dt / 2)))
                    continue
                def g(n):  # (I - dt/2 A)^-1 (I + dt/2 A), A = D Lap - lam/2
                    A = D * self._lap(n) - lam / 2 * np.eye(n)
                    return np.linalg.solve(np.eye(n) - dt / 2 * A, np.eye(n) + dt / 2 * A)
                ops.append(("mat", g(self.ny), g(self.nx).T))
            elif kind == "RICH":
                full = super().diff_ops("LOD", dt)[s]
                half = super().diff_ops("LOD", dt / 2)[s]
                if full[0] == "pt":
                    ops.append(("pt", 2 * half[1] ** 2 - full[1]))
                else:  # not separable as one (gy, gx) pair: keep both and combine in diffuse()
                    ops.append(("rich", half, full))
        self._cache[key] = ops
        return ops

    def diffuse(self, rho, kind, dt):
        if kind != "RICH":
            return super().diffuse(rho, kind, dt)
        for s, op in enumerate(self.diff_ops(kind, dt)):
            if op[0] == "pt":
                rho[s] *= op[1]
                continue
            _, (_, hy, hx), (_, fy, fx) = op
            r = rho[s].reshape(self.ny, self.nx)
            rho[s] = (2 * (hy @ (hy @ r @ hx) @ hx) - fy @ r @ fx).ravel()

    def run(self, diff, src, split, dt, T):
        rho = super().run(diff, src, split, dt, T)
        return rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/PhysiCell_settings.xml")
    ap.add_argument("--T", type=float, default=15.0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    vol, S, Tg, U = cfg[3]["macrophage"]
    S = dict(S, pro_tumoral_factor=10.0, anti_tumoral_factor=10.0)  # rule maxima (cell_rules.csv)
    cfg[3]["macrophage"] = (vol, S, Tg, U)
    M = Model2(cfg, 63, 63, cfg[0], cfg[1], {"tumor": 64, "t_cell": 8, "macrophage": 32})

    t0 = time.time()
    ref = M.run("EXACT", "EXP", "STR", 0.0005, a.T)
    ref2 = M.run("EXACT", "EXP", "STR", 0.001, a.T)
    print(f"T = {a.T} min; reference EXACT-EXP-STR dt 0.0005, its error vs dt 0.001: {max(errors(ref2, ref)):.1e} ({time.time() - t0:.0f} s)")
    print("field max in ref: " + ", ".join(f"{n[:10]} {v:.3g}" for n, v in zip(M.names, np.abs(ref).max(axis=1))))

    dts = [0.01, 0.025, 0.05, 0.1, 0.2]
    schemes = [("LOD", "IMP", "LIE"), ("LOD", "EXP", "STR"),
               ("CN-ADI", "IMP", "LIE"), ("CN-ADI", "EXP", "STR"),
               ("RICH", "EXP", "STR"), ("EXACT", "EXP", "STR")]
    print("\nmax over substrates of max|drho|/max|rho_ref|; last column: min value at dt 0.1 (negative = overshoot)")
    print(f"{'scheme':20s}" + "".join(f"{d:>10}" for d in dts) + f"{'min@0.1':>11s}")
    tab = {}
    for sc in schemes:
        row = []
        for dt in dts:
            r = M.run(*sc, dt, a.T)
            tab[(sc, dt)] = (max(errors(r, ref)), float(r.min()))
            row.append(tab[(sc, dt)][0])
        print(f"{'-'.join(sc):20s}" + "".join(f"{e:10.2e}" for e in row) + f"{tab[(sc, 0.1)][1]:11.2e}")

    base = tab[(("LOD", "IMP", "LIE"), 0.01)][0]
    # per-step cost relative to one LOD step (estimates, not measured): CN-ADI = LOD sweeps + one explicit
    # stencil per direction; RICH = 3 LOD solves; EXACT = dense DCT (measured ~5x in speedup_notes 5b).
    cost = {"LOD": 1.0, "CN-ADI": 1.3, "RICH": 3.0, "EXACT": 5.0}
    print(f"\ntoday = LOD-IMP-LIE dt 0.01: {base:.2e}. Largest dt with error <= today (log-log interpolation), "
          f"and estimated diffusion speedup = (dt / 0.01) / cost per step:")
    for sc in schemes:
        e = np.array([tab[(sc, dt)][0] for dt in dts])
        ok = e <= base
        if not ok.any():
            print(f"  {'-'.join(sc):20s} none (error at 0.01 = {e[0]:.2e})"); continue
        i = int(np.nonzero(ok)[0].max())
        if i + 1 < len(dts):  # interpolate log(err) vs log(dt) between i and i+1
            p = np.log(e[i + 1] / e[i]) / np.log(dts[i + 1] / dts[i])
            dt_eq = dts[i] * (base / e[i]) ** (1 / p)
        else:
            dt_eq = dts[i]
        order = np.log(e[3] / e[1]) / np.log(dts[3] / dts[1])
        print(f"  {'-'.join(sc):20s} dt {dt_eq:.3f}  speedup ~{dt_eq / 0.01 / cost[sc[0]]:.1f}x   (observed order 0.025->0.1: {order:.2f})")


if __name__ == "__main__":
    main()
