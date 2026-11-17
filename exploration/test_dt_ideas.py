#!/usr/bin/env python3
"""Test ideas for taking a larger dt_diffusion without losing accuracy (numpy re-implementation of BioFVM's equations).

Model (from config/PhysiCell_settings.xml): 63x63 voxels of 1 um, 5 substrates with the config's D / decay,
static cells (tumor, t_cell, macrophage) with the config's secretion / target / uptake rates and volumes.
BioFVM multiplies cell rates by c = V_cell / V_voxel.   Fields start at 0 (all the dynamics is the transient).

Schemes (diffusion x cell-source treatment x splitting):
  diffusion : 'LOD'  = BioFVM implicit LOD (decay split by 2), 'EXACT' = exact exponential (DCT) step
  source    : 'IMP'  = BioFVM implicit Euler p' = (p + dt c S T)/(1 + dt c (S+U)),
              'EXP'  = exact solution p' = T* + (p - T*) exp(-c (S+U) dt),  T* = S T / (S+U)
  splitting : 'LIE'  = diffusion(dt) then sources(dt)   (what the main loop does: simulate_diffusion_decay, then secretion)
              'STR'  = sources(dt/2), diffusion(dt), sources(dt/2)   (Strang)
Reference = EXACT + EXP + STR at dt = 0.001 (convergence checked against 0.002).

usage: python3 exploration/test_dt_ideas.py [--T 15] [--out exploration/dt_ideas_results.json]
"""
import argparse
import json
import xml.etree.ElementTree as ET
import numpy as np


def num(el, d=0.0):
    try:
        return float(el.text)
    except Exception:
        return d


def load_config(path):
    root = ET.parse(path).getroot()
    dx = num(root.find("domain/dx"), 1.0)
    dz = num(root.find("domain/dz"), 1.0)
    subs = []
    for v in root.findall("microenvironment_setup/variable"):
        pps = v.find("physical_parameter_set")
        subs.append((v.get("name"), num(pps.find("diffusion_coefficient")), num(pps.find("decay_rate"))))
    cells = {}
    for cd in root.findall(".//cell_definition"):
        vol = num(cd.find("phenotype/volume/total"), 1.0)
        S, T, U = {}, {}, {}
        for s in cd.findall("phenotype/secretion/substrate"):
            S[s.get("name")] = num(s.find("secretion_rate"))
            T[s.get("name")] = num(s.find("secretion_target"), 1.0)
            U[s.get("name")] = num(s.find("uptake_rate"))
        cells[cd.get("name")] = (vol, S, T, U)
    return dx, dz, subs, cells


class Model:
    def __init__(self, cfg, nx, ny, dx, dz, n_cells, seed=1, crowd=1):
        _, _, subs, cells = cfg
        self.nx, self.ny, self.dx = nx, ny, dx
        self.names = [s[0] for s in subs]
        self.D = np.array([s[1] for s in subs])
        self.lam = np.array([s[2] for s in subs])
        self.ns = len(subs)
        vvox = dx * dx * dz
        rng = np.random.default_rng(seed)
        self.layers = []  # each layer: (voxel idx array with unique voxels, c, S, T, U) arrays [ncell, ns]
        # choose voxels for each cell type; `crowd` cells stacked per chosen voxel (sequential layers)
        allv = rng.permutation(nx * ny)
        pos = 0
        per_layer = {}
        for ctype, n in n_cells.items():
            vol, S, T, U = cells[ctype]
            vs = allv[pos:pos + n]
            pos += n
            c = vol / vvox
            Sa = np.array([S.get(nm, 0.0) for nm in self.names])
            Ta = np.array([T.get(nm, 1.0) for nm in self.names])
            Ua = np.array([U.get(nm, 0.0) for nm in self.names])
            for layer in range(crowd):
                per_layer.setdefault(layer, []).append((vs, c, Sa, Ta, Ua))
        for layer, items in per_layer.items():
            v = np.concatenate([i[0] for i in items])
            c = np.concatenate([np.full(len(i[0]), i[1]) for i in items])
            S = np.concatenate([np.tile(i[2], (len(i[0]), 1)) for i in items])
            T = np.concatenate([np.tile(i[3], (len(i[0]), 1)) for i in items])
            U = np.concatenate([np.tile(i[4], (len(i[0]), 1)) for i in items])
            self.layers.append((v, c[:, None], S, T, U))
        self._cache = {}
        k = np.arange(nx)
        self.Cx = self._dct(nx)
        self.Cy = self._dct(ny)
        self.kx = (2 - 2 * np.cos(np.pi * np.arange(nx) / nx)) / dx**2
        self.ky = (2 - 2 * np.cos(np.pi * np.arange(ny) / ny)) / dx**2

    @staticmethod
    def _dct(n):
        k = np.arange(n)[:, None]
        i = np.arange(n)[None, :]
        C = np.sqrt(2.0 / n) * np.cos(np.pi * k * (i + 0.5) / n)
        C[0, :] = np.sqrt(1.0 / n)
        return C

    # ---------------- diffusion operators (cached per dt) ----------------------------------
    def diff_ops(self, kind, dt):
        key = (kind, dt)
        if key in self._cache:
            return self._cache[key]
        ops = []
        for s in range(self.ns):
            D, lam = self.D[s], self.lam[s]
            if kind == "LOD":
                if D == 0:
                    ops.append(("pt", 1.0 / (1.0 + lam * dt / 2) ** 2))
                else:
                    c1, c2 = D * dt / self.dx**2, lam * dt / 2
                    def mat(n):
                        M = np.diag(np.full(n, 1 + 2 * c1 + c2)) + np.diag(np.full(n - 1, -c1), 1) + np.diag(np.full(n - 1, -c1), -1)
                        M[0, 0] = M[-1, -1] = 1 + c1 + c2
                        return np.linalg.inv(M)
                    ops.append(("mat", mat(self.ny), mat(self.nx)))
            else:  # EXACT
                if D == 0:
                    ops.append(("pt", np.exp(-lam * dt)))
                else:
                    gx = (self.Cx.T * np.exp(-D * dt * self.kx)) @ self.Cx
                    gy = (self.Cy.T * (np.exp(-D * dt * self.ky) * np.exp(-lam * dt))) @ self.Cy
                    ops.append(("mat", gy, gx))
        self._cache[key] = ops
        return ops

    def diffuse(self, rho, kind, dt):
        ops = self.diff_ops(kind, dt)
        for s, op in enumerate(ops):
            if op[0] == "pt":
                rho[s] *= op[1]
            else:
                r = rho[s].reshape(self.ny, self.nx)
                rho[s] = (op[1] @ r @ op[2]).ravel()

    def sources(self, rho, kind, dt):
        for v, c, S, T, U in self.layers:
            k = c * (S + U)
            p = rho[:, v].T  # [ncell, ns]
            if kind == "IMP":
                new = (p + dt * c * S * T) / (1 + dt * k)
            else:
                tot = S + U
                Tstar = np.divide(S * T, tot, out=np.zeros_like(tot), where=tot > 0)
                new = Tstar + (p - Tstar) * np.exp(-k * dt)
                new = np.where(tot > 0, new, p)
            rho[:, v] = new.T

    def run(self, diff, src, split, dt, T):
        rho = np.zeros((self.ns, self.nx * self.ny))
        n = int(round(T / dt))
        for _ in range(n):
            if split == "STR":
                self.sources(rho, src, dt / 2)
                self.diffuse(rho, diff, dt)
                self.sources(rho, src, dt / 2)
            else:  # LIE: diffusion then sources (as in the main loop)
                self.diffuse(rho, diff, dt)
                self.sources(rho, src, dt)
        return rho


def errors(a, b):
    """per-substrate max rel error vs reference b (normalised by the reference's max)."""
    out = []
    for s in range(a.shape[0]):
        m = np.max(np.abs(b[s]))
        out.append(float(np.max(np.abs(a[s] - b[s])) / m) if m > 0 else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/PhysiCell_settings.xml")
    ap.add_argument("--T", type=float, default=15.0)
    ap.add_argument("--out", default="exploration/dt_ideas_results.json")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dx, dz = cfg[0], cfg[1]
    results = {"T": a.T}

    # ---------------- main comparison ------------------------------------------------------
    M = Model(cfg, 63, 63, dx, dz, {"tumor": 300, "t_cell": 100, "macrophage": 50})
    print("substrates:", M.names)
    print("effective cell rates (secretion+uptake)*V_cell/V_voxel:")
    for ct, (vol, S, T, U) in cfg[3].items():
        print(" ", ct, {k: round((S[k] + U[k]) * vol / (dx * dx * dz), 2) for k in S if S[k] + U[k] > 0})
    ref = M.run("EXACT", "EXP", "STR", 0.001, a.T)
    ref2 = M.run("EXACT", "EXP", "STR", 0.002, a.T)
    print("reference convergence (0.002 vs 0.001), max over substrates: %.2e" % max(errors(ref2, ref)))

    schemes = [("LOD", "IMP", "LIE"), ("LOD", "EXP", "LIE"), ("LOD", "IMP", "STR"), ("LOD", "EXP", "STR"),
               ("EXACT", "IMP", "LIE"), ("EXACT", "EXP", "LIE"), ("EXACT", "EXP", "STR")]
    dts = [0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0]
    tab = {}
    print("\nmax relative error (max over substrates) vs fine reference, T = %g min" % a.T)
    print("%-22s" % "scheme" + "".join("%9g" % d for d in dts))
    for sc in schemes:
        row = []
        for dt in dts:
            e = errors(M.run(*sc, dt, a.T), ref)
            row.append({"max": max(e), "per": e})
        tab["-".join(sc)] = row
        print("%-22s" % "-".join(sc) + "".join("%9.1e" % r["max"] for r in row))
    results["dts"] = dts
    results["schemes"] = tab
    results["substrates"] = M.names

    # equal-accuracy gain: largest dt with error <= baseline error at dt=0.01 (log-log interpolation)
    base = tab["LOD-IMP-LIE"][dts.index(0.01)]["max"]
    print("\nbaseline accuracy = error of the current setup (LOD-IMP-LIE at dt 0.01) = %.2e" % base)
    gains = {}
    for name, row in tab.items():
        e = np.array([r["max"] for r in row])
        d = np.array(dts)
        best = None
        for i in range(len(d) - 1):
            if e[i] <= base < e[i + 1] or (e[i] <= base and i == len(d) - 2 and e[i + 1] <= base):
                if e[i + 1] <= base:
                    best = d[-1]
                else:
                    t = (np.log(base) - np.log(e[i])) / (np.log(e[i + 1]) - np.log(e[i]))
                    best = float(np.exp(np.log(d[i]) + t * (np.log(d[i + 1]) - np.log(d[i]))))
        if best is None:
            best = d[0] if e[0] > base else d[-1]
        gains[name] = best
        print("  %-18s dt at equal accuracy = %.3f min  -> %.1fx fewer steps than 0.01" % (name, best, best / 0.01))
    results["equal_accuracy_dt"] = gains
    results["baseline_error"] = base

    # ---------------- cost model: wall time per simulated minute -------------------------------------------
    # per-step costs measured earlier in C++ (63x63, 5 substrates, 1 thread, ~450 agents):
    #   BioFVM LOD step ~55 us, dense DCT/exponential step ~280 us (BioFVM_diffusion_spectral.cpp), cell sources ~7 us per call.
    # These are MODELLED costs for the variants (only LOD+implicit+Lie exists in BioFVM today).
    t_diff = {"LOD": 55.0, "EXACT": 280.0}
    t_src = 7.0
    cost = {}
    for name, row in tab.items():
        d_, s_, sp_ = name.split("-")
        cost[name] = [(1.0 / dt) * (t_diff[d_] + (2 if sp_ == "STR" else 1) * t_src) / 1000.0 for dt in dts]  # ms per sim. minute
    results["cost_ms_per_min"] = cost
    base_cost = cost["LOD-IMP-LIE"][dts.index(0.01)]
    print("\nmodelled cost per simulated minute (ms); baseline LOD-IMP-LIE dt=0.01: %.2f ms" % base_cost)
    print("best choice with dt <= 0.1 (dt_mechanics cap) for a given error budget, speedup vs baseline:")
    best = {}
    for label, factor in (("same error as today", 1.0), ("2x today's error", 2.0), ("5x today's error", 5.0)):
        cand = []
        for name, row in tab.items():
            for i, dt in enumerate(dts):
                if dt <= 0.1 + 1e-12 and row[i]["max"] <= base * factor:
                    cand.append((cost[name][i], name, dt, row[i]["max"]))
        cand.sort()
        c = cand[0]
        best[label] = {"scheme": c[1], "dt": c[2], "error": c[3], "speedup": base_cost / c[0]}
        print("  %-20s -> %-16s dt=%-6g error %.1e  speedup %.1fx" % (label, c[1], c[2], c[3], base_cost / c[0]))
    results["best"] = best
    # ---------------- crowding: 3 cells stacked in each chosen voxel ---------------------------------
    Mc = Model(cfg, 63, 63, dx, dz, {"tumor": 150, "t_cell": 50, "macrophage": 25}, crowd=3)
    refc = Mc.run("EXACT", "EXP", "STR", 0.001, a.T)
    print("\ncrowding: 3 cells per voxel (sequential, as BioFVM does), max rel error")
    crowd = {}
    for sc in [("LOD", "IMP", "LIE"), ("LOD", "EXP", "STR"), ("EXACT", "EXP", "STR")]:
        row = [max(errors(Mc.run(*sc, dt, a.T), refc)) for dt in (0.01, 0.025, 0.05, 0.1)]
        crowd["-".join(sc)] = row
        print("  %-18s" % "-".join(sc) + "".join("%9.1e" % e for e in row), "  (dt 0.01, 0.025, 0.05, 0.1)")
    results["crowding"] = crowd

    # ---------------- freeze slow substrates: D=0.003 -> 0 -------------------------------------------
    print("\nfreeze near-static substrate: cytokine D=0.003 vs D=0 (same cells, exact scheme dt=0.05)")
    froz = {}
    for T in (15.0, 240.0):
        Mf = Model(cfg, 63, 63, dx, dz, {"tumor": 300, "t_cell": 100, "macrophage": 50})
        r1 = Mf.run("EXACT", "EXP", "STR", 0.05, T)
        Mf.D[Mf.names.index("cytokine")] = 0.0
        Mf._cache = {}
        r0 = Mf.run("EXACT", "EXP", "STR", 0.05, T)
        e = errors(r0, r1)[Mf.names.index("cytokine")]
        froz[str(T)] = e
        print("  T=%5g min: max rel error on cytokine = %.2e" % (T, e))
    results["freeze_cytokine"] = froz

    # ---------------- bigger voxels: 64x64 dx=1 vs 32x32 dx=2 ----------------------------------------------
    print("\nbigger voxels: fine 64x64 (dx=1) reference block-averaged vs coarse 32x32 (dx=2), exact scheme dt=0.05")
    fine = Model(cfg, 64, 64, 1.0, dz, {"tumor": 300, "t_cell": 100, "macrophage": 50})
    rf = fine.run("EXACT", "EXP", "STR", 0.05, a.T).reshape(fine.ns, 64, 64)
    rfa = rf.reshape(fine.ns, 32, 2, 32, 2).mean(axis=(2, 4)).reshape(fine.ns, -1)
    # same cells mapped to coarse voxels
    coarse = Model(cfg, 32, 32, 2.0, dz, {"tumor": 0, "t_cell": 0, "macrophage": 0})
    coarse.layers = []
    # rebuild the fine cell list in terms of coarse voxels (unique per layer)
    items = []
    for v, c, S, T_, U in fine.layers:
        cc = np.floor(v // 64 / 2).astype(int) * 32 + np.floor((v % 64) / 2).astype(int)
        items.append((cc, c * (1.0 / 4.0), S, T_, U))  # voxel volume 4 vs 1 -> c/4
    # make layers with unique voxels
    allv = np.concatenate([i[0] for i in items]); allc = np.concatenate([i[1] for i in items])
    allS = np.concatenate([i[2] for i in items]); allT = np.concatenate([i[3] for i in items]); allU = np.concatenate([i[4] for i in items])
    order = np.argsort(allv, kind="stable")
    allv, allc, allS, allT, allU = allv[order], allc[order], allS[order], allT[order], allU[order]
    rank = np.zeros(len(allv), dtype=int)
    for i in range(1, len(allv)):
        rank[i] = rank[i - 1] + 1 if allv[i] == allv[i - 1] else 0
    for r in range(rank.max() + 1):
        m = rank == r
        coarse.layers.append((allv[m], allc[m], allS[m], allT[m], allU[m]))
    rc = coarse.run("EXACT", "EXP", "STR", 0.05, a.T)
    bigv = errors(rc, rfa)
    print("  max rel error per substrate:", {n: round(e, 3) for n, e in zip(fine.names, bigv)})
    print("  effective cell rate factor c: fine %.2f  coarse %.2f (4x smaller) -> reaction dt limit 4x larger" % (3.0, 0.75))
    results["bigger_voxels"] = dict(zip(fine.names, bigv))

    json.dump(results, open(a.out, "w"), indent=1)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
