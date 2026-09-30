"""C13 step 4: does the one-sided wall influx reward a tumour near the wall and not one far from it?

Drives the compiled bridge (extending.physicell) directly, one process per episode, with
drug_1_influx = 1 so physicellmodule.cpp routes drug_1_dose to set_wall_influx (x_min
wall, Dirichlet) instead of the disc. drug_1 diffusion is raised from 0 to 30.

Design: one network_field IC per seed, run as generated and mirrored in x (x -> 63 - x).
The mirror keeps every cell, shape and neighbour relation, and only moves the population
relative to the wall, so any near/far difference is the geometry and not the IC.
Each placement runs untreated (dose 0) and at a constant wall value. The pass criterion
is that the treatment effect (untreated - treated tumour count) is larger when the
tumour sits near the wall.

Also records, from the first treated episode, the drug_1 profile along x after one and
after all steps, and checks that dose 0 leaves no Dirichlet sink (drug stays 0).

Run from anywhere with ~/Documents/Git/PhysiCell/.venv/bin/python.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENVS = os.path.join(ROOT, "custom_modules/physigym/physigym/envs")
sys.path[:0] = [ENVS]
from init_conds import generate_initial_condition  # noqa: E402

BASE_XML = os.path.join(ROOT, "config/PhysiCell_settings.xml")
L = 63.0
DT_GYM = 15.0


def make_ic(path, seed, threshold):
    params = {ct: {"correlation_length": 45, "threshold": threshold, "number_cells": n}
              for ct, n in (("tumor", 128), ("macrophage", 32), ("t_cell", 32))}
    generate_initial_condition(path, ["network_field"], 0, L, 0, L, params,
                               seed=seed, matched=True)
    return pd.read_csv(path)


def build_xml(dst, folder, ic_csv, seed, max_time, D, influx):
    tree = etree.parse(BASE_XML)
    r = tree.getroot()
    put = lambda xp, v: setattr(r.xpath(xp)[0], "text", str(v))
    put("//overall/max_time", float(max_time))
    put("//save/folder", folder)
    put("//save/full_data/enable", "false")
    put("//save/SVG/enable", "false")
    put("//random_seed", int(seed))
    put("//user_parameters/number_of_cells", 0)
    put("//initial_conditions/cell_positions/folder", os.path.dirname(ic_csv))
    put("//initial_conditions/cell_positions/filename", os.path.basename(ic_csv))
    v = r.xpath("//microenvironment_setup/variable[@name='drug_1']")[0]
    v.xpath("./physical_parameter_set/diffusion_coefficient")[0].text = repr(float(D))
    up = r.xpath("//user_parameters")[0]
    if not up.xpath("./drug_1_influx"):
        e = etree.SubElement(up, "drug_1_influx", type="double", units="", description="C13")
        e.text = "0"
    up.xpath("./drug_1_influx")[0].text = "1" if influx else "0"
    tree.write(dst, pretty_print=True)


def drug_profile(physicell):
    a = np.array(physicell.get_microenv("drug_1"))
    x, c = a[:, 0], a[:, 3]
    xs = np.unique(x)
    return xs, np.array([c[x == xi].mean() for xi in xs])


def episode(task):
    os.chdir(ROOT)  # ./config rules are relative: wrong cwd loads zero rules silently
    from extending import physicell
    tag, out = task["tag"], task["out"]
    folder = os.path.join(out, tag)
    os.makedirs(folder, exist_ok=True)
    xml = os.path.join(folder, "settings.xml")
    build_xml(xml, folder, task["ic"], task["seed"], task["steps"] * DT_GYM, task["D"], True)
    physicell.start(xml, False)
    counts, prof1, drug_mass = [], None, []
    for s in range(task["steps"]):
        physicell.set_parameter("drug_1_dose", float(task["dose"]))
        physicell.step()
        cells = physicell.get_cell()
        counts.append(sum(1 for c in cells if c[5] == "tumor" and c[4] < 0.5))
        xs, p = drug_profile(physicell)
        drug_mass.append(float(p.mean()))
        if s == 0:
            prof1 = p.tolist()
    physicell.stop()
    res = dict(task, counts=counts, drug_mean=drug_mass, prof_first=prof1,
               prof_last=p.tolist(), xs=xs.tolist())
    with open(os.path.join(folder, "result.json"), "w") as f:
        json.dump(res, f)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--dose", type=float, default=1.0)
    ap.add_argument("--D", type=float, default=30.0)
    ap.add_argument("--steps", type=int, default=192)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="/tmp/influx_check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tasks = []
    for seed in a.seeds:
        ic = os.path.join(a.out, f"ic_s{seed}.csv")
        df = make_ic(ic, seed, a.threshold)
        cx = df.loc[df["type"] == "tumor", "x"].mean()
        # "near" is whichever of the IC and its mirror has the tumour closer to x_min
        mir = df.copy()
        mir["x"] = L - mir["x"]
        near, far = (df, mir) if cx <= L / 2 else (mir, df)
        for name, d in (("near", near), ("far", far)):
            p = os.path.join(a.out, f"ic_s{seed}_{name}.csv")
            d.to_csv(p, index=False)
            tx = float(d.loc[d["type"] == "tumor", "x"].mean())
            for dose in (0.0, a.dose):
                tasks.append(dict(tag=f"s{seed}_{name}_d{dose}", ic=p, seed=seed,
                                  place=name, tumour_cx=tx, dose=dose, D=a.D,
                                  steps=a.steps, out=a.out))
    # One episode per process: a second physicell.start(xml, False) in a process that
    # already ran one re-initialises global state and kills the worker silently.
    todo = [t for t in tasks
            if not os.path.exists(os.path.join(a.out, t["tag"], "result.json"))]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        pool.map(episode, todo, chunksize=1)
    res = []
    for t in tasks:
        with open(os.path.join(a.out, t["tag"], "result.json")) as f:
            res.append(json.load(f))

    rows = [dict(seed=r["seed"], place=r["place"], cx=r["tumour_cx"], dose=r["dose"],
                 final=r["counts"][-1], auc=float(np.mean(r["counts"])),
                 drug_mean=float(np.mean(r["drug_mean"]))) for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    print(df.to_string(index=False))
    piv = df.pivot_table(index=["seed", "place"], columns="dose", values=["final", "auc"])
    eff = pd.DataFrame({
        "effect_final": piv["final"][0.0] - piv["final"][a.dose],
        "effect_auc": piv["auc"][0.0] - piv["auc"][a.dose],
    })
    print(eff.to_string())
    print(eff.groupby(level="place").mean().to_string())
    untreated = df[df.dose == 0.0]
    print("untreated drug mean (must be 0, no sink):", untreated.drug_mean.abs().max())
    r0 = next(r for r in res if r["dose"] > 0)
    xs, pf, pl = map(np.array, (r0["xs"], r0["prof_first"], r0["prof_last"]))
    print("profile after 1 step, x=0.5,5.5,10.5,..:", np.round(pf[::5], 3).tolist())
    print("profile at end:", np.round(pl[::5], 3).tolist())
    for thr in (0.5, 0.25):
        above = xs[pl >= thr]
        print(f"band edge (drug >= {thr}) at end: x <= {above.max() if len(above) else 0}")


if __name__ == "__main__":
    main()
