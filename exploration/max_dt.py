#!/usr/bin/env python3
"""Largest dt_diffusion a PhysiCell config can tolerate, from simple rules of thumb.

    dt_max = min( c_react / r_max ,  c_diff * dx^2 / D_max ,  dt_mechanics )

  r_max  fastest rate acting on any substrate (1/min):
           decay + max over cell types of (secretion_rate + uptake_rate) * V_cell / V_voxel
         BioFVM multiplies every cell's secretion/uptake by V_cell/V_voxel (set_internal_uptake_constants,
         BioFVM_basic_agent.cpp), so cells bigger than a voxel act 'harder' than the config rate says.
  D_max  largest diffusion coefficient among substrates that diffuse (D > 0)
  c_react = 0.1  (>= 10 steps within the fastest response)   -- rule of thumb
  c_diff  = 0.3  (conservative; BioFVM's implicit solver is stable at any dt, and
                  measured diffusion error was much smaller than this rule implies)

These are screening rules, not guarantees: confirm with a run at dt and dt/2 on a few seeds.
Rates that cell rules (cell_rules.csv) multiply at run time are NOT visible here:
use --rate-factor to account for them (e.g. 3 if a rule can triple a secretion rate).

usage: python3 exploration/max_dt.py [config.xml] [--rate-factor 1] [--c-react 0.1] [--c-diff 0.3]
"""
import argparse
import math
import xml.etree.ElementTree as ET


def num(el, default=0.0):
    try:
        return float(el.text)
    except (AttributeError, TypeError, ValueError):
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="config/PhysiCell_settings.xml")
    ap.add_argument("--c-react", type=float, default=0.1)
    ap.add_argument("--c-diff", type=float, default=0.3)
    ap.add_argument("--rate-factor", type=float, default=1.0,
                    help="multiplier for cell secretion/uptake rates (cell rules can raise them)")
    a = ap.parse_args()

    root = ET.parse(a.config).getroot()
    dx = num(root.find("domain/dx"), 1.0)
    dt_diff = num(root.find("overall/dt_diffusion"))
    dt_mech = num(root.find("overall/dt_mechanics"))
    dt_phen = num(root.find("overall/dt_phenotype"))
    dt_gym = num(root.find(".//dt_gym"), 0.0)

    dz = num(root.find("domain/dz"), 1.0)
    v_vox = dx * num(root.find("domain/dy"), dx) * dz
    subs = {}
    for v in root.findall("microenvironment_setup/variable"):
        name = v.get("name")
        pps = v.find("physical_parameter_set")
        subs[name] = {"D": num(pps.find("diffusion_coefficient")), "decay": num(pps.find("decay_rate")),
                      "cell": 0.0, "cell_src": ""}

    for cd in root.findall(".//cell_definition"):
        v_cell = num(cd.find("phenotype/volume/total"), v_vox)
        ratio = v_cell / v_vox
        for s in cd.findall("phenotype/secretion/substrate"):
            name = s.get("name")
            if name not in subs:
                continue
            r = (num(s.find("secretion_rate")) + num(s.find("uptake_rate"))) * a.rate_factor * ratio
            if r > subs[name]["cell"]:
                subs[name]["cell"] = r
                subs[name]["cell_src"] = cd.get("name")

    print(f"config: {a.config}")
    print(f"voxel volume = {v_vox:g} um^3 (cell rates are multiplied by V_cell/V_voxel)")
    print(f"dx = {dx} um, dt_diffusion = {dt_diff}, dt_mechanics = {dt_mech}, dt_phenotype = {dt_phen}, dt_gym = {dt_gym}")
    print(f"rules: dt <= {a.c_react}/r_max,  dt <= {a.c_diff}*dx^2/D,  dt <= dt_mechanics   (rate factor {a.rate_factor})\n")
    print(f"{'substrate':22s} {'D':>8s} {'decay':>7s} {'cell rate':>10s} {'r_max':>7s} | {'dt_react':>9s} {'dt_diff':>9s}")

    lim_react, lim_diff = math.inf, math.inf
    worst_r, worst_d = "", ""
    for name, s in subs.items():
        r = s["decay"] + s["cell"]
        t_r = a.c_react / r if r > 0 else math.inf
        t_d = a.c_diff * dx * dx / s["D"] if s["D"] > 0 else math.inf
        src = f" ({s['cell_src']})" if s["cell"] > 0 else ""
        print(f"{name:22s} {s['D']:8.4g} {s['decay']:7.4g} {s['cell']:10.4g} {r:7.4g} | {t_r:9.4g} {t_d:9.4g}{src}")
        if t_r < lim_react:
            lim_react, worst_r = t_r, name
        if t_d < lim_diff:
            lim_diff, worst_d = t_d, name

    dt_max = min(lim_react, lim_diff, dt_mech if dt_mech > 0 else math.inf)

    # suggest the largest dt = dt_mechanics / k (k integer) that is <= dt_max and divides dt_phenotype and dt_gym
    def divides(x, y):
        return y <= 0 or abs(y / x - round(y / x)) < 1e-9

    suggestion = None
    for k in range(1, 2001):
        c = dt_mech / k
        if c <= dt_max * (1 + 1e-9) and divides(c, dt_phen) and divides(c, dt_gym):
            suggestion = c
            break

    print()
    print(f"limit from reactions : {lim_react:.4g} min  (fastest substrate: {worst_r})")
    print(f"limit from diffusion : {lim_diff:.4g} min  (largest D: {worst_d})")
    print(f"limit from mechanics : {dt_mech:.4g} min  (dt_diffusion <= dt_mechanics in the main loop)")
    print(f"=> dt_max = {dt_max:.4g} min")
    if suggestion:
        print(f"suggested dt_diffusion (dt_mechanics/k, divides dt_phenotype and dt_gym): {suggestion:.4g} min")
        if dt_diff > 0:
            print(f"   vs current {dt_diff:g}: ~{suggestion / dt_diff:.1f}x fewer diffusion/secretion steps"
                  f" (overall gain depends on the diffusion share of step time; profile first)")
    else:
        print("no dt_mechanics/k candidate satisfies the limits and divisibility; lower dt_mechanics or relax the rules")
    print("\nrule of thumb only: confirm with the same seeds at dt and dt/2 and compare the metrics you care about.")


if __name__ == "__main__":
    main()
