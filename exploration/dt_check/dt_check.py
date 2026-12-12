"""Which dt_diffusion can a PhysiCell project use?  Steps 1-3 of the algorithm of the dt_solver report (section G).

    python dt_check.py PROJECT_DIR --harness BUILD/dt_check_harness [options]

PROJECT_DIR holds config/PhysiCell_settings.xml (or --config); the harness is built by build.sh.

Step 1, admissibility (XML only): dt <= dt_mechanics, and dt divides dt_mechanics, dt_phenotype, the
    enabled save intervals and the user parameter dt_gym (PhysiGym) if present. CN-ADI: 2D only, and
    r = D dt / dx^2 <= 1 for every substrate (positivity, report Proposition "safe" (iii)).
Step 2, indicators (XML + rules, no run): r and lambda*dt per substrate; k*dt per cell type, with
    k = nu (S + U), nu = V_cell / V_voxel, S and U the largest rates the XML and the rules allow.
Step 3, strict field test (runs the harness): static cells, T minutes, field error
    e = max_s max_x |rho_s - rho_ref_s| / max_x |rho_ref_s|  (report Definition "field error")
    against a reference made by Richardson extrapolation of LOD + exp_strang at h and 2h.
    A (scheme, dt) passes if it is admissible, has no negative density, and
        e(scheme, dt) <= max(e(default scheme, project dt), floor),
    i.e. it is at least as accurate as the setting the project already uses.
    A dt that fails step 3 is not refused: it needs step 4, a paired-seed equivalence test on the
    observables of interest (exploration/dt_seeds), and its validity is then limited to that model.

Cells for step 3:
  --cells worst (default): positions from the enabled cell_positions CSV, else uniform at random with
      --counts / number_of_* user parameters / --n-per-type; rates = largest of the XML value and the
      saturation values of the rules (worst case for the cell step).
  --cells snapshot:OUTPUT.xml: positions, volumes, rates and field of a saved PhysiCell output (the rates
      set by custom C++ code are then included).
  --snapshot-run T: run the project (PROG file or --prog) to T minutes first and use its final output.

Output: WORK/dt_check.json and a text table on stdout.  Timings are those of the harness runs (diffusion and
cell sources only): they bound the gain from above, since mechanics and phenotype do not change with dt.
"""
import argparse, csv, json, math, os, re, shutil, subprocess, sys, time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SCHEMES = {
    "default":    {},                                                   # Lie, implicit cell step, LOD
    "exp_strang": {"BIOFVM_CELL_STEP": "exp_strang"},                   # Strang, exact cell step, LOD
    "cn_adi":     {"BIOFVM_CELL_STEP": "exp_strang", "BIOFVM_SOLVER": "cn_adi"},
}
TOL = 1e-9


def fnum(node, path, default=None):
    n = node.find(path)
    if n is None or n.text is None or not n.text.strip():
        return default
    return float(n.text)


def divides(dt, x):
    q = x / dt
    return abs(q - round(q)) < 1e-6 * max(1.0, q)


# ---------------------------------------------------------------- XML model
def read_model(cfg, project):
    root = ET.parse(cfg).getroot()
    dom = root.find("domain")
    g = {k: fnum(dom, k) for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max", "dx", "dy", "dz")}
    two_d = dom.find("use_2D").text.strip().lower() == "true"
    if two_d:
        g["z_min"], g["z_max"] = -0.5 * g["dz"], 0.5 * g["dz"]
    ov = root.find("overall")
    times = {"dt_diffusion": fnum(ov, "dt_diffusion"), "dt_mechanics": fnum(ov, "dt_mechanics"),
             "dt_phenotype": fnum(ov, "dt_phenotype")}
    intervals = {}
    for name in ("full_data", "SVG"):
        n = root.find(f"save/{name}")
        if n is not None and (n.findtext("enable") or "").strip().lower() == "true":
            intervals[f"{name} interval"] = fnum(n, "interval")
    up = root.find("user_parameters")
    if up is not None and up.find("dt_gym") is not None:
        intervals["dt_gym"] = fnum(up, "dt_gym")
    subs = []
    for v in root.findall("microenvironment_setup/variable"):
        pd = v.find("physical_parameter_set")
        dc = v.find("Dirichlet_boundary_condition")
        dir_on = dc is not None and (dc.get("enabled", "false").lower() == "true")
        faces = [b for b in v.findall("Dirichlet_options/boundary_value") if b.get("enabled", "false").lower() == "true"]
        subs.append({"name": v.get("name"), "D": fnum(pd, "diffusion_coefficient", 0.0),
                     "decay": fnum(pd, "decay_rate", 0.0), "dirichlet": bool(dir_on or faces)})
    names = [s["name"] for s in subs]
    types = []
    for cd in root.findall("cell_definitions/cell_definition"):
        t = {"name": cd.get("name"), "ID": int(cd.get("ID")), "volume": fnum(cd, "phenotype/volume/total", 2494.0)}
        for key in ("secretion", "uptake", "saturation", "export"):
            t[key] = [0.0] * len(names)
        for s in cd.findall("phenotype/secretion/substrate"):
            if s.get("name") not in names:
                continue
            i = names.index(s.get("name"))
            t["secretion"][i] = fnum(s, "secretion_rate", 0.0)
            t["saturation"][i] = fnum(s, "secretion_target", 0.0)
            t["uptake"][i] = fnum(s, "uptake_rate", 0.0)
            t["export"][i] = fnum(s, "net_export_rate", 0.0)
        types.append(t)
    # PhysiCell copies the parent's phenotype for cell definitions that inherit: ignore (rare in samples)
    rules, rules_file = [], None
    for rs in root.findall("cell_rules/rulesets/ruleset"):
        if rs.get("enabled", "false").lower() != "true":
            continue
        rules_file = project / rs.findtext("folder").strip() / rs.findtext("filename").strip()
        if rules_file.exists():
            for row in csv.reader(open(rules_file)):
                row = [c.strip() for c in row]
                if len(row) < 5 or row[0].startswith("//") or row[0].startswith("#"):
                    continue
                vals = [row[4]] if len(row) == 8 else row[4:6]     # v3: saturation; v2: base, max
                try:
                    rules.append({"type": row[0], "behavior": row[3], "values": [float(x) for x in vals]})
                except ValueError:
                    pass                                             # header line
    for r in rules:
        for t in types:
            if t["name"] != r["type"]:
                continue
            for i, n in enumerate(names):
                for key, word in (("secretion", "secretion"), ("uptake", "uptake"), ("export", "export")):
                    if r["behavior"] == f"{n} {word}":
                        t[key][i] = max([t[key][i]] + r["values"])
    cells_csv = None
    cp = root.find("initial_conditions/cell_positions")
    if cp is not None and cp.get("enabled", "false").lower() == "true":
        p = project / cp.findtext("folder").strip() / cp.findtext("filename").strip()
        cells_csv = p if p.exists() else None
    user = {}
    if up is not None:
        for n in up:
            try:
                user[n.tag] = float(n.text)
            except (TypeError, ValueError):
                pass
    return {"root": root, "grid": g, "two_d": two_d, "times": times, "intervals": intervals, "subs": subs,
            "types": types, "rules_file": str(rules_file) if rules_file else None, "n_rules": len(rules),
            "cells_csv": cells_csv, "user": user}


# ---------------------------------------------------------------- steps 1 and 2
def step1(m, dt, scheme):
    t = m["times"]
    why = []
    if dt > t["dt_mechanics"] + TOL:
        why.append(f"dt > dt_mechanics ({t['dt_mechanics']})")
    for k, x in [("dt_mechanics", t["dt_mechanics"]), ("dt_phenotype", t["dt_phenotype"])] + list(m["intervals"].items()):
        if x and not divides(dt, x):
            why.append(f"does not divide {k} ({x})")
    if scheme == "cn_adi":
        if not m["two_d"]:
            why.append("CN-ADI is 2D only")
        rmax = max(s["D"] * dt / m["grid"]["dx"] ** 2 for s in m["subs"])
        if rmax > 1 + TOL:
            why.append(f"CN-ADI positivity needs r <= 1 (r = {rmax:.3g})")
    return why


def step2(m, dt):
    g = m["grid"]
    v_vox = g["dx"] * g["dy"] * (g["dz"] if not m["two_d"] else g["z_max"] - g["z_min"])
    subs = [{"name": s["name"], "r": s["D"] * dt / g["dx"] ** 2, "lambda_dt": s["decay"] * dt} for s in m["subs"]]
    cells = []
    for t in m["types"]:
        nu = t["volume"] / v_vox
        k = max([nu * (a + b) for a, b in zip(t["secretion"], t["uptake"])] + [0.0])
        cells.append({"name": t["name"], "nu": nu, "k": k, "k_dt": k * dt})
    return subs, cells


# ---------------------------------------------------------------- cells for step 3
def worst_cells(m, counts, n_default, seed):
    g, names = m["grid"], [s["name"] for s in m["subs"]]
    by_name = {t["name"]: t for t in m["types"]}
    by_id = {str(t["ID"]): t for t in m["types"]}
    rng = np.random.default_rng(seed)
    placed, source = [], None
    if counts:
        source = "--counts"
        for name, n in counts.items():
            for _ in range(n):
                placed.append((by_name[name], rng.uniform(g["x_min"], g["x_max"]), rng.uniform(g["y_min"], g["y_max"]),
                               0.0 if m["two_d"] else rng.uniform(g["z_min"], g["z_max"])))
    elif m["cells_csv"] is not None:
        source = str(m["cells_csv"])
        rows = list(csv.reader(open(m["cells_csv"])))
        start = 1 if rows and not re.match(r"^-?[0-9.]", rows[0][0]) else 0
        for r in rows[start:]:
            t = by_name.get(r[3].strip()) or by_id.get(r[3].strip())
            if t is not None:
                placed.append((t, float(r[0]), float(r[1]), float(r[2])))
    else:
        for t in m["types"]:
            n = m["user"].get("number_of_" + t["name"].replace(" ", "_"))
            if n is None and m["user"].get("number_of_cells", 0) > 0:
                n = m["user"]["number_of_cells"]
            n = int(n) if n else n_default
            source = source or "number_of_* user parameters, else --n-per-type"
            for _ in range(n):
                placed.append((t, rng.uniform(g["x_min"], g["x_max"]), rng.uniform(g["y_min"], g["y_max"]),
                               0.0 if m["two_d"] else rng.uniform(g["z_min"], g["z_max"])))
    rows = []
    for t, x, y, z in placed:
        rows.append([x, y, z, t["volume"]] + t["secretion"] + t["uptake"] + t["saturation"] + t["export"])
    return np.array(rows).reshape(-1, 4 + 4 * len(names)), None, source


def snapshot_cells(xml_path, ns):
    import scipy.io as sio
    xml_path = Path(xml_path)
    r = ET.parse(xml_path).getroot()
    base = xml_path.parent
    mfile = next(n.text.strip() for n in r.iter("filename") if n.text and n.text.strip().endswith("_microenvironment0.mat"))
    me = sio.loadmat(base / mfile)["multiscale_microenvironment"]
    field = me[4:4 + ns, :].T.copy()                        # voxels x substrates
    labels = {}
    for lab in r.iter("label"):
        labels[lab.text.strip()] = (int(lab.get("index")), int(lab.get("size")))
    cm = None
    for n in r.iter("filename"):
        if n.text and n.text.strip().endswith("_cells.mat"):
            cm = sio.loadmat(base / n.text.strip())["cells"]
    cols = lambda k: cm[labels[k][0]:labels[k][0] + labels[k][1], :]
    data = np.vstack([cols("position"), cols("total_volume"), cols("secretion_rates"), cols("uptake_rates"),
                      cols("saturation_densities"), cols("net_export_rates")]).T
    return data, field, str(xml_path)


def run_snapshot(project, cfg, prog, T, work, threads):
    x = cfg.read_text()
    out = work / "snapshot_run"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    x = re.sub(r"(<max_time[^>]*>)[^<]*(</max_time>)", rf"\g<1>{T}\2", x, count=1)
    x = re.sub(r"(<omp_num_threads>)[^<]*(</omp_num_threads>)", rf"\g<1>{threads}\2", x, count=1)

    def save(mm):
        s = mm.group(0)
        s = re.sub(r"(<folder>)[^<]*", rf"\g<1>{out}", s, count=1)
        s = re.sub(r"(<full_data>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{T}\g<2>true", s, count=1)
        s = re.sub(r"(<SVG>\s*<interval[^>]*>)[^<]*(</interval>\s*<enable>)[^<]*", rf"\g<1>{T}\g<2>false", s, count=1)
        return s
    x = re.sub(r"<save>.*?</save>", save, x, count=1, flags=re.S)
    c = work / "snapshot_run.xml"
    c.write_text(x)
    t_start = time.time()
    r = subprocess.run([str(prog), str(c)], cwd=project, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       env=dict(os.environ, OMP_NUM_THREADS=str(threads)), timeout=7200)
    if r.returncode != 0:
        sys.exit(f"snapshot run failed: {r.stderr.decode()[-500:]}")
    # some projects ignore <save><folder> (episode writes output/episodeN in its main.cpp): search there too
    finals = [f for d in (out, project / "output") if d.exists() for f in d.rglob("final.xml") if f.stat().st_mtime >= t_start]
    finals.sort(key=lambda f: f.stat().st_mtime)
    if not finals:
        sys.exit(f"snapshot run wrote no final.xml under {out}")
    return finals[-1]


# ---------------------------------------------------------------- step 3
def harness_config(cfg, work):
    x = cfg.read_text()
    x = re.sub(r"<save>.*?</save>",
               lambda mm: re.sub(r"(<folder>)[^<]*", rf"\g<1>{work / 'harness_out'}", mm.group(0), count=1),
               x, count=1, flags=re.S)
    c = work / "harness.xml"
    c.write_text(x)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--harness", required=True)
    ap.add_argument("--config", default="config/PhysiCell_settings.xml")
    ap.add_argument("--cells", default="worst")
    ap.add_argument("--snapshot-run", type=float)
    ap.add_argument("--prog")
    ap.add_argument("--counts", help="type=n,type=n (worst-case cells)")
    ap.add_argument("--n-per-type", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--T", type=float, default=15.0, help="minutes of the field test (default 15)")
    ap.add_argument("--dts", type=float, nargs="+", default=[0.01, 0.02, 0.025, 0.05, 0.1])
    ap.add_argument("--schemes", nargs="+", default=list(SCHEMES))
    ap.add_argument("--ref-dt", type=float, default=0.001)
    ap.add_argument("--floor", type=float, default=1e-4, help="smallest error threshold (default 0.01 %%)")
    ap.add_argument("--cpus", default="12-19", help="cores for the harness runs, one run per core")
    ap.add_argument("--work", required=False)
    a = ap.parse_args()

    project = Path(a.project).resolve()
    cfg = (project / a.config).resolve()
    work = Path(a.work or project / "dt_check").resolve()
    work.mkdir(parents=True, exist_ok=True)
    m = read_model(cfg, project)
    names = [s["name"] for s in m["subs"]]
    ns = len(names)
    dt0 = m["times"]["dt_diffusion"]
    dts = sorted(set([dt0] + a.dts))

    # ---- steps 1 and 2
    adm = {(sc, dt): step1(m, dt, sc) for sc in a.schemes for dt in dts}
    ind = {dt: step2(m, dt) for dt in dts}

    # ---- cells
    if a.snapshot_run:
        prog = Path(a.prog) if a.prog else project / (project / "PROG").read_text().strip()
        a.cells = "snapshot:" + str(run_snapshot(project, cfg, prog.resolve(), a.snapshot_run, work, 1))
    if a.cells.startswith("snapshot:"):
        cells, field, source = snapshot_cells(a.cells.split(":", 1)[1], ns)
    else:
        counts = dict((kv.split("=")[0], int(kv.split("=")[1])) for kv in a.counts.split(",")) if a.counts else None
        cells, field, source = worst_cells(m, counts, a.n_per_type, a.seed)
    spec = work / "spec.bin"
    head = [ns, len(cells), 0.0 if field is None else 1.0]
    np.concatenate([np.array(head, float), cells.ravel(), np.array([]) if field is None else field.ravel()]).astype("<f8").tofile(spec)
    hcfg = harness_config(cfg, work)

    # ---- step 3 runs
    jobs = [("ref", a.ref_dt), ("ref", 2 * a.ref_dt)]
    jobs += [(sc, dt) for sc in a.schemes for dt in dts if not adm[(sc, dt)] or (sc == "default" and dt == dt0)]
    cpus = []
    for part in a.cpus.split(","):
        lo, _, hi = part.partition("-")
        cpus += list(range(int(lo), int(hi or lo) + 1))
    free = list(cpus)

    def run(job):
        sc, dt = job
        cpu = free.pop()
        try:
            env = {k: v for k, v in os.environ.items() if not k.startswith(("BIOFVM_", "PHYSICELL_"))}
            env.update(SCHEMES["exp_strang" if sc == "ref" else sc], OMP_NUM_THREADS="1")
            out = work / f"field_{sc}_{dt:g}.bin"
            r = subprocess.run(["taskset", "-c", str(cpu), str(Path(a.harness).resolve()), str(hcfg), str(spec),
                                repr(dt), repr(a.T), str(out)], cwd=project, env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=7200)
            if r.returncode != 0:
                raise RuntimeError(f"{sc} {dt}: {r.stderr.decode()[-400:]}")
            v = np.fromfile(out, "<f8")
            out.unlink()
            return job, v[:-1].reshape(-1, ns), float(v[-1])
        finally:
            free.append(cpu)

    t0 = time.time()
    with ThreadPoolExecutor(len(cpus)) as ex:
        res = {job: (f, s) for job, f, s in ex.map(run, jobs)}
    f1, f2 = res[("ref", a.ref_dt)][0], res[("ref", 2 * a.ref_dt)][0]
    ref = 2 * f1 - f2                                       # Richardson: first-order error removed
    scale = np.abs(ref).max(axis=0)
    live = scale > 1e-30

    def err(f):
        es = np.where(live, np.abs(f - ref).max(axis=0) / np.where(live, scale, 1), 0.0)
        return float(es.max()), {n: float(e) for n, e, l in zip(names, es, live) if l}
    ref_err = err(f1)[0]                                    # error of the run at h itself (upper bound of ref's)

    e_base, _ = err(res[("default", dt0)][0])
    thr = max(e_base, a.floor)
    t_base = res[("default", dt0)][1]
    rows = []
    for sc in a.schemes:
        for dt in dts:
            row = {"scheme": sc, "dt": dt, "step1": adm[(sc, dt)]}
            if (sc, dt) in res:
                f, secs = res[(sc, dt)]
                e, es = err(f)
                neg = float(min(0.0, (f / np.where(live, scale, 1)).min()))
                row.update(e=e, e_by_substrate=es, min_rel=neg, seconds=secs, speed=t_base / secs if secs > 0 else None,
                           step3=(e <= thr * (1 + 1e-9)) and neg > -1e-9)
            else:
                row.update(step3=False)
            rows.append(row)
    best = {}
    for sc in a.schemes:
        ok = [r["dt"] for r in rows if r["scheme"] == sc and not r["step1"] and r["step3"]]
        best[sc] = max(ok) if ok else None

    out = {"project": str(project), "config": str(cfg), "cells": source, "n_cells": int(len(cells)), "T": a.T,
           "two_d": m["two_d"], "dt_project": dt0, "times": m["times"], "intervals": m["intervals"],
           "rules_file": m["rules_file"], "n_rules": m["n_rules"],
           "substrates": m["subs"], "types": [{k: t[k] for k in ("name", "volume", "secretion", "uptake", "export")} for t in m["types"]],
           "indicators": {repr(dt): {"substrates": ind[dt][0], "cells": ind[dt][1]} for dt in dts},
           "reference": {"ref_dt": a.ref_dt, "richardson": True, "error_of_h_run": ref_err},
           "threshold": thr, "e_project": e_base, "rows": rows, "largest_dt": best, "wall_s": time.time() - t0}
    (work / "dt_check.json").write_text(json.dumps(out, indent=1))

    # ---- report
    print(f"{project.name}: {'2D' if m['two_d'] else '3D'}, {len(cells)} cells ({source}), T = {a.T} min, "
          f"project dt = {dt0}, rules: {m['n_rules']}")
    print(f"step 2 at dt = 0.1: r max = {max(s['r'] for s in ind[max(dts)][0]):.3g}, "
          f"k*dt max = {max([c['k_dt'] for c in ind[max(dts)][1]] + [0]):.3g}")
    print(f"reference error (run at h = {a.ref_dt}) = {100 * ref_err:.3g} %, threshold = {100 * thr:.3g} %")
    if ref_err > 0.3 * thr:
        print("WARNING: the reference is not accurate enough for this threshold: lower --ref-dt")
    print(f"{'scheme':<11}{'dt':>7}  {'step 1':<34}{'e %':>9}{'min':>9}{'speed':>7}  step 3")
    for r in rows:
        s1 = "ok" if not r["step1"] else r["step1"][0][:33]
        if "e" in r:
            print(f"{r['scheme']:<11}{r['dt']:>7g}  {s1:<34}{100 * r['e']:>9.3g}{r['min_rel']:>9.2g}"
                  f"{r['speed']:>7.2f}  {'pass' if r['step3'] else 'FAIL -> step 4'}")
        else:
            print(f"{r['scheme']:<11}{r['dt']:>7g}  {s1:<34}{'':>9}{'':>9}{'':>7}  -")
    for sc, dt in best.items():
        print(f"largest dt passing steps 1-3 with {sc}: {dt}")


if __name__ == "__main__":
    main()
