import json, subprocess, shutil, os
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(here, "..", "dt_ideas_results.json")))
t = open(os.path.join(here, "template.tex")).read()

def coords(xs, ys):
    return " ".join(f"({x:.6g},{y:.6g})" for x, y in zip(xs, ys))

# fig1: analytic reaction error at t=1/rate
x = np.logspace(-3, np.log10(5), 70)
err = lambda x: abs((1 / (1 + x)) ** (1 / x) - np.exp(-1)) / np.exp(-1) * 100
t = t.replace("@@FIG1@@", coords(x, [err(v) for v in x]))
for tok, dt in (("@@FIG1_P1@@", 0.01), ("@@FIG1_P2@@", 0.025), ("@@FIG1_P3@@", 0.1)):
    xv = 3.1 * dt
    t = t.replace(tok, f"({xv:.5g},{err(xv):.5g})")

# fig2: diffusion
a = np.logspace(-2.5, 1.5, 70)
for tok, wl in (("@@FIG2A@@", 3), ("@@FIG2B@@", 8), ("@@FIG2C@@", 30)):
    kap = 2 - 2 * np.cos(2 * np.pi / wl)
    e = np.abs((1 / (1 + a * kap)) / np.exp(-a * kap) - 1) * 100
    t = t.replace(tok, coords(a, e))

dts = R["dts"]
sch = R["schemes"]
for key in ("LOD-IMP-LIE", "LOD-EXP-STR", "EXACT-EXP-STR", "LOD-EXP-LIE", "LOD-IMP-STR"):
    t = t.replace("@@P_" + key.replace("-", "_") + "@@", coords(dts, [r["max"] for r in sch[key]]))
t = t.replace("@@BASE@@", f"{R['baseline_error']:.4g}")

def pct(v):
    p = v * 100
    return f"{p:.3f}" if p < 0.1 else (f"{p:.2f}" if p < 1 else f"{p:.1f}")

cols = [0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0]
names = [("LOD-IMP-LIE", "LOD--IMP--LIE (today)"), ("LOD-EXP-LIE", "LOD--EXP--LIE"), ("LOD-IMP-STR", "LOD--IMP--STR"),
         ("LOD-EXP-STR", "LOD--EXP--STR"), ("EXACT-IMP-LIE", "EXACT--IMP--LIE"), ("EXACT-EXP-LIE", "EXACT--EXP--LIE"),
         ("EXACT-EXP-STR", "EXACT--EXP--STR")]
rows = []
for key, lab in names:
    cells = " & ".join(pct(sch[key][dts.index(c)]["max"]) for c in cols)
    rows.append(f"{lab} & {cells} \\\\")
t = t.replace("@@ERRTABLE@@", "\n".join(rows))
t = t.replace("\\textbackslash\\ dt (min)", "\\textbackslash\\ dt (min); error in \\%")

best = R["best"]
rows = []
for lab in ("same error as today", "2x today's error", "5x today's error"):
    b = best[lab]
    lab_tex = lab.replace("2x", "2$\\times$").replace("5x", "5$\\times$")
    rows.append(f"{lab_tex} & {b['scheme'].replace('-', '--')} & {b['dt']:g} & {b['error']*100:.2f}\\,\\% & {b['speedup']:.1f}$\\times$ \\\\")
t = t.replace("@@BESTTABLE@@", "\n".join(rows))

out = os.path.join(here, "timestep_speed_limits.tex")
open(out, "w").write(t)
for _ in range(2):
    p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "timestep_speed_limits.tex"], cwd=here, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-3500:])
        raise SystemExit("latex failed")
shutil.copy(os.path.join(here, "timestep_speed_limits.pdf"), os.path.join(here, "..", "timestep_speed_limits.pdf"))
for ext in ("aux", "log", "out"):
    try: os.remove(os.path.join(here, "timestep_speed_limits." + ext))
    except FileNotFoundError: pass
print("ok")
