"""score finished run dirs (first and last output): python score_dirs.py OUTROOT > csv ; a dir is complete if its last output has T=max_time."""
import sys, glob, os, numpy as np, pcdl
def score(xml):
    df = pcdl.TimeStep(xml, settingxml=None, verbose=False).get_cell_df(); df = df[~df["dead"].astype(bool)]
    ct = df["cell_type"].astype(float).astype(int); tum = df[ct.isin([0, 1])]; cd8 = df[ct.isin([3, 4, 5, 6])]
    phi = 0.0
    if len(cd8) and len(tum):
        d = np.hypot(cd8.position_x.values[:, None] - tum.position_x.values[None], cd8.position_y.values[:, None] - tum.position_y.values[None])
        phi = float((d.min(1) < 20).mean())
    return len(tum), len(cd8), phi
print("tissue,variant,tumor0,tumor_end,ratio,cd8_0,cd8_end,phi_end")
for d in sorted(glob.glob(sys.argv[1] + "/*/")):
    xs = [x for x in sorted(glob.glob(d + "out/output0*.xml")) if os.path.getsize(x) > 0]
    if len(xs) < 169: continue
    s0, s1 = score(xs[0]), score(xs[168 if len(xs) > 168 else -1])
    name = os.path.basename(d.rstrip("/")); t = "_".join(name.split("_")[:3]); v = name[len(t) + 1:] or "none"
    print(f"{t},{v},{s0[0]},{s1[0]},{s1[0] / max(s0[0], 1):.3f},{s0[1]},{s1[1]},{s1[2]:.3f}")
