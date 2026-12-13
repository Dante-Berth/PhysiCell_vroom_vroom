"""Contact score and radial profile of CD8 for one cold-model run (idea 2, gate 1/2).
usage: python analyse.py OUTPUT_DIR [r_um]   (OUTPUT_DIR holds output0*.xml MultiCellDS snapshots)
Phi = fraction of living CD8 within r of the nearest living tumor cell (0 if no CD8). Unit test: python analyse.py --test"""
import sys, glob, numpy as np
from scipy.spatial import cKDTree


def phi(tumor_xy, cd8_xy, r):
    if len(cd8_xy) == 0 or len(tumor_xy) == 0:
        return 0.0
    d, _ = cKDTree(tumor_xy).query(cd8_xy)
    return float(np.mean(d <= r))


def test():
    t = np.array([[0.0, 0.0]]); c = np.array([[5.0, 0], [12, 0], [35, 0]])
    assert abs(phi(t, c, 20) - 2 / 3) < 1e-12 and phi(t, c[:0], 20) == 0
    print("unit test ok: phi = 2/3")


IDS = {"tumor": 0, "cd8": 1, "fibroblast": 2}   # cell_definitions ID order of make_config.py


def series(out, r=20.0):
    import pcdl
    rows = []
    for f in sorted(glob.glob(f"{out}/output0*.xml")):
        mcds = pcdl.TimeStep(f, settingxml=None, verbose=False)
        df = mcds.get_cell_df()
        df = df[~df["dead"].astype(bool)]
        xy = lambda ct: df.loc[df["cell_type"].astype(float).astype(int) == IDS[ct], ["position_x", "position_y"]].to_numpy()
        T, C, F = xy("tumor"), xy("cd8"), xy("fibroblast")
        cx = cy = 250.0
        rad = np.hypot(C[:, 0] - cx, C[:, 1] - cy) if len(C) else np.array([])
        rows.append((mcds.get_time(), len(T), len(C), len(F), phi(T, C, r),
                     float(np.median(rad)) if len(rad) else np.nan))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "--test":
        test(); sys.exit()
    r = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    print("t_min  n_tumor n_cd8 n_fib  phi  median_cd8_radius")
    for t, nt, nc, nf, p, m in series(sys.argv[1], r):
        print(f"{t:6.0f} {nt:6d} {nc:5d} {nf:5d} {p:6.3f} {m:8.1f}")
