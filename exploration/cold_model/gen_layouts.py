"""Path A of idea 2: varied cold-tumor initial layouts (tumor shape, stromal barrier thickness and gaps, CD8 number).
The correlated-field step follows init_conds.generate_correlated_field (gaussian filter of white noise); it is reimplemented here so that no
physigym import (and no wrong checkout, see memory) is needed. Every layout is counted: tumor, fibroblast and CD8 numbers are returned, never assumed.

Families (config i uses family i % 3):  0 ellipse(s), 1 irregular blob from a correlated field, 2 two separated lobes.
Barrier: fibroblasts on a hex grid (14 um) at distance [10, 10 + thickness] from the tumor mask, thickness in {0, 14, 28, 42, 56, 70} um
(0 = no barrier, so the best dose is 0 there); in 1/3 of the layouts a second correlated field removes the fibroblasts where it is low (gaps).
CD8: n_cd8 in [30, 110], uniform at least 40 um beyond the barrier's outer edge."""
import math, numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, label

L, G = 500.0, 5.0                       # domain (um), geometry grid step (um)
N = int(L / G)
XX, YY = np.meshgrid((np.arange(N) + 0.5) * G, (np.arange(N) + 0.5) * G, indexing="ij")


def field(rng, cl_um):
    return gaussian_filter(rng.standard_normal((N, N)), sigma=cl_um / G / math.sqrt(2), mode="reflect")


def ellipse(cx, cy, a, b, ang):
    c, s = math.cos(ang), math.sin(ang); u = (XX - cx) * c + (YY - cy) * s; v = -(XX - cx) * s + (YY - cy) * c
    return (u / a) ** 2 + (v / b) ** 2 <= 1


def tumor_mask(rng, fam):
    c = L / 2
    if fam == 0:
        m = ellipse(c, c, rng.uniform(55, 110), rng.uniform(40, 80), rng.uniform(0, math.pi))
        if rng.random() < 0.5:
            m |= ellipse(c + rng.uniform(-60, 60), c + rng.uniform(-60, 60), rng.uniform(30, 55), rng.uniform(25, 45), rng.uniform(0, math.pi))
        return m
    if fam == 1:
        f = field(rng, rng.uniform(30, 60)); f = (f - f.mean()) / f.std()
        f -= 3.0 * (np.hypot(XX - c, YY - c) / 150.0) ** 2          # window: keeps the blob near the centre
        m = f >= np.quantile(f, 1 - rng.uniform(0.05, 0.12))
    else:
        d = rng.uniform(130, 190); ang = rng.uniform(0, math.pi)
        m = np.zeros((N, N), bool)
        for sgn in (-1, 1):
            m |= ellipse(c + sgn * d / 2 * math.cos(ang), c + sgn * d / 2 * math.sin(ang), rng.uniform(35, 60), rng.uniform(30, 50), rng.uniform(0, math.pi))
    lab, n = label(m)
    if n > 1:                                                         # blob family: keep the largest component
        sizes = np.bincount(lab.ravel())[1:]
        m = lab == 1 + int(np.argmax(sizes)) if fam == 1 else m
    return m


def hex_grid(spacing):
    pts, row, y = [], 0, spacing
    while y < L - spacing:
        x = spacing + (spacing / 2 if row % 2 else 0)
        while x < L - spacing:
            pts.append((x, y)); x += spacing
        y += spacing * math.sqrt(3) / 2; row += 1
    return np.array(pts)


def at(arr, p):    # nearest geometry cell of each point
    i = np.clip((p[:, 0] / G).astype(int), 0, N - 1); j = np.clip((p[:, 1] / G).astype(int), 0, N - 1); return arr[i, j]


def make(i, seed0=1000):
    rng = np.random.default_rng(seed0 + i); fam = i % 3
    m = tumor_mask(rng, fam)
    dist = distance_transform_edt(~m) * G                             # um to the tumor mask
    tum = hex_grid(17.0); tum = tum[at(m, tum)]
    thick = [0, 14, 28, 42, 56, 70][int(rng.integers(0, 6))] if i % 10 != 9 else 0   # 3 of 30 layouts have no barrier by construction
    fib = np.zeros((0, 2)); gaps = False
    if thick > 0:
        h = hex_grid(14.0); d = at(dist, h); fib = h[(d >= 10) & (d <= 10 + thick) & ~at(m, h)]
        if i % 3 == 1:
            gaps = True; g = field(rng, 40.0); g = (g - g.mean()) / g.std(); fib = fib[at(g, fib) > -0.85]
    n_cd8 = int(rng.integers(30, 111)); outer = 10 + thick + 40
    cd8 = []
    while len(cd8) < n_cd8:
        p = rng.uniform(10, L - 10, size=(1, 2))
        if at(dist, p)[0] >= outer: cd8.append(p[0])
    rows = [(x, y, "tumor") for x, y in tum] + [(x, y, "fibroblast") for x, y in fib] + [(x, y, "cd8") for x, y in np.array(cd8)]
    meta = dict(i=i, family=fam, thickness=thick, gaps=gaps, n_tumor=len(tum), n_fib=len(fib), n_cd8=n_cd8,
                tumor_area=int(m.sum() * G * G))
    return rows, meta


if __name__ == "__main__":
    import json, sys
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    metas = []
    fig, ax = plt.subplots(5, 6, figsize=(18, 15))
    for i in range(30):
        rows, meta = make(i); metas.append(meta)
        a = ax[i // 6, i % 6]; col = {"tumor": "#444444", "fibroblast": "#e6b800", "cd8": "#d62728"}
        a.scatter([r[0] for r in rows], [r[1] for r in rows], s=3, c=[col[r[2]] for r in rows], linewidths=0)
        a.set_title(f"{i} fam{meta['family']} T{meta['n_tumor']} F{meta['n_fib']} C{meta['n_cd8']}", fontsize=8)
        a.set_xlim(0, L); a.set_ylim(0, L); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(sys.argv[1] if len(sys.argv) > 1 else "layouts.png", dpi=70)
    print(json.dumps(metas)[:0] or "n_tumor range", min(m["n_tumor"] for m in metas), max(m["n_tumor"] for m in metas),
          "| n_fib", min(m["n_fib"] for m in metas), max(m["n_fib"] for m in metas), "| barrier-free", sum(m["thickness"] == 0 for m in metas))
