"""Pixel-by-pixel check of the image observation builders against an older physicell_model.py.

usage (from a dir with config/ and data/):
  python obs_pixel_check.py EXT_DIR XML OLD_PHYSICELL_MODEL_PY [SEEDS=1,2,3]

OLD_PHYSICELL_MODEL_PY: e.g. `git show 17d13812:custom_modules/physigym/physigym/envs/physicell_model.py`.
Each gym step, every builder runs once with the old method and once with the current
one on the same simulation state; the uint8 images must be equal byte for byte.
"""
import sys, time, types, importlib.util, numpy as np
ext, xml, oldfile = sys.argv[1:4]
seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "1,2,3").split(",")]
sys.path.insert(0, ext)
import gymnasium, physigym  # noqa: E401
from extending import physicell
spec = importlib.util.spec_from_file_location("physigym.envs.physicell_model_old", oldfile)
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
env = gymnasium.make("physigym/ModelPhysiCellEnv-v0", settingxml=xml, verbose=False,
                     observation_mode="img_mc_cells_substrates_m1m2")
u = env.unwrapped
O = lambda name: types.MethodType(getattr(old.ModelPhysiCellEnv, name), u)
builders = {
    "cells (alive)":   (lambda: O("get_matrix")(u.df_alive),  lambda: u.get_matrix(u.df_alive)),
    "cells (dead)":    (lambda: O("get_matrix")(u.df_dead),   lambda: u.get_matrix(u.df_dead)),
    "substrates":      (O("get_matrix_substrates"),            u.get_matrix_substrates),
    "macrophage m1m2": (O("get_matrix_macrophage_polarization"), u.get_matrix_macrophage_polarization),
}
stats = {k: [0, 0, 0, 0.0, 0.0] for k in builders}  # pixels, nonzero, mismatches, t_old, t_new
print("fast getters in extension:", hasattr(physicell, "get_microenv_conc"))
for seed in seeds:
    env.action_space.seed(seed); env.reset(seed=seed); n = 0
    while True:
        _, _, te, tr, _ = env.step(env.action_space.sample()); n += 1
        for k, (fo, fn) in builders.items():
            t0 = time.perf_counter(); a = fo(); t1 = time.perf_counter(); b = fn(); t2 = time.perf_counter()
            assert a.dtype == b.dtype and a.shape == b.shape, (k, a.shape, b.shape)
            s = stats[k]; s[0] += a.size; s[1] += int((a > 0).sum()); s[2] += int((a != b).sum())
            s[3] += t1 - t0; s[4] += t2 - t1
        if te or tr: break
    print(f"seed {seed}: {n} steps")
print(f"{'builder':16s} {'pixels':>10s} {'nonzero':>9s} {'mismatch':>8s} {'old ms':>7s} {'new ms':>7s}")
for k, (px, nz, mm, to, tn) in stats.items():
    calls = px // (u.get_matrix(u.df_alive).size if 'cells' in k else (u.get_matrix_substrates().size if k == 'substrates' else u.get_matrix_macrophage_polarization().size))
    print(f"{k:16s} {px:10d} {nz:9d} {mm:8d} {1e3*to/calls:7.2f} {1e3*tn/calls:7.3f}")
