"""Whole-episode A/B of the image observation code: old methods vs current, same env and seed.

usage (from a dir with config/ and data/):
  python obs_episode_ab.py EXT_DIR XML OBS_MODE OLD_PHYSICELL_MODEL_PY [REPS=2]

e.g. OBS_MODE = img_mc_cells_substrates or img_mc_cells_substrates_m1m2.
Prints ms per gym step and a SHA-256 over every observation and reward of the episode;
equal hashes mean the episode is bit-identical.
"""
import sys, time, types, hashlib, importlib.util, numpy as np
ext, xml, obs_mode, oldfile = sys.argv[1:5]
reps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
sys.path.insert(0, ext)
import gymnasium, physigym  # noqa: E401
spec = importlib.util.spec_from_file_location("physigym.envs.physicell_model_old", oldfile)
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
NAMES = ["get_matrix", "get_matrix_cells", "get_matrix_substrates", "get_matrix_macrophage_polarization"]
env = gymnasium.make("physigym/ModelPhysiCellEnv-v0", settingxml=xml, verbose=False, observation_mode=obs_mode)
u = env.unwrapped
print("obs space", env.observation_space.shape)
res = {}
for rep in range(reps):
    for mode in ["old", "new"]:
        for k in NAMES:
            if mode == "old": setattr(u, k, types.MethodType(getattr(old.ModelPhysiCellEnv, k), u))
            else: u.__dict__.pop(k, None)
        env.action_space.seed(11); obs, _ = env.reset(seed=11)
        m = hashlib.sha256(obs.tobytes()); n = 0; t0 = time.perf_counter()
        while True:
            obs, r, te, tr, _ = env.step(env.action_space.sample()); n += 1
            m.update(obs.tobytes()); m.update(np.float64(r).tobytes())
            if te or tr: break
        res.setdefault(mode, []).append(f"{1e3*(time.perf_counter()-t0)/n:.1f} ms/step  sha {m.hexdigest()[:12]}  steps {n}")
for k, v in res.items(): print(k, v)
