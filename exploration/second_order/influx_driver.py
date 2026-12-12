"""One physigym episode of the training config switched to the C13 wall influx (drug_1 D = 30, <drug_1_influx> = 1:
the dose is a Dirichlet value on the x_min wall), seeded random policy. Copy of exploration/dt_seeds/gym_driver.py.
usage: gym_driver.py OUT.npz SEED DT_DIFFUSION [MAX_TIME]   env: REPO (source tree), EXT (dir holding the built extending/ package)
Runs in its own working dir."""
import os, sys, shutil, re, time
import numpy as np
REPO, EXT = os.environ["REPO"], os.environ["EXT"]
out, seed, dt = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
max_time = float(sys.argv[4]) if len(sys.argv) > 4 else 7200.0
shutil.copytree(f"{REPO}/config", "config", dirs_exist_ok=True)
x = open("config/PhysiCell_settings.xml").read()
x = re.sub(r"<random_seed>[^<]*<", f"<random_seed>{seed}<", x)
x, n = re.subn(r"<dt_diffusion units=\"min\">[^<]*<", f"<dt_diffusion units=\"min\">{dt}<", x)
assert n == 1, n
x, n = re.subn(r'(<variable name="drug_1"[^>]*>\s*<physical_parameter_set>\s*<diffusion_coefficient units="micron\^2/min">)[^<]*<', r"\g<1>30.0<", x)
assert n == 1, n
x, n = re.subn(r"(\s*)(<dt_gym )", r'\1<drug_1_influx type="double" units="" description="">1</drug_1_influx>\1\2', x)
assert n == 1, n
open("config/PhysiCell_settings.xml", "w").write(x)
sys.path[:0] = [EXT, REPO, f"{REPO}/custom_modules", f"{REPO}/custom_modules/physigym", f"{REPO}/custom_modules/physigym/physigym/envs"]
from extending import physicell
assert physicell.__file__.startswith(EXT), physicell.__file__
import vectorized
from vectorized import test_make_physigym_env
# assign_cpu_affinity pins env_id -> core; every process here has env_id 0, so leave placement to taskset/the OS.
vectorized.assign_cpu_affinity = lambda env_id, threads_per_env, offset_threads: os.environ.__setitem__("OMP_NUM_THREADS", "1")
cfg = {
    "simulation": {"max_time": max_time, "seed": seed},
    "vectorization": {"num_envs": 1, "rl_threads": os.cpu_count() - 1},  # test factory: threads_per_env = cpu_count - rl_threads = 1
    "model": {"id": "physigym/ModelPhysiCellEnv-v0", "settingxml": "config/PhysiCell_settings.xml", "settingcells": "config/cells.csv",
              "action_mode": "targeted", "output_dir": "./out", "figsize": (6, 6), "observation_mode": "scalars_macrophages",
              "render_mode": None, "verbose": False, "img_rgb_grid_size_x": 64, "img_rgb_grid_size_y": 64,
              "img_mc_grid_size_x": 64, "img_mc_grid_size_y": 64, "normalization_factor": 512},
    "wrapper": {"list_variable_name": ["drug_1_dose", "drug_1_x", "drug_1_y", "drug_1_radius"], "w_cell": 0.3},
    "generation": {"x_min": 0, "x_max": 64, "y_min": 0, "y_max": 64,
                   "params": {"tumor": {"correlation_length": 45, "threshold": 0.55, "number_cells": 64},
                              "t_cell": {"correlation_length": 45, "threshold": 0.55, "number_cells": 8},
                              "macrophage": {"correlation_length": 45, "threshold": 0.55, "number_cells": 32}},
                   "seed": seed, "mode_train": "network_field", "mode_test": ["rectangle", "circular", "network_field"]},
    "rl": {"total_timesteps": 100000},
}
env = test_make_physigym_env(cfg)
obs0, _ = env.reset()
rng = np.random.default_rng(seed)
ACTION_REPEAT = 6
obs_l, rew_l = [np.array(obs0, float).ravel()], []
done, step, t0 = False, 0, time.perf_counter()
while not done:
    raw = rng.random(4).astype(np.float32)
    for _ in range(ACTION_REPEAT):
        o, r, term, trunc, info = env.step(raw)
        obs_l.append(np.array(o, float).ravel()); rew_l.append(float(r)); step += 1
        if term or trunc:
            done = True; break
np.savez(out, obs=np.array(obs_l), rew=np.array(rew_l), steps=step, wall=time.perf_counter() - t0,
         dt=dt)
print("done steps", step, "return", float(np.sum(rew_l)))
