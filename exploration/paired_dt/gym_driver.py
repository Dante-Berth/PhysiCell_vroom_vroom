"""One paired-dt episode through the real physigym env (ModelPhysiCellEnv + PhysiCellModelWrapper) with a seeded RANDOM policy.
usage: gym_driver.py <outfile.npz> <dt_diffusion> <seed> [max_time]
Runs inside its own working dir (config/ copied there)."""
import os, sys, shutil, re, json
import numpy as np
BUILD = "/tmp/claude-12501/-home-disc-a-bertin-Documents-Git-PhysiCell-vroom-vroom/02fad891-cef1-431d-a60b-6d98f711ec3d/scratchpad/build"
out, dt, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
max_time = float(sys.argv[4]) if len(sys.argv) > 4 else 7200.0
cwd = os.getcwd()
shutil.copytree(f"{BUILD}/config", f"{cwd}/config", dirs_exist_ok=True)
x = open("config/PhysiCell_settings.xml").read()
x = re.sub(r"<dt_diffusion units=\"min\">[^<]*<", f'<dt_diffusion units="min">{dt}<', x)
x = re.sub(r"<random_seed>[^<]*<", f"<random_seed>{seed}<", x)
open("config/PhysiCell_settings.xml", "w").write(x)
sys.path[:0] = [f"{BUILD}/custom_modules/physigym", BUILD, f"{BUILD}/custom_modules/physigym/physigym/envs", f"{BUILD}/custom_modules"]
import vectorized
from vectorized import test_make_physigym_env
# physigym pins env_id -> core (rl_threads + env_id*threads); with env_id 0 in every process all runs would share ONE core. Let the OS schedule instead.
vectorized.assign_cpu_affinity = lambda env_id, threads_per_env, offset_threads: os.environ.__setitem__('OMP_NUM_THREADS', '1')
cfg = {
    "simulation": {"max_time": max_time, "seed": seed},
    "vectorization": {"num_envs": 1, "rl_threads": os.cpu_count() - 1},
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
done = False
step = 0
while not done:
    raw = rng.random(4).astype(np.float32)
    for _ in range(ACTION_REPEAT):
        o, r, term, trunc, info = env.step(raw)
        obs_l.append(np.array(o, float).ravel()); rew_l.append(float(r)); step += 1
        if term or trunc:
            done = True; break
np.savez(out, obs=np.array(obs_l), rew=np.array(rew_l), steps=step)
print("done steps", step, "return", float(np.sum(rew_l)))
