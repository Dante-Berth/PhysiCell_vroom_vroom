---
name: physigym-rl
description: Build, run and debug reinforcement learning on PhysiCell with PhysiGym (gymnasium env, ModelPhysiCellEnv hooks, action and observation modes, SAC training, vectorized workers) on the vroom fork. Use whenever an env, reward, observation, action space or training script is written or changed, e.g. the hot reward and the observation ablation of idea 2.
---

# PhysiGym and RL on the vroom fork

Reference code, all working:
- Package: `~/Documents/Git/PhysiGym/physigym/` (`custom_modules/physigym/physigym/envs/physicell_core.py` is the base class, `extending/` is the C++ to Python bridge).
- Working model: `~/Documents/Git/PhysiGym/model/tumor_immune_tcells_v2/` (`custom.cpp`, `custom.h`, `config/`, `custom_modules/physigym/` with `physicell_model.py`, `wrapper.py`, `run.py`, `vectorized.py`, `init_conds.py`, `calib.py`, `TRAINING_GUIDE.md`).
- Same stack on the fork: `custom_modules/physigym/` and `custom_modules/extending/` in `PhysiCell_vroom_vroom` (and its worktree `PhysiCell_cold`). Speed questions: skill `accelerate-physicell-model`. Model questions: skill `physicell-model-building`.

## How the pieces fit

1. `CorePhysiCellEnv` (physicell_core.py) is never edited. It owns `reset` (starts PhysiCell with the settings XML), `step` (applies the action, advances `dt_gym`, observes), `close`.
2. A model subclasses it as `ModelPhysiCellEnv` and implements the hooks that the base class raises `NotImplementedError` for: `get_action_space`, `get_observation_space`, `get_observation`, `get_info`, `get_terminated`, `get_reset_values`, `get_reward`, `get_img`. The reward lives in `get_reward`.
3. `step(action)` takes a dict. Each key must match a `user_parameter`, `custom_variable` or `custom_vector` label of the XML (bool or int values go through `physicell.set_variable`, then `set_parameter`). The C++ side reads these in `custom.cpp` (`add_local_substrate` is the single drug entry point).
4. `wrapper.py` sits on top: action mode, delta clipping, action repeat, observation mode, reward terms, traces.
5. `run.py` trains (SAC) or runs a baseline (`--mode random`), `vectorized.py` and `resilient_sub_vec_env.py` run N envs in subprocesses.

One PhysiCell env per process. Never create two envs in one runtime.

## Install and import

- PhysiGym installs a model by copying `physigym/` into a PhysiCell user project, then overlaying `model/<name>/custom_modules/physigym/*` onto `custom_modules/physigym/physigym/envs/`. The extension builds with `pip install --no-deps --no-build-isolation custom_modules/extending`.
- On the laptop only `~/Documents/Git/PhysiCell/.venv` has both `extending` and `stable_baselines3`. Put three entries on `sys.path`: `custom_modules/physigym/physigym/envs`, `custom_modules/physigym`, and the repo root. Without the second one, `import physigym` loads another checkout and fails with an unrelated `img_*` keyword error.
- Put the freshly built `extending` `.so` first on `PYTHONPATH`. The venv `.so` of 2026-09-30 still has the reset segfault.
- Build the env from `cwd` = the tree root (it needs `config/` and the compiled `./project`).
- Never mix vroom env files with PhysiGym files (imports break).

## Choices that change a result

- Action space is a Python flag: `--action_mode full` (uniform disc, only `drug_1_dose` learned; default) or `targeted` (x, y, radius, dose). No XML selects it. Every XML declares the four `drug_1` slots.
- Observation modes have one short ID each (images, scalars, scalars with extra features). Image mode names embed the grid size. For idea 2 the three arms are images, scalars plus Phi, scalars without Phi.
- Reward in `TRAINING_GUIDE.md`: `w_cell * kills - dose_spent - w_smooth * |da|^2`. The dose term is volume weighted. Never weaken the drug penalty. A global reward scale (`--reward_scale auto`) is allowed because it keeps the balance between terms.
- Action repeat 4 with `dt_gym` 15 min gives one decision per hour. Delta clipping happens in the wrapper, so the replay buffer stores the clipped action.
- Default SAC: gamma 0.99, tau 0.005, lr 3e-4, autotune alpha, 13 envs, learning starts 5000, buffer 200000. Stabiliser flags (`--bootstrap_truncation`, `--huber`, `--grad_clip`, `--standardise_obs`) are off by default.
- Time limit as terminal state is the default. The reward shaping of idea 2 is policy invariant only if terminal Phi is 0, so test that choice first.
- Reported returns are a centred moving average over a trailing mean, undiscounted. Curves carry a mean and an sd band over seeds.

## Adding a reward term (idea 2 pattern)

1. Add the quantity as a method of `ModelPhysiCellEnv` that reads the cells once (for Phi: living T cells within r of the nearest living tumor cell, 0 if there are no T cells).
2. Keep the state value of the previous step in the env (reset it in `get_reset_values`), so the shaping term is `gamma * Phi(s') - Phi(s)`.
3. Log every term separately in `info`, and test the sum with a scripted policy before any training.
4. Run the three gates: random, constant and untreated policies give the expected sign. Only then train.
5. Ask `idea2-reward-reviewer` to review the diff.

## Baselines and checks

- Random policy: `run.py --mode random`. Reference (old model, targeted): return -28.9 ± 2.6, full dose -109.4 ± 7.3 (3 episodes). Re-measure on any new model.
- A run that never doses (`train_action_delta_mean` at 0) has collapsed. Raise `w_cell` or check the reward scale.
- Check the log for "Adding rule for X cells". A wrong cwd loads zero rules and every treated run becomes untreated.
- Each lot is read apart. Never mix model series. Results of lot 6 stay in lot 6.

## Pitfalls

- Workers died at reset (segfault) before the fixes of 2026-11-23. `run_random_policy` has no pool rebuild: if all envs die it spins at 97% CPU without output.
- Async stepping gains a few percent only. Repeat and alternate conditions when benchmarking: one run gave +15.3% and three alternated runs gave +3%.
- `info` and traces: the trace folder is `run_{episode}`, so pool restarts overwrite old traces. Order by file time, not by number.
- No ssh to a station while a lot runs without asking the user.

## Not verified here

The fork copy of `run.py` and `wrapper.py` was not diffed against the PhysiGym copy in this session. Before porting a change, diff both and classify every hunk (critic study, other experiment, PhysiGym newer).
