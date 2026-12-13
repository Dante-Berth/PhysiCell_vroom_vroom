import argparse
import os
import random
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
import threading

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Data, Batch
import wandb

from tqdm import tqdm

# Your project imports
from vectorized import vec_envs, vec_envs_async
from nn import Actor, QNetwork
from rb import ReplayBuffer

import queue
import calib  # exact soft-return calibration (critic study, 2026-11-22)
from torch.multiprocessing import Event, Queue
import itertools

_log_counter = itertools.count(0)


# --------------------------------------------------------------
# Helper: convert dict-of-arrays → PyG Batch (same as your original)
# --------------------------------------------------------------
def _random_shift(x, pad):
    """DrQ: replicate-pad by `pad`, then random-crop back, independently per sample."""
    import torch.nn.functional as _F
    n, _, h, w = x.shape
    xp = _F.pad(x.float(), (pad,) * 4, mode="replicate")
    ix = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    iy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    ar = torch.arange(h, device=x.device)
    aw = torch.arange(w, device=x.device)
    rows = (iy[:, None] + ar[None, :])[:, :, None].expand(n, h, w)
    cols = (ix[:, None] + aw[None, :])[:, None, :].expand(n, h, w)
    b = torch.arange(n, device=x.device)[:, None, None].expand(n, h, w)
    return xp.permute(0, 2, 3, 1)[b, rows, cols].permute(0, 3, 1, 2).to(x.dtype)


def obs_to_pyg(obs_dict, device):
    graphs = []
    B = obs_dict["node_features"].shape[0]
    for i in range(B):
        node_mask = obs_dict["node_mask"][i] > 0.5
        edge_mask = obs_dict["edge_mask"][i] > 0.5

        x = obs_dict["node_features"][i][node_mask]
        edge_index = obs_dict["edge_index"][i][:, edge_mask]
        edge_attr = obs_dict["edge_attr"][i][edge_mask]

        g = Data(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        )
        g.batch = torch.full((x.shape[0],), i, dtype=torch.long)
        graphs.append(g)

    batch = Batch.from_data_list(graphs)
    return batch.to(device)


def actor_process(
    actor_queue,
    sample_queue,
    stats_queue,
    d_arg,
    stop_event,
    env_info_queue,
):
    # ── identical to your original ──────────────────────────────
    print(d_arg)
    envs = vec_envs(d_arg)

    begin_time = time.time()
    obs = envs.reset()

    is_graph = "graph" in d_arg["model"]["observation_mode"]

    d_arg_env = {
        "action_space_shape": envs.action_space.shape,
        "observation_space_shape": envs.observation_space.shape,
        "observation_mode": d_arg["model"]["observation_mode"],
        "x_min": envs.get_attr("x_min")[0],
        "x_max": envs.get_attr("x_max")[0],
        "y_min": envs.get_attr("y_min")[0],
        "y_max": envs.get_attr("y_max")[0],
        "action_space_high": envs.action_space.high,
        "action_space_low": envs.action_space.low,
        "observation_space_dtype": envs.observation_space.dtype,
        "is_graph": is_graph,
        "standardise_obs": bool(d_arg["rl"].get("standardise_obs", False)),
    }

    env_info_queue.put(d_arg_env)

    # Pin the actor's CPU inference to the cores the env workers leave free, with 2 torch
    # threads. Unpinned, it spread over ~14 cores and starved the simulation workers (sureli,
    # 2026-11-17). Env i runs on CPUs rl_threads + i*tpe .. (vectorized.assign_cpu_affinity),
    # so the free cores are 0..rl_threads-1, or the ones after the last env when rl_threads = 0.
    _vec = d_arg.get("vectorization", {})
    _rl, _n, _tot = int(_vec.get("rl_threads", 0)), int(_vec.get("num_envs", 1)), os.cpu_count() or 1
    _tpe = max(1, (_tot - _rl) // max(1, _n))
    _actor_cores = set(range(_rl)) if _rl > 0 else set(range(min(_tot, _n * _tpe), _tot))
    if _actor_cores:
        try:
            os.sched_setaffinity(0, _actor_cores)
        except OSError:
            pass
    torch.set_num_threads(2)
    actor_local = Actor(
        d_arg_env, d_arg.get("neural_architecture_image", "impala")
    ).cpu()

    if d_arg_env["is_graph"]:
        obs_nn = obs_to_pyg(obs, "cpu")
    else:
        obs_nn = torch.from_numpy(obs).cpu()
        _, _, _ = actor_local.get_action(obs_nn)

    actor_local.eval()

    num_envs = envs.num_envs
    episode_returns = np.zeros(num_envs, dtype=np.float64)
    local_step = 0

    while not stop_event.is_set():
        # Try to fetch a new policy (non-blocking)
        try:
            while True:
                new_params = actor_queue.get_nowait()
                try:
                    actor_local.load_state_dict(new_params)
                except Exception:
                    actor_local.load_state_dict(
                        {k: v.cpu() for k, v in new_params.items()}
                    )
        except queue.Empty:
            pass

        if local_step <= d_arg["rl"].get("random_steps", d_arg["rl"]["learning_starts"]):
            actions = np.array(
                [envs.action_space.sample() for _ in range(num_envs)],
                dtype=np.float32,
            )
        else:
            with torch.no_grad():
                if is_graph:
                    pyg_batch = obs_to_pyg(obs, "cpu")
                    actions_tensor, _, _ = actor_local.get_action(pyg_batch)
                else:
                    x = torch.from_numpy(obs).cpu()
                    actions_tensor, _, _ = actor_local.get_action(x)
                actions = actions_tensor.cpu().numpy()

        # action repeat: apply the same action for action_repeat steps,
        # accumulate rewards, use the final next_obs as the transition target.
        #
        # Per-env latching (critical for num_envs > 1): the VecEnv auto-resets
        # each env on done, so once an env finishes we must STOP using its stream
        # (further sub-steps would apply the held action to its *new* episode and
        # corrupt it). We therefore latch each env's terminal obs/reward/done/info
        # the first sub-step it reports done, and keep sub-stepping so envs that
        # are still running get the full action_repeat block. A single env's done
        # must not truncate the repeat for the others (that was the old bug: the
        # `if np.any(dones): break` cut every env's block short whenever ANY env
        # finished, so with staggered 13-env episodes most blocks were < N steps).
        action_repeat = d_arg["rl"].get("action_repeat", 1)
        accumulated_rewards = np.zeros(num_envs, dtype=np.float32)
        latched = np.zeros(num_envs, dtype=bool)  # env finished this block
        next_obs, rewards, dones, infos = None, None, None, None
        lat_next_obs, lat_dones, lat_infos = None, None, None
        for _rep in range(action_repeat):
            step_obs, step_rewards, step_dones, step_infos = envs.step(actions)
            # only accumulate reward for envs not yet finished this block
            accumulated_rewards += step_rewards.astype(np.float32) * (~latched)

            if lat_next_obs is None:
                # allocate latch buffers on first sub-step, matching obs container
                if isinstance(step_obs, dict):
                    lat_next_obs = {k: v.copy() for k, v in step_obs.items()}
                else:
                    lat_next_obs = np.array(step_obs).copy()
                lat_dones = np.array(step_dones).copy()
                lat_infos = list(step_infos)

            newly_done = np.asarray(step_dones) & (~latched)
            for i in np.where(newly_done)[0]:
                # freeze this env's transition at its terminal step
                if isinstance(step_obs, dict):
                    for k in lat_next_obs:
                        lat_next_obs[k][i] = step_obs[k][i]
                else:
                    lat_next_obs[i] = step_obs[i]
                lat_dones[i] = step_dones[i]
                lat_infos[i] = step_infos[i]
            latched |= np.asarray(step_dones)

            # envs still running keep their most recent obs/info as the target
            still = ~latched
            if isinstance(step_obs, dict):
                for k in lat_next_obs:
                    lat_next_obs[k][still] = step_obs[k][still]
            else:
                lat_next_obs[still] = np.asarray(step_obs)[still]
            for i in np.where(still)[0]:
                lat_infos[i] = step_infos[i]
                lat_dones[i] = step_dones[i]

            if latched.all():
                break  # every env finished its block; nothing left to repeat
        next_obs, rewards, dones, infos = (
            lat_next_obs,
            accumulated_rewards,
            lat_dones,
            lat_infos,
        )

        restarted = False
        if all(info.get("disabled", False) for info in infos):
            print("[Actor] All envs dead — restarting VecEnv")
            try:
                envs.close()
            except Exception:
                pass
            del envs
            envs = vec_envs(d_arg)
            obs = envs.reset()
            num_envs = envs.num_envs
            episode_returns = np.zeros(num_envs, dtype=np.float64)
            restarted = True

        if restarted:
            continue

        active_mask = np.ones(num_envs, dtype=np.float64)
        for di in envs.dead_envs:
            active_mask[di] = 0.0
            episode_returns[di] = 0.0
        episode_returns += rewards.astype(np.float64) * active_mask
        local_step += num_envs - len(envs.dead_envs)

        batch_samples = []
        for i in range(num_envs):
            if i in envs.dead_envs:
                continue
            info = infos[i]
            done = dones[i]

            if is_graph:
                o = {k: v[i] for k, v in obs.items()}
                no = {k: v[i] for k, v in next_obs.items()}
            else:
                o = obs[i].copy() if isinstance(obs[i], np.ndarray) else obs[i]
                no = (
                    next_obs[i].copy()
                    if isinstance(next_obs[i], np.ndarray)
                    else next_obs[i]
                )

            if done:
                train_test = info.get("train_test", "train")
                step_ep = info.get("step_episode", 0)
                type_mode = info.get("type_mode", "unknown")
                ep_ret = float(episode_returns[i])
                stat_entry = {
                    "episode_return": ep_ret,
                    "episode_length": int(step_ep),
                    "step": int(local_step),
                    "timestamp": time.time() - begin_time,
                    "train_test": train_test,
                    "type_mode": type_mode,
                    "ic_threshold": float(info.get("ic_threshold", float("nan"))),
                    "ic_band_frac": float(info.get("ic_band_frac", float("nan"))),
                    # action-smoothness metrics from wrapper (0.0 if absent)
                    "action_step_delta_mean": float(
                        info.get("action_step_delta_mean", 0.0)
                    ),
                    "action_step_delta_std": float(
                        info.get("action_step_delta_std", 0.0)
                    ),
                    "action_autocorr_lag1": float(
                        info.get("action_autocorr_lag1", 0.0)
                    ),
                }
                # forward Q-calibration data from test episodes to the learner
                if train_test == "test" and "q_calibration_data" in info:
                    stat_entry["q_calibration_data"] = info["q_calibration_data"]
                try:
                    stats_queue.put_nowait(stat_entry)
                except queue.Full:
                    print(
                        f"[ACTOR] stats_queue FULL — dropping episode {train_test} return={ep_ret:.3f} steps={step_ep}"
                    )
                    pass
                # DEBUG: print episode completion info
                print(
                    f"[ACTOR] env{i} {train_test.upper()} | type={type_mode} | return={ep_ret:.3f} | steps={step_ep}"
                )
                episode_returns[i] = 0.0

            if info["train_test"] == "train":
                d_buf, no_buf = _bootstrap_fix(
                    dones[i],
                    info,
                    no,
                    d_arg["rl"].get("bootstrap_truncation", False),
                    conv=lambda x: x.copy() if isinstance(x, np.ndarray) else x,
                )
                batch_samples.append((o, actions[i], float(rewards[i]), no_buf, d_buf))

        if batch_samples:
            try:
                sample_queue.put_nowait(batch_samples)
            except queue.Full:
                pass  # drop if learner is overloaded

        obs = next_obs

    try:
        envs.close()
    except Exception:
        pass


def actor_process_async(
    actor_queue,
    sample_queue,
    stats_queue,
    d_arg,
    stop_event,
    env_info_queue,
):
    """
    Asynchronous drop-in replacement for `actor_process`.

    Instead of `envs.step(actions)` (which blocks on the slowest env every
    step), each env is driven independently via the async vec-env API:
    the moment an env returns a result we store its transition and immediately
    re-dispatch its next action. No env ever idles waiting for a sibling, so
    all worker cores stay busy.

    Contract-compatible with the learner: it pushes the SAME objects to
    sample_queue (list of (o, action, reward, next_o, done) tuples) and
    stats_queue (episode dicts) as the batched actor_process, and sends the
    same d_arg_env over env_info_queue. Only the collection mechanics differ.

    Action-repeat is handled PER ENV with its own counter — the batched
    "latching" logic is unnecessary here because each env advances on its own
    timeline and simply emits a transition when its repeat block completes or
    its episode ends.
    """
    print(d_arg)
    envs = vec_envs_async(d_arg)

    begin_time = time.time()
    obs = envs.reset()  # stacked initial obs, shape (num_envs, ...)

    is_graph = "graph" in d_arg["model"]["observation_mode"]

    d_arg_env = {
        "action_space_shape": envs.action_space.shape,
        "observation_space_shape": envs.observation_space.shape,
        "observation_mode": d_arg["model"]["observation_mode"],
        "x_min": envs.get_attr("x_min")[0],
        "x_max": envs.get_attr("x_max")[0],
        "y_min": envs.get_attr("y_min")[0],
        "y_max": envs.get_attr("y_max")[0],
        "action_space_high": envs.action_space.high,
        "action_space_low": envs.action_space.low,
        "observation_space_dtype": envs.observation_space.dtype,
        "is_graph": is_graph,
        "standardise_obs": bool(d_arg["rl"].get("standardise_obs", False)),
    }
    env_info_queue.put(d_arg_env)

    # Pin the actor's CPU inference to the cores the env workers leave free, with 2 torch
    # threads. Unpinned, it spread over ~14 cores and starved the simulation workers (sureli,
    # 2026-11-17). Env i runs on CPUs rl_threads + i*tpe .. (vectorized.assign_cpu_affinity),
    # so the free cores are 0..rl_threads-1, or the ones after the last env when rl_threads = 0.
    _vec = d_arg.get("vectorization", {})
    _rl, _n, _tot = int(_vec.get("rl_threads", 0)), int(_vec.get("num_envs", 1)), os.cpu_count() or 1
    _tpe = max(1, (_tot - _rl) // max(1, _n))
    _actor_cores = set(range(_rl)) if _rl > 0 else set(range(min(_tot, _n * _tpe), _tot))
    if _actor_cores:
        try:
            os.sched_setaffinity(0, _actor_cores)
        except OSError:
            pass
    torch.set_num_threads(2)
    actor_local = Actor(
        d_arg_env, d_arg.get("neural_architecture_image", "impala")
    ).cpu()
    # LazyLinear materialization (identical to the batched actor)
    if is_graph:
        _ = obs_to_pyg(obs, "cpu")
    else:
        _, _, _ = actor_local.get_action(torch.from_numpy(obs).cpu())
    actor_local.eval()

    num_envs = envs.num_envs
    action_repeat = int(d_arg["rl"].get("action_repeat", 1))
    random_steps = d_arg["rl"].get("random_steps", d_arg["rl"]["learning_starts"])

    # ── Per-env state machines ─────────────────────────────────────────
    # Each env independently: holds one action for `action_repeat` sub-steps,
    # accumulates reward over that block, then emits a transition from the obs
    # at block start to the obs at block end (or episode end, whichever first).
    def _obs_i(stacked, i):
        """Extract env i's obs from a STACKED container (e.g. reset() output,
        shape (num_envs, ...)). NOT for recv_env() results, which are already
        single-env."""
        if is_graph:
            return {k: v[i] for k, v in stacked.items()}
        o = stacked[i]
        return o.copy() if isinstance(o, np.ndarray) else o

    def _obs_single(single):
        """Copy a SINGLE-env obs as returned by recv_env() (shape (...,))."""
        if is_graph:
            return {
                k: (v.copy() if isinstance(v, np.ndarray) else v)
                for k, v in single.items()
            }
        return single.copy() if isinstance(single, np.ndarray) else single

    def _compute_action(o_single):
        """Action for ONE env's observation (adds/removes the batch axis).

        Returns (action, log pi(action | obs)). The log-probability is the one the sampler computed
        (tanh-corrected, summed over the action dimensions, as in the critic target); it is NaN while
        the actions are still uniform random. Kept for the exact soft-return calibration."""
        if local_step[0] <= random_steps:
            return np.asarray(envs.action_space.sample(), dtype=np.float32), float("nan")
        with torch.no_grad():
            if is_graph:
                # wrap single graph obs as a batch of 1
                batched = {k: np.expand_dims(v, 0) for k, v in o_single.items()}
                pyg = obs_to_pyg(batched, "cpu")
                a_t, lp_t, _ = actor_local.get_action(pyg)
            else:
                x = torch.from_numpy(np.expand_dims(o_single, 0)).cpu()
                a_t, lp_t, _ = actor_local.get_action(x)
            return a_t.cpu().numpy()[0].astype(np.float32), float(lp_t.reshape(-1)[0])

    local_step = [0]  # boxed so _compute_action can read it
    episode_returns = np.zeros(num_envs, dtype=np.float64)

    # per-env block bookkeeping
    block_action = [None] * num_envs  # action currently being repeated
    block_start_obs = [None] * num_envs  # obs at the start of this block
    block_reward = np.zeros(num_envs, dtype=np.float64)
    block_rep = np.zeros(num_envs, dtype=np.int64)  # sub-steps done this block

    # Exact calibration payload (critic study): per env, the blocks of the episode being played, kept only
    # for the episodes that are scored: every test episode, and one train episode in `calib_train_every`.
    # Each entry is (obs at block start, block action, block reward, log pi of the action).
    calib_on = bool(d_arg["rl"].get("calib_online", True)) and not is_graph
    calib_train_every = int(d_arg["rl"].get("calib_train_every", 5))
    block_logp = np.full(num_envs, np.nan)
    calib_buf = [[] for _ in range(num_envs)]
    calib_sel = [None] * num_envs  # None = not decided yet for the current episode
    calib_ep_count = np.zeros(num_envs, dtype=np.int64)

    def _start_block(i, o_single):
        block_start_obs[i] = o_single
        block_action[i], block_logp[i] = _compute_action(o_single)
        block_reward[i] = 0.0
        block_rep[i] = 0
        envs.step_send(i, block_action[i])

    # Continued run (--resume_warmup): no decision before the checkpoint's policy has arrived. Without this wait,
    # the first blocks would be played by the freshly initialised network.
    if d_arg["rl"].get("resume_warmup", 0) > 0:
        while not stop_event.is_set():
            try:
                actor_local.load_state_dict(actor_queue.get(timeout=1.0))
                print("[resume_warmup] actor: checkpoint policy loaded before the first decision", flush=True)
                break
            except queue.Empty:
                continue

    # Prime the pump: every live env gets its first block dispatched.
    for i in range(num_envs):
        if i in envs.dead_envs:
            continue
        _start_block(i, _obs_i(obs, i))

    while not stop_event.is_set():
        # Refresh the local policy (non-blocking) — same as batched actor.
        try:
            while True:
                new_params = actor_queue.get_nowait()
                try:
                    actor_local.load_state_dict(new_params)
                except Exception:
                    actor_local.load_state_dict(
                        {k: v.cpu() for k, v in new_params.items()}
                    )
        except queue.Empty:
            pass

        ready = envs.poll_ready(timeout=0.5)
        if not ready:
            continue

        batch_samples = []
        for i in ready:
            step_obs, reward, done, info = envs.recv_env(i)

            if i in envs.dead_envs or info.get("disabled", False):
                continue  # dead env: nothing to store or re-dispatch

            block_reward[i] += float(reward)
            block_rep[i] += 1
            episode_returns[i] += float(reward)

            block_done = done or (block_rep[i] >= action_repeat)

            if block_done:
                o = block_start_obs[i]
                no = _obs_single(step_obs)

                if info.get("train_test", "train") == "train":
                    d_buf, no_buf = _bootstrap_fix(
                        done,
                        info,
                        no,
                        d_arg["rl"].get("bootstrap_truncation", False),
                        conv=_obs_single,
                    )
                    batch_samples.append(
                        (o, block_action[i], float(block_reward[i]), no_buf, d_buf)
                    )

                local_step[0] += 1

                _calib_payload = None
                if calib_on:
                    _tt = info.get("train_test", "train")
                    if calib_sel[i] is None:
                        calib_sel[i] = (_tt == "test") or (
                            calib_train_every > 0 and calib_ep_count[i] % calib_train_every == 0
                        )
                    if calib_sel[i]:
                        calib_buf[i].append(
                            (block_start_obs[i], block_action[i], float(block_reward[i]), float(block_logp[i]))
                        )
                    if done:
                        _bl = calib_buf[i]
                        if calib_sel[i] and _bl and np.all(np.isfinite([b[3] for b in _bl])):
                            _calib_payload = {
                                "obs": np.stack([b[0] for b in _bl]),
                                "act": np.stack([b[1] for b in _bl]).astype(np.float32),
                                "rew": np.asarray([b[2] for b in _bl], dtype=np.float64),
                                "logp": np.asarray([b[3] for b in _bl], dtype=np.float64),
                                "truncated": bool(info.get("TimeLimit.truncated", False)),
                            }
                        calib_buf[i] = []
                        calib_sel[i] = None
                        calib_ep_count[i] += 1

                if done:
                    _emit_episode_stats(
                        stats_queue,
                        i,
                        info,
                        float(episode_returns[i]),
                        local_step[0],
                        begin_time,
                        calib_blocks=_calib_payload,
                    )
                    episode_returns[i] = 0.0

                # Start the next block from the env's current obs. The VecEnv
                # auto-resets on done, so step_obs already holds the fresh
                # first obs of the next episode when done is True.
                _start_block(i, no)
            else:
                # Continue the same block: re-send the held action.
                envs.step_send(i, block_action[i])

        if batch_samples:
            try:
                sample_queue.put_nowait(batch_samples)
            except queue.Full:
                pass

        # If literally every env is dead, rebuild the VecEnv (mirrors batched).
        if len(envs.dead_envs) >= num_envs:
            print("[AsyncActor] All envs dead — restarting VecEnv")
            try:
                envs.close()
            except Exception:
                pass
            del envs
            envs = vec_envs_async(d_arg)
            obs = envs.reset()
            num_envs = envs.num_envs
            episode_returns = np.zeros(num_envs, dtype=np.float64)
            block_action = [None] * num_envs
            block_start_obs = [None] * num_envs
            block_reward = np.zeros(num_envs, dtype=np.float64)
            block_rep = np.zeros(num_envs, dtype=np.int64)
            for i in range(num_envs):
                if i in envs.dead_envs:
                    continue
                _start_block(i, _obs_i(obs, i))

    try:
        envs.close()
    except Exception:
        pass


def _bootstrap_fix(done, info, no, enabled, conv=lambda x: x):
    """What to store as (done, next_obs) for one finished block.

    The SB3 worker reports done = terminated or truncated, and puts the
    observation before the auto-reset in info["terminal_observation"]. A
    time-limit truncation (info["TimeLimit.truncated"]) is not a terminal
    state, so with `enabled` the target keeps its bootstrap term and uses the
    true last observation. Anything else is stored exactly as before.
    """
    if enabled and done and info.get("TimeLimit.truncated", False):
        term = info.get("terminal_observation", None)
        if term is not None:
            return False, conv(term)
    return bool(done), no


def _emit_episode_stats(stats_queue, i, info, ep_ret, local_step, begin_time, calib_blocks=None):
    """Shared episode-stat emission (same dict shape the learner expects)."""
    train_test = info.get("train_test", "train")
    step_ep = info.get("step_episode", 0)
    type_mode = info.get("type_mode", "unknown")
    stat_entry = {
        "episode_return": ep_ret,
        "episode_length": int(step_ep),
        "step": int(local_step),
        "timestamp": time.time() - begin_time,
        "train_test": train_test,
        "type_mode": type_mode,
        "ic_threshold": float(info.get("ic_threshold", float("nan"))),
        "ic_band_frac": float(info.get("ic_band_frac", float("nan"))),
        "action_step_delta_mean": float(info.get("action_step_delta_mean", 0.0)),
        "action_step_delta_std": float(info.get("action_step_delta_std", 0.0)),
        "action_autocorr_lag1": float(info.get("action_autocorr_lag1", 0.0)),
    }
    if train_test == "test" and "q_calibration_data" in info:
        stat_entry["q_calibration_data"] = info["q_calibration_data"]
    if calib_blocks is not None:
        stat_entry["calib_blocks"] = calib_blocks
    try:
        stats_queue.put_nowait(stat_entry)
    except queue.Full:
        print(
            f"[ASYNC ACTOR] stats_queue FULL — dropping episode {train_test} "
            f"return={ep_ret:.3f} steps={step_ep}"
        )
    print(
        f"[ASYNC ACTOR] env{i} {train_test.upper()} | type={type_mode} | "
        f"return={ep_ret:.3f} | steps={step_ep}"
    )


def run_random_policy(d_arg, zero_dose=False):
    """Baseline: run a uniformly random policy, log episode stats, no learning.

    zero_dose=True (--mode zero, 2026-11-26): the same loop with the dose component of every action set to the low
    bound of the action space (no drug); the other components stay random and have no effect without drug. Both
    modes also write one line per finished episode to <output_dir>/episodes.csv (split, layout family, return,
    length, decisions so far), so the reference can be read without wandb."""
    policy_tag = "zero" if zero_dose else "random"
    device_str = (
        "cuda" if d_arg["simulation"]["cuda"] and torch.cuda.is_available() else "cpu"
    )
    print(f"[{policy_tag}] Running {policy_tag} policy baseline on {device_str}")

    envs = vec_envs(d_arg)
    obs = envs.reset()

    num_envs = envs.num_envs
    episode_returns = np.zeros(num_envs, dtype=np.float64)
    total_steps = d_arg["rl"]["total_timesteps"]
    local_step = 0

    # Sliding-window return trackers for plots
    return_buffers = {
        "train": deque(maxlen=50),
        "test": deque(maxlen=50),
    }

    output_dir = d_arg["model"]["output_dir"]
    writer = SummaryWriter(log_dir=output_dir)

    if d_arg["simulation"]["wandb_track"]:
        run = wandb.init(
            project=d_arg["wandb"]["project"] if "wandb" in d_arg else "SAC_ASYNC_TIP",
            name=f"{policy_tag.upper()}_{Path(output_dir).name}",
            config=d_arg,
        )

    os.makedirs(output_dir, exist_ok=True)
    ep_csv = open(os.path.join(output_dir, "episodes.csv"), "w")
    ep_csv.write("split,type_mode,return,length,decisions,dose_spent\n")
    dose_acc = np.zeros(num_envs, dtype=np.float64)  # drug spent per episode (info["dose_spent"] summed over steps)
    dose_low = float(np.asarray(envs.action_space.low).ravel()[0])

    pbar = tqdm(total=total_steps, dynamic_ncols=True)

    action_repeat = d_arg["rl"].get("action_repeat", 1)

    try:
        while local_step < total_steps:
            actions = np.array(
                [envs.action_space.sample() for _ in range(num_envs)],
                dtype=np.float32,
            )
            if zero_dose:  # component 0 is drug_1_dose in both action modes
                actions.reshape(num_envs, -1)[:, 0] = dose_low

            # Per-env action-repeat latching — same rationale as the SAC actor
            # loop: one env finishing must not truncate the repeat block for the
            # others (the VecEnv auto-resets on done, so continuing to step a
            # finished env would apply the held action to its new episode).
            accumulated_rewards = np.zeros(num_envs, dtype=np.float32)
            latched = np.zeros(num_envs, dtype=bool)
            lat_next_obs, lat_dones, lat_infos = None, None, None
            for _rep in range(action_repeat):
                step_obs, step_rewards, step_dones, step_infos = envs.step(actions)
                accumulated_rewards += step_rewards.astype(np.float32) * (~latched)
                for _i in np.where(~latched)[0]:
                    dose_acc[_i] += float(step_infos[_i].get("dose_spent", 0.0))
                if lat_next_obs is None:
                    if isinstance(step_obs, dict):
                        lat_next_obs = {k: v.copy() for k, v in step_obs.items()}
                    else:
                        lat_next_obs = np.array(step_obs).copy()
                    lat_dones = np.array(step_dones).copy()
                    lat_infos = list(step_infos)
                newly_done = np.asarray(step_dones) & (~latched)
                for i in np.where(newly_done)[0]:
                    if isinstance(step_obs, dict):
                        for k in lat_next_obs:
                            lat_next_obs[k][i] = step_obs[k][i]
                    else:
                        lat_next_obs[i] = step_obs[i]
                    lat_dones[i] = step_dones[i]
                    lat_infos[i] = step_infos[i]
                latched |= np.asarray(step_dones)
                still = ~latched
                if isinstance(step_obs, dict):
                    for k in lat_next_obs:
                        lat_next_obs[k][still] = step_obs[k][still]
                else:
                    lat_next_obs[still] = np.asarray(step_obs)[still]
                for i in np.where(still)[0]:
                    lat_infos[i] = step_infos[i]
                    lat_dones[i] = step_dones[i]
                if latched.all():
                    break
            next_obs, rewards, dones, infos = (
                lat_next_obs,
                accumulated_rewards,
                lat_dones,
                lat_infos,
            )

            active_mask = np.ones(num_envs, dtype=np.float64)
            for di in envs.dead_envs:
                active_mask[di] = 0.0
                episode_returns[di] = 0.0
            episode_returns += rewards.astype(np.float64) * active_mask
            local_step += num_envs - len(envs.dead_envs)

            for i in range(num_envs):
                if i in envs.dead_envs:
                    continue
                info = infos[i]
                if dones[i]:
                    split = info.get("train_test", "train")
                    typemode = info.get("type_mode", "unknown")
                    ep_ret = float(episode_returns[i])
                    ep_len = int(info.get("step_episode", 0))

                    a_delta_mean = float(info.get("action_step_delta_mean", 0.0))
                    a_delta_std = float(info.get("action_step_delta_std", 0.0))
                    a_autocorr = float(info.get("action_autocorr_lag1", 0.0))

                    return_buffers[split].append(ep_ret)

                    log_dict = {
                        f"charts/{split}_return_raw": ep_ret,
                        f"charts/{split}_{typemode}_return_raw": ep_ret,
                        f"charts/{split}_episode_length": ep_len,
                        f"charts/{split}_action_delta_mean": a_delta_mean,
                        f"charts/{split}_action_delta_std": a_delta_std,
                        f"charts/{split}_action_autocorr_lag1": a_autocorr,
                        f"charts/{split}_{typemode}_action_delta_mean": a_delta_mean,
                        f"charts/{split}_{typemode}_action_autocorr": a_autocorr,
                        f"charts/{split}_ic_threshold": float(
                            info.get("ic_threshold", float("nan"))
                        ),
                        f"charts/{split}_ic_band_frac": float(
                            info.get("ic_band_frac", float("nan"))
                        ),
                    }

                    buf = return_buffers[split]
                    if len(buf) >= 10:
                        log_dict[f"charts/{split}_return_mean"] = np.mean(buf)
                        log_dict[f"charts/{split}_return_std"] = np.std(buf)

                    if d_arg["simulation"]["wandb_track"]:
                        run.log(log_dict, step=local_step)
                    else:
                        for tag, val in log_dict.items():
                            writer.add_scalar(tag, val, local_step)
                    ep_csv.write(f"{split},{typemode},{ep_ret:.6f},{ep_len},{local_step},{dose_acc[i]:.6f}\n")
                    dose_acc[i] = 0.0
                    ep_csv.flush()
                    print(
                        f"[{policy_tag}] step={local_step}  ep_return={ep_ret:.3f}  "
                        f"ep_len={ep_len}  autocorr={a_autocorr:.3f}  mode={split}/{typemode}"
                    )
                    episode_returns[i] = 0.0

            obs = next_obs
            pbar.update(num_envs - len(envs.dead_envs))

    except KeyboardInterrupt:
        print(f"[{policy_tag}] Interrupted.")
    finally:
        ep_csv.close()
        pbar.close()
        envs.close()
        writer.close()
        if d_arg["simulation"]["wandb_track"]:
            wandb.finish()

        # ── Video compilation (deferred) ────────────────────────
        # After random policy completes, compile pending videos with:
        #   python PhysiCell/video_maker.py --base-dir PhysiCell/data


def run_heuristic_policy(d_arg):
    """Baseline: macrophage-aware rule-based policy (Stage 4), no learning.

    Structurally identical to run_random_policy — same VecEnv, same per-env
    action-repeat latching, same episode logging — but instead of sampling a
    random action it asks each env for its ground-truth heuristic action
    (inject a fixed dose at the tumour-adjacent M2-macrophage centroid; see
    PhysiCellModel.get_heuristic_action). The heuristic is computed INSIDE each
    env subprocess (via env_method) where the live `physicell` state and
    df_alive are available.
    """
    device_str = (
        "cuda" if d_arg["simulation"]["cuda"] and torch.cuda.is_available() else "cpu"
    )
    radius = d_arg["rl"].get("heuristic_radius", 10.0)
    dose = d_arg["rl"].get("heuristic_dose", 0.5)
    print(
        f"[heuristic] macrophage-aware baseline on {device_str} "
        f"(radius={radius} um, dose={dose})"
    )

    envs = vec_envs(d_arg)
    envs.reset()

    num_envs = envs.num_envs
    episode_returns = np.zeros(num_envs, dtype=np.float64)
    total_steps = d_arg["rl"]["total_timesteps"]
    local_step = 0

    return_buffers = {"train": deque(maxlen=50), "test": deque(maxlen=50)}

    output_dir = d_arg["model"]["output_dir"]
    writer = SummaryWriter(log_dir=output_dir)

    if d_arg["simulation"]["wandb_track"]:
        run = wandb.init(
            project=d_arg["wandb"]["project"] if "wandb" in d_arg else "SAC_ASYNC_TIP",
            name=Path(output_dir).name,
            config=d_arg,
        )

    pbar = tqdm(total=total_steps, dynamic_ncols=True)
    action_repeat = d_arg["rl"].get("action_repeat", 1)

    def _heuristic_actions():
        """Query every live env for its current heuristic action → (num_envs,4)."""
        per_env = envs.env_method("get_heuristic_action", radius, dose)
        acts = np.zeros((num_envs, 4), dtype=np.float32)
        # env_method skips dead envs; map results back onto live indices in order
        live = [i for i in range(num_envs) if i not in envs.dead_envs]
        for slot, i in enumerate(live):
            if slot < len(per_env) and per_env[slot] is not None:
                acts[i] = np.asarray(per_env[slot], dtype=np.float32)
        return acts

    try:
        while local_step < total_steps:
            actions = _heuristic_actions()

            # Per-env action-repeat latching — identical rationale to the random
            # and SAC actor loops (a finished env must not have the held action
            # applied to its freshly auto-reset episode).
            accumulated_rewards = np.zeros(num_envs, dtype=np.float32)
            latched = np.zeros(num_envs, dtype=bool)
            lat_next_obs, lat_dones, lat_infos = None, None, None
            for _rep in range(action_repeat):
                step_obs, step_rewards, step_dones, step_infos = envs.step(actions)
                accumulated_rewards += step_rewards.astype(np.float32) * (~latched)
                if lat_next_obs is None:
                    if isinstance(step_obs, dict):
                        lat_next_obs = {k: v.copy() for k, v in step_obs.items()}
                    else:
                        lat_next_obs = np.array(step_obs).copy()
                    lat_dones = np.array(step_dones).copy()
                    lat_infos = list(step_infos)
                newly_done = np.asarray(step_dones) & (~latched)
                for i in np.where(newly_done)[0]:
                    if isinstance(step_obs, dict):
                        for k in lat_next_obs:
                            lat_next_obs[k][i] = step_obs[k][i]
                    else:
                        lat_next_obs[i] = step_obs[i]
                    lat_dones[i] = step_dones[i]
                    lat_infos[i] = step_infos[i]
                latched |= np.asarray(step_dones)
                still = ~latched
                if isinstance(step_obs, dict):
                    for k in lat_next_obs:
                        lat_next_obs[k][still] = step_obs[k][still]
                else:
                    lat_next_obs[still] = np.asarray(step_obs)[still]
                for i in np.where(still)[0]:
                    lat_infos[i] = step_infos[i]
                    lat_dones[i] = step_dones[i]
                if latched.all():
                    break
                # re-aim for the next repeat only if we are NOT latching actions
                # across the repeat block; here we hold the action for the whole
                # block (matching random baseline), so no re-query.
            rewards, dones, infos = accumulated_rewards, lat_dones, lat_infos

            active_mask = np.ones(num_envs, dtype=np.float64)
            for di in envs.dead_envs:
                active_mask[di] = 0.0
                episode_returns[di] = 0.0
            episode_returns += rewards.astype(np.float64) * active_mask
            local_step += num_envs - len(envs.dead_envs)

            for i in range(num_envs):
                if i in envs.dead_envs:
                    continue
                info = infos[i]
                if dones[i]:
                    split = info.get("train_test", "train")
                    typemode = info.get("type_mode", "unknown")
                    ep_ret = float(episode_returns[i])
                    ep_len = int(info.get("step_episode", 0))
                    a_autocorr = float(info.get("action_autocorr_lag1", 0.0))

                    return_buffers[split].append(ep_ret)
                    log_dict = {
                        f"charts/{split}_return_raw": ep_ret,
                        f"charts/{split}_{typemode}_return_raw": ep_ret,
                        f"charts/{split}_episode_length": ep_len,
                        f"charts/{split}_action_autocorr_lag1": a_autocorr,
                        f"charts/{split}_{typemode}_action_autocorr": a_autocorr,
                        f"charts/{split}_ic_threshold": float(
                            info.get("ic_threshold", float("nan"))
                        ),
                        f"charts/{split}_ic_band_frac": float(
                            info.get("ic_band_frac", float("nan"))
                        ),
                    }
                    buf = return_buffers[split]
                    if len(buf) >= 10:
                        log_dict[f"charts/{split}_return_mean"] = np.mean(buf)
                        log_dict[f"charts/{split}_return_std"] = np.std(buf)

                    if d_arg["simulation"]["wandb_track"]:
                        run.log(log_dict, step=local_step)
                    else:
                        for tag, val in log_dict.items():
                            writer.add_scalar(tag, val, local_step)
                    print(
                        f"[heuristic] step={local_step}  ep_return={ep_ret:.3f}  "
                        f"ep_len={ep_len}  mode={split}/{typemode}"
                    )
                    episode_returns[i] = 0.0

            pbar.update(num_envs - len(envs.dead_envs))

    except KeyboardInterrupt:
        print("[heuristic] Interrupted.")
    finally:
        pbar.close()
        envs.close()
        writer.close()
        if d_arg["simulation"]["wandb_track"]:
            wandb.finish()


def run_async_sac(d_arg):
    # ── Sliding-window return trackers ──────────────────────────
    return_buffers = {
        "train": deque(maxlen=50),
        "test": deque(maxlen=50),
    }

    device = torch.device(
        "cuda" if d_arg["simulation"]["cuda"] and torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    seed = d_arg["simulation"]["seed"] or 0
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # ── Queues — same as your original ─────────────────────────
    actor_queue = mp.Queue(maxsize=5)
    sample_queue = mp.Queue(maxsize=10_000)
    stats_queue = mp.Queue(maxsize=500)  # increased from 100 to handle episode bursts
    env_info_queue = mp.Queue(maxsize=1)
    stop_event = mp.Event()

    # Select batched vs asynchronous env collection. Async keeps every worker
    # busy (no lock-step barrier) and is the recommended path for many
    # single-threaded PhysiCell envs; batched is the original behavior.
    _actor_target = (
        actor_process_async if d_arg["rl"].get("async_actor", False) else actor_process
    )
    print(f"[CONFIG] actor collection = {_actor_target.__name__}")

    actor_proc = mp.Process(
        target=_actor_target,
        args=(
            actor_queue,
            sample_queue,
            stats_queue,
            d_arg,
            stop_event,
            env_info_queue,
        ),
        daemon=False,
    )
    actor_proc.start()
    d_arg_env = env_info_queue.get()  # blocks until actor sends
    d_arg["env"] = d_arg_env

    rb = ReplayBuffer(
        state_dim=d_arg_env["observation_space_shape"],
        action_dim=d_arg_env["action_space_shape"],
        device=device,
        buffer_size=d_arg["rl"]["buffer_size"],
        batch_size=d_arg["rl"]["batch_size"],
        state_type=d_arg_env["observation_space_dtype"],
        is_graph=d_arg_env["is_graph"],
        store_on_gpu=d_arg["rl"].get("rb_on_gpu", False),
    )

    actor = Actor(d_arg_env, d_arg["neural_architecture_image"]).to(device)
    qf1 = QNetwork(d_arg_env, d_arg["neural_architecture_image"]).to(device)
    qf2 = QNetwork(d_arg_env, d_arg["neural_architecture_image"]).to(device)

    if d_arg_env["is_graph"]:
        dummy_graph = Data(
            x=torch.zeros((1, d_arg_env["node_feature_dim"]), dtype=torch.float32),
            edge_index=torch.zeros((2, 1), dtype=torch.long),
            edge_attr=torch.zeros((1, 1), dtype=torch.float32),
        )
        dummy_state = Batch.from_data_list([dummy_graph]).to(device)
    else:
        dummy_state = torch.zeros(
            (1, *d_arg_env["observation_space_shape"]),
            device=device,
            dtype=torch.float32,
        )

    with torch.no_grad():
        actions_tensor, _, _ = actor.get_action(dummy_state)
        _ = qf1(dummy_state, actions_tensor)
        _ = qf2(dummy_state, actions_tensor)

    qf1_target = deepcopy(qf1).to(device)
    qf2_target = deepcopy(qf2).to(device)

    _qparams = list(qf1.parameters()) + list(qf2.parameters())
    if d_arg["rl"].get("q_weight_decay", 0.0) > 0:
        q_optimizer = optim.AdamW(
            _qparams, lr=d_arg["rl"]["q_lr"],
            weight_decay=d_arg["rl"]["q_weight_decay"],
        )
    else:
        q_optimizer = optim.Adam(_qparams, lr=d_arg["rl"]["q_lr"])
    actor_optimizer = optim.Adam(actor.parameters(), lr=d_arg["rl"]["policy_lr"])

    if d_arg["rl"]["autotune"]:
        target_entropy = -float(np.prod(d_arg_env["action_space_shape"]))
        log_alpha = torch.full(
            (1,),
            float(np.log(d_arg["rl"].get("alpha_init", 1.0))),
            requires_grad=True,
            device=device,
        )
        alpha_optim = optim.Adam([log_alpha], lr=3e-4)
        alpha = log_alpha.exp().item()
    else:
        alpha = float(d_arg["rl"]["alpha"])

    # ── Optional: resume from checkpoint ───────────────────────
    # All modules and optimizers are now materialized (dummy forward done,
    # optimizers built), so loading state dicts will not collide with
    # LazyLinear initialization.
    resume_grad_steps = 0
    resume_path = d_arg["rl"].get("resume_path", None)
    if resume_path:
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"--resume path does not exist: {resume_path}")
        print(f"[checkpoint] resuming from {resume_path}")
        state = torch.load(resume_path, map_location=device, weights_only=False)

        actor.load_state_dict(state["actor"])
        qf1.load_state_dict(state["qf1"])
        qf2.load_state_dict(state["qf2"])
        qf1_target.load_state_dict(state["qf1_target"])
        qf2_target.load_state_dict(state["qf2_target"])
        actor_optimizer.load_state_dict(state["actor_optimizer"])
        q_optimizer.load_state_dict(state["q_optimizer"])

        if d_arg["rl"]["autotune"] and "log_alpha" in state:
            with torch.no_grad():
                log_alpha.copy_(state["log_alpha"].to(device))
            alpha_optim.load_state_dict(state["alpha_optim"])
            alpha = log_alpha.exp().item()

        resume_grad_steps = int(state.get("grad_steps", 0))
        print(
            f"[checkpoint] resumed at grad_steps={resume_grad_steps}, "
            f"drained={state.get('drained', 0)}"
        )

    # send initial policy to actor
    try:
        actor_queue.put_nowait(
            {k: v.detach().cpu() for k, v in actor.state_dict().items()}
        )
    except queue.Full:
        actor_queue.put({k: v.detach().cpu() for k, v in actor.state_dict().items()})

    output_dir = d_arg["model"]["output_dir"]
    writer = SummaryWriter(log_dir=output_dir)

    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_frequency = d_arg["rl"].get("checkpoint_frequency", 5_000)

    def save_checkpoint(tag: str, step: int, also_latest: bool = True):
        path = os.path.join(ckpt_dir, f"sac_{tag}.pt")
        state = {
            "actor": actor.state_dict(),
            "qf1": qf1.state_dict(),
            "qf2": qf2.state_dict(),
            "qf1_target": qf1_target.state_dict(),
            "qf2_target": qf2_target.state_dict(),
            "actor_optimizer": actor_optimizer.state_dict(),
            "q_optimizer": q_optimizer.state_dict(),
            "grad_steps": step,
            "drained": drained,
            "d_arg_env": d_arg_env,
            "config": d_arg,
        }
        if d_arg["rl"]["autotune"]:
            state["log_alpha"] = log_alpha.detach().cpu()
            state["alpha_optim"] = alpha_optim.state_dict()
        # Atomic write: save to a temp file then rename, so a crash
        # mid-torch.save (OOM/SIGKILL/disk-full) can never leave a
        # truncated .pt in place of a good one.
        tmp = path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, path)
        # Always keep a rolling "latest" so there is a recent recoverable
        # checkpoint even if the process is killed before a clean exit.
        if also_latest:
            latest = os.path.join(ckpt_dir, "sac_latest.pt")
            tmp_latest = latest + ".tmp"
            torch.save(state, tmp_latest)
            os.replace(tmp_latest, latest)
        return path

    if d_arg["simulation"]["wandb_track"]:
        project_name = (
            d_arg["wandb"]["project"] if "wandb" in d_arg else "SAC_ASYNC_TIP"
        )
        print(f"[W&B INIT] project={project_name} | name={Path(output_dir).name}")
        try:
            run = wandb.init(
                project=project_name,
                name=Path(output_dir).name,
                config=d_arg,
            )
            # Define X-axis for all charts/* metrics
            run.define_metric("charts/*", step_metric="samples_drained")
            print(f"[W&B INIT] SUCCESS — run_id={run.id}")
        except Exception as e:
            print(f"[W&B INIT] FAILED: {e}")
            # The actor subprocess is already running; tear it down before we
            # re-raise, otherwise it is orphaned (holding envs/GPU) since this
            # failure happens before the training try/finally.
            stop_event.set()
            actor_proc.join(timeout=5.0)
            if actor_proc.is_alive():
                actor_proc.terminate()
            raise

    tau = d_arg["rl"]["tau"]
    import math
    _rs = None  # reward scale, fitted/read at the first gradient update
    total_timesteps = d_arg["rl"]["total_timesteps"]
    learning_starts = d_arg["rl"]["learning_starts"]
    batch_size = d_arg["rl"]["batch_size"]

    # ------------------------------------------------------------------
    # FIX: drain thread
    # Root cause of the freeze: in the original code draining and gradient
    # steps were sequential. During GPU compute the sample_queue filled up
    # and put_nowait silently dropped all new batches → drained stopped
    # incrementing → tqdm appeared frozen → actor had nowhere to put data.
    #
    # Solution: move draining to a background thread so the queue is
    # always emptied regardless of what the GPU is doing.
    # Only two lines touch the ReplayBuffer (add/sample) so a simple
    # threading.Lock() is sufficient — it is never held during GPU compute.
    # ------------------------------------------------------------------
    drained = 0
    drain_lock = threading.Lock()
    drain_done = threading.Event()

    def drain_worker():
        nonlocal drained
        while not drain_done.is_set():
            local = []
            # small blocking get so we don't busy-spin
            try:
                first = sample_queue.get(timeout=0.01)
                local.extend(first if isinstance(first, list) else [first])
            except queue.Empty:
                continue
            # drain the rest without blocking
            while True:
                try:
                    item = sample_queue.get_nowait()
                    local.extend(item if isinstance(item, list) else [item])
                except queue.Empty:
                    break
            if local:
                with drain_lock:
                    rb.add_batch(local)
                    drained += len(local)

    drain_thread = threading.Thread(target=drain_worker, daemon=True)
    drain_thread.start()

    # ── Training loop ───────────────────────────────────────────
    # Initialise before the try so the finally block can always reference it,
    # even if an exception fires on the first loop-setup statement.
    grad_steps = resume_grad_steps
    try:
        print("Starting training loop...")
        print(
            f"[CONFIG] total_timesteps={total_timesteps} learning_starts={learning_starts} "
            f"batch_size={batch_size} freq_test={d_arg['wrapper']['frequence_episode_test']}"
        )
        pbar = tqdm(total=total_timesteps, dynamic_ncols=True)
        _prev_drained = 0
        _grad_budget = 0.0
        _warmup_open = d_arg["rl"].get("resume_warmup", 0) > 0
        _episode_count = {}
        # Track the last grad_step at which we checkpointed so the periodic
        # save triggers on *crossing* a multiple of ckpt_frequency rather than
        # landing exactly on one — the batched inner loop advances grad_steps
        # in chunks and would otherwise skip over exact multiples.
        _last_ckpt_step = resume_grad_steps
        _obs_stats_done = False

        # ── Exact calibration of the critic on one played episode (critic study, 2026-11-22) ──
        # Q1(s_t, a_t) at each decision block against the soft return G_t of calib.py, built from the
        # rewards, the log-probabilities of the sampled actions and the CURRENT alpha. The raw arrays go
        # to <output_dir>/calib/*.npz so any convention can be recomputed offline; vector observations
        # are saved too (aliasing analysis), images are not (2.6 MB per episode).
        calib_dir = os.path.join(output_dir, "calib")
        _graph_obs = "graph" in d_arg["model"]["observation_mode"]  # graph observations are not scored
        _calib_n = [0]

        def calibrate_stat(stat, cb, split, tag):
            gamma_c = float(d_arg["rl"]["gamma"])
            a_now = float(log_alpha.exp().item()) if d_arg["rl"]["autotune"] else float(d_arg["rl"]["alpha"])
            rs = float(_rs or 1.0)  # Q is in scaled reward units when --reward_scale is on
            qf1.eval()
            qf2.eval()
            try:
                q1, q2 = calib.q_values(qf1, qf2, cb["obs"], cb["act"], device)
            finally:
                qf1.train()
                qf2.train()
            r = cb["rew"] * rs
            G = calib.soft_return(r, cb["logp"], a_now, gamma_c)
            sm = calib.episode_summary(q1, q2, G)
            os.makedirs(calib_dir, exist_ok=True)
            _calib_n[0] += 1
            arrays = dict(
                q1=q1, q2=q2, G=G, r=r, logp=cb["logp"], t=np.arange(len(G)), alpha=a_now, gamma=gamma_c,
                reward_scale=rs, split=split, tag=tag, type_mode=str(stat.get("type_mode", "")),
                truncated=bool(cb["truncated"]), drained=int(drained), grad_steps=int(grad_steps),
                episode_return=float(stat["episode_return"]),
            )
            if cb["obs"].ndim == 2:
                arrays["obs"] = cb["obs"].astype(np.float32)
            np.savez_compressed(
                os.path.join(calib_dir, f"{tag}_{split}_{int(drained):08d}_{_calib_n[0]:05d}.npz"), **arrays
            )
            return {
                f"charts/{tag}_{split}_bias_q1": sm["bias_q1"],
                f"charts/{tag}_{split}_bias_qmin": sm["bias_qmin"],
            }

        while drained < total_timesteps:
            pbar.update(drained - pbar.n)
            pbar.set_postfix(
                {
                    "rb": rb.size,
                    "drained": drained,
                    "stats_q": stats_queue.qsize(),
                    "grads": grad_steps,
                },
                refresh=True,
            )

            # DEBUG: periodic summary every 50k samples
            if drained > 0 and drained % 50_000 == 0 and drained != _prev_drained:
                n_train = len(return_buffers["train"])
                n_test = len(return_buffers["test"])
                print(
                    f"\n[DEBUG] drained={drained:6d} | train_eps={n_train:3d} | test_eps={n_test:3d} | "
                    f"sample_rate={(drained - _prev_drained) / 50_000:.2f}x"
                )

            # ── PRIORITY: Drain stats_queue completely before any other computation ──
            # This ensures episode stats are processed ASAP, not blocked by GPU compute
            stats_processed = 0
            while not stats_queue.empty():
                try:
                    stat = stats_queue.get_nowait()
                except queue.Empty:
                    break
                stats_processed += 1

                split = stat["train_test"]
                typemode = stat.get("type_mode", "unknown")
                ep_return = stat["episode_return"]
                ep_length = stat.get("episode_length", 0)

                return_buffers[split].append(ep_return)

                # DEBUG: print episode completion info
                print(
                    f"[EPISODE] {split.upper()} | type={typemode} | return={ep_return:.3f} | steps={ep_length} | "
                    f"buf_size={len(return_buffers[split])} | drained={drained}"
                )

                a_delta_mean = stat.get("action_step_delta_mean", 0.0)
                a_delta_std = stat.get("action_step_delta_std", 0.0)
                a_autocorr = stat.get("action_autocorr_lag1", 0.0)

                # Primary metrics for paper plots
                log_dict = {
                    "samples_drained": drained,  # Track environment steps (visible in W&B)
                }

                # Rolling statistics (MAIN PLOT for paper: X=samples_drained, Y=return_mean)
                buf = return_buffers[split]
                if len(buf) >= 5:
                    log_dict[f"charts/{split}_return_mean"] = np.mean(buf)

                # Raw episode return (optional, for reference)
                log_dict[f"charts/{split}_return_raw"] = ep_return



                # ── Q-value calibration (test episodes only) ─────────
                q_calib = stat.get("q_calibration_data", None)
                if q_calib is not None and split == "test":
                    gamma = d_arg["rl"]["gamma"]
                    rewards_ep = np.array(
                        [s["reward"] for s in q_calib], dtype=np.float32
                    )
                    T = len(rewards_ep)
                    # discounted MC return from each step t
                    mc_returns = np.zeros(T, dtype=np.float32)
                    running = 0.0
                    for t in reversed(range(T)):
                        running = rewards_ep[t] + gamma * running
                        mc_returns[t] = running * (_rs or 1.0)  # Q is in scaled units

                    is_graph = d_arg_env["is_graph"]
                    q_errors = []
                    qf1.eval()
                    qf2.eval()
                    with torch.no_grad():
                        for t, step_data in enumerate(q_calib):
                            obs_t = step_data["obs"]
                            act_t = step_data["action"]
                            if is_graph:
                                obs_t = {
                                    k: np.expand_dims(v, 0) for k, v in obs_t.items()
                                }
                                s = obs_to_pyg(obs_t, device)
                            else:
                                s = torch.tensor(
                                    obs_t, dtype=torch.float32, device=device
                                ).unsqueeze(0)
                            a = torch.tensor(
                                act_t, dtype=torch.float32, device=device
                            ).unsqueeze(0)
                            q_pred = torch.min(qf1(s, a), qf2(s, a)).item()
                            q_errors.append(q_pred - float(mc_returns[t]))
                    qf1.train()
                    qf2.train()

                    q_errors = np.array(q_errors)
                    log_dict["charts/test_q_bias"] = float(
                        np.mean(q_errors)
                    )  # + = overestimate

                _cb = stat.get("calib_blocks", None)
                if _cb is not None and not _graph_obs:
                    try:
                        log_dict.update(calibrate_stat(stat, _cb, split, "calib"))
                    except Exception as _e:  # a calibration failure must never stop the training
                        print(f"[calib] skipped one episode: {_e!r}")

                if d_arg["simulation"]["wandb_track"]:
                    run.log(log_dict, step=drained)
                    print(f"[W&B] Logged {len(log_dict)} metrics at drained={drained}")
                else:
                    for tag, value in log_dict.items():
                        writer.add_scalar(tag, value, drained)
                    print(f"[TB] Logged {len(log_dict)} metrics at drained={drained}")

            # ── Wait for enough samples ──────────────────────────
            if drained < max(learning_starts, batch_size):
                time.sleep(0.01)
                continue

            # ── Vector inputs: print their scale once, fit the standardisation ──
            # The table is printed whether or not --standardise_obs is set, so a
            # baseline run also shows the scale of every input feature. The
            # statistics come from the warm-up transitions already in the
            # buffer. They live in buffers of the encoders, so the actor copy
            # receives them through the usual state_dict push.
            if (
                not _obs_stats_done
                and not rb.is_image
                and not d_arg_env["is_graph"]
            ):
                with drain_lock:
                    _n = rb.size
                    _s = torch.as_tensor(rb.state[:_n]).cpu().float()
                _mean = _s.mean(0)
                _std = _s.std(0)
                _lo = _s.min(0).values
                _hi = _s.max(0).values
                print(f"[obs_stats] {_n} warm-up transitions, {_s.shape[1]} features")
                print("[obs_stats] idx      mean       std       min       max")
                for _j in range(_s.shape[1]):
                    print(
                        f"[obs_stats] {_j:3d} {_mean[_j]:9.3g} {_std[_j]:9.3g} "
                        f"{_lo[_j]:9.3g} {_hi[_j]:9.3g}"
                    )
                if d_arg["rl"].get("standardise_obs", False):
                    _std = _std.clamp_min(1e-2).to(device)
                    _mean = _mean.to(device)
                    for _m in (actor, qf1, qf2, qf1_target, qf2_target):
                        if getattr(_m.feature_extractor, "standardise", False):
                            _m.feature_extractor.set_obs_stats(_mean, _std)
                    print("[standardise_obs] fitted on the warm-up transitions")
                _obs_stats_done = True

            # ── Pace grad steps to drained (UTD = grad_utd) ──────
            # Accumulate budget so the outer loop spinning faster than
            # the drain thread never loses fractional credits.
            grad_utd = d_arg["rl"].get("grad_utd", 2.0)
            if _warmup_open:
                # continued run: the warm-up decisions only fill the buffer, they earn no gradient step
                _warmup_open = False
                _prev_drained = drained
                print(
                    f"[resume_warmup] learner: {rb.size} transitions of the checkpoint policy in the buffer, "
                    f"learning starts at drained={drained}, grad_steps={grad_steps}",
                    flush=True,
                )
            _grad_budget += (drained - _prev_drained) * grad_utd
            _prev_drained = drained
            if _grad_budget < 1.0:
                time.sleep(0.001)
                continue
            n_updates = min(int(_grad_budget), d_arg["rl"]["num_loops"])
            _grad_budget -= n_updates

            # ── Gradient updates ─────────────────────────────────
            for _ in range(n_updates):
                with drain_lock:
                    if rb.size < batch_size:
                        break
                    batch = rb.sample()

                next_state = batch["next_state"]
                state = batch["state"]
                _sh = d_arg["rl"].get("aug_shift", 0)
                if _sh > 0 and state.dim() == 4:  # DrQ random shift (images only)
                    state = _random_shift(state, _sh)
                    next_state = _random_shift(next_state, _sh)
                if d_arg["rl"].get("q_lr_decay", False):
                    _f = 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, drained / total_timesteps)))
                    for _g in q_optimizer.param_groups:
                        _g["lr"] = d_arg["rl"]["q_lr"] * _f
                action = batch["action"]
                done = batch["done"]
                reward = batch["reward"]
                if _rs is None:
                    _rm = str(d_arg["rl"].get("reward_scale", "0"))
                    if _rm == "auto":
                        with drain_lock:
                            _rr = torch.cat([rb.sample()["reward"].flatten() for _ in range(10)])
                        _rs = 1.0 / max(_rr.std().item(), 1e-6)
                        print(f"[reward_scale] auto: std(r)={1.0/_rs:.4g} -> scale {_rs:.4g}")
                    else:
                        _rs = float(_rm) if float(_rm) > 0 else 1.0
                        print(f"[reward_scale] fixed {_rs:.4g}")
                reward = reward * _rs

                with torch.no_grad():
                    next_actions, next_log_pi, _ = actor.get_action(next_state)
                    q1_next = qf1_target(next_state, next_actions)
                    q2_next = qf2_target(next_state, next_actions)
                    min_q_next = torch.min(q1_next, q2_next) - alpha * next_log_pi
                    next_q = (
                        reward.flatten()
                        + (1 - done.flatten())
                        * d_arg["rl"]["gamma"]
                        * min_q_next.squeeze()
                    )

                q1 = qf1(state, action).view(-1)
                q2 = qf2(state, action).view(-1)
                # qf1_loss and qf2_loss stay the squared error: they are what is
                # logged, so the TD curves remain comparable with earlier runs.
                qf1_loss = F.mse_loss(q1, next_q)
                qf2_loss = F.mse_loss(q2, next_q)
                if d_arg["rl"].get("huber", False):
                    qf_loss = F.smooth_l1_loss(q1, next_q) + F.smooth_l1_loss(
                        q2, next_q
                    )
                else:
                    qf_loss = qf1_loss + qf2_loss

                q_optimizer.zero_grad()
                qf_loss.backward()
                # max_norm = inf measures the gradient norm without clipping it
                _gc = d_arg["rl"].get("grad_clip", 0.0)
                qf_grad_norm = torch.nn.utils.clip_grad_norm_(
                    list(qf1.parameters()) + list(qf2.parameters()),
                    _gc if _gc > 0 else float("inf"),
                )
                q_optimizer.step()
                grad_steps += 1

                if grad_steps % d_arg["rl"]["policy_frequency"] == 0:
                    for _ in range(d_arg["rl"]["policy_frequency"]):
                        actions_pi, log_pi, _ = actor.get_action(state)
                        q1_pi = qf1(state, actions_pi)
                        q2_pi = qf2(state, actions_pi)
                        actor_loss = (alpha * log_pi - torch.min(q1_pi, q2_pi)).mean()

                        actor_optimizer.zero_grad()
                        actor_loss.backward()
                        actor_optimizer.step()

                        if d_arg["rl"]["autotune"]:
                            alpha_loss = (
                                -log_alpha.exp() * (log_pi + target_entropy).detach()
                            ).mean()
                            alpha_optim.zero_grad()
                            alpha_loss.backward()
                            alpha_optim.step()
                            alpha = log_alpha.exp().item()

                if grad_steps % d_arg["rl"]["target_network_frequency"] == 0:
                    for param, target_param in zip(
                        qf1.parameters(), qf1_target.parameters()
                    ):
                        target_param.data.copy_(
                            tau * param.data + (1.0 - tau) * target_param.data
                        )
                    for param, target_param in zip(
                        qf2.parameters(), qf2_target.parameters()
                    ):
                        target_param.data.copy_(
                            tau * param.data + (1.0 - tau) * target_param.data
                        )

                if grad_steps % 500 == 0 and d_arg["simulation"]["wandb_track"]:
                    with torch.no_grad():
                        _td2 = (q1 - next_q).pow(2)
                        _dm = done.flatten() > 0.5
                        _, _lp, _ = actor.get_action(state)
                        _extra = {
                            "charts/q1_mean": q1.mean().item(),
                            # with q1_mean gives the batch bias e_bar = q1_mean - target_mean, hence the split of
                            # qf1_loss_norm into 1 - EV and the bias share e_bar^2 / var(target)
                            "charts/target_mean": next_q.mean().item(),
                            "charts/target_std": next_q.std().item(),
                            "charts/qf_grad_norm": float(qf_grad_norm),
                            "charts/entropy": (-_lp).mean().item(),
                        }
                        if _dm.any():
                            _extra["charts/td_rmse_done"] = (
                                _td2[_dm].mean().sqrt().item()
                            )
                        # Scale-free fit of the critic. The squared TD loss grows with the
                        # spread of the targets as the policy improves, so it cannot show
                        # the fit by itself. qf1_loss_norm = qf1_loss / var(target), the
                        # unexplained fraction of the target variance (1 - R^2).
                        _tvar = next_q.var().item()
                        if _tvar > 0:
                            _extra["charts/qf1_loss_norm"] = qf1_loss.item() / _tvar
                            # rel_td = TD error / target spread = sqrt(qf1_loss_norm)
                            _extra["charts/rel_td"] = (qf1_loss.item() / _tvar) ** 0.5
                    run.log(
                        {
                            "charts/qf1_loss": qf1_loss.item(),
                            "charts/alpha": alpha,
                            **_extra,
                        },
                        step=drained,
                    )

                if grad_steps > 0 and (grad_steps // ckpt_frequency) > (
                    _last_ckpt_step // ckpt_frequency
                ):
                    _last_ckpt_step = grad_steps
                    path = save_checkpoint(f"step{grad_steps:08d}", grad_steps)
                    print(f"[checkpoint] saved {path}")

            # ── Push policy to actor ─────────────────────────────
            # adaptive frequency: more often early in training
            sync_freq = 16 if grad_steps < 1_000 else 64
            if grad_steps % sync_freq == 0:
                try:
                    actor_queue.put_nowait(
                        {k: v.detach().cpu() for k, v in actor.state_dict().items()}
                    )
                except queue.Full:
                    pass

        # ── Final calibration phase (critic study): networks frozen, no gradient step ──────────────
        # The actor receives the final policy once; episodes that started before it did are discarded
        # (heuristic: `final_calib_discard_s` seconds). Then the next episodes of each split are scored
        # with the final critic, until `final_calib_episodes` per split or `final_calib_minutes`.
        _n_final = int(d_arg["rl"].get("final_calib_episodes", 0))
        if _n_final > 0 and not _graph_obs and d_arg["rl"].get("async_actor", False):
            _msg = f"[calib] final phase: {_n_final} episodes per split, cap {d_arg['rl'].get('final_calib_minutes', 30)} min"
            print(_msg)
            _final_state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
            for _try in range(2):
                try:
                    actor_queue.put_nowait(_final_state)
                    break
                except queue.Full:
                    try:
                        actor_queue.get_nowait()
                    except queue.Empty:
                        pass
            _t0 = time.time()
            _t_end = _t0 + 60.0 * float(d_arg["rl"].get("final_calib_minutes", 30))
            _t_keep = _t0 + float(d_arg["rl"].get("final_calib_discard_s", 120))
            _cnt = {"train": 0, "test": 0}
            while time.time() < _t_end and min(_cnt.values()) < _n_final:
                try:
                    stat = stats_queue.get(timeout=2.0)
                except queue.Empty:
                    continue
                _cb = stat.get("calib_blocks", None)
                _sp = stat["train_test"]
                if _cb is None or time.time() < _t_keep or _cnt.get(_sp, _n_final) >= _n_final:
                    continue
                try:
                    _out = calibrate_stat(stat, _cb, _sp, "final")
                except Exception as _e:
                    print(f"[calib] final episode skipped: {_e!r}")
                    continue
                _cnt[_sp] += 1
                if d_arg["simulation"]["wandb_track"]:
                    run.log(_out, step=drained)
            print(f"[calib] final phase done: {_cnt} episodes scored in {time.time() - _t0:.0f} s")

    except KeyboardInterrupt:
        print("Interrupted by user — shutting down.")

    finally:
        try:
            path = save_checkpoint("final", grad_steps)
            print(f"[checkpoint] final weights saved to {path}")
        except Exception as e:
            print(f"[checkpoint] failed to save final weights: {e}")

        drain_done.set()
        drain_thread.join(timeout=3.0)
        stop_event.set()
        actor_proc.join(timeout=5.0)
        if actor_proc.is_alive():
            actor_proc.terminate()
            actor_proc.join(timeout=1.0)
        writer.close()
        if d_arg["simulation"]["wandb_track"]:
            wandb.finish()

        # ── Video compilation (deferred) ────────────────────────
        # The wrapper in the actor subprocess has queued pending videos
        # during training. They're not accessible here since they're in a
        # subprocess. Instead, compile them post-training with video_maker.py:
        #
        #   python PhysiCell/video_maker.py --base-dir PhysiCell/data
        #
        # This processes both deferred frames/ and legacy SVG snapshots.
        # It's parallelizable and runs outside the training loop.


# --------------------------------------------------------------
# Entry point
# --------------------------------------------------------------
if __name__ == "__main__":
    print("Starting asynchronous SAC for PhysiGym...")

    parser = argparse.ArgumentParser(
        prog="run_physigym_episodes",
        description="Asynchronous SAC with PhysiCell + PyG graph support",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--settingxml", default="config/PhysiCell_settings.xml")
    parser.add_argument("--settingcells", default="config/cells.csv")
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--gpu", type=str, default="true")
    parser.add_argument("--observation_mode", default="transformer_nodes")
    parser.add_argument("--neural_architecture_image", default="impala")
    parser.add_argument("--max_time_episode", type=float, default=7200.0)
    parser.add_argument("--learning_starts", type=int, default=5_000)
    parser.add_argument("--total_timesteps", type=int, default=int(5e5))
    # 12 envs x 1 thread on CPUs 0-11 (the P-cores of the i7-13800H): physigym puts
    # env i on CPU rl_threads + i, so rl_threads=0 is what keeps them off the E-cores
    # (12-19), where a step takes up to ~2x longer and stalls a synchronous step.
    # Measured 73 gym steps/s vs 67 with 20 envs (exploration/perf_bench/REPORT.md).
    parser.add_argument("--rl_threads", type=int, default=0)
    parser.add_argument("--num_envs", type=int, default=12)
    parser.add_argument("--buffer_size", type=int, default=int(2e5))
    parser.add_argument(
        "--rb_on_gpu", default="false",
        help="true: replay states live on the GPU (no CPU gather); needs VRAM.",
    )
    # batch = multiplier * num_envs; 149 * 12 = 1788 keeps it near the old 64 * 28 = 1792
    parser.add_argument("--batch_size_multiplier", type=int, default=149)
    parser.add_argument("--num_loops", type=int, default=3)
    parser.add_argument("--policy_frequency", type=int, default=2)
    parser.add_argument("--target_network_frequency", type=int, default=1)
    parser.add_argument("--checkpoint_frequency", type=int, default=5_000)
    parser.add_argument(
        "--grad_utd",
        type=float,
        default=1.0,
        help="Gradient steps per new env step (update-to-data ratio). "
        "1.0 = grads track drained. Same for all obs modes.",
    )
    parser.add_argument("--wandb_project", default="SAC_ASYNC_TME_NEW_HYP_REWARD")
    parser.add_argument(
        "--bootstrap_truncation",
        default="false",
        help="true: a time-limit truncation keeps the bootstrap term of the target "
        "(done=terminated only, next obs = terminal observation).",
    )
    parser.add_argument(
        "--huber", default="false", help="true: Huber loss for the critics."
    )
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=0.0,
        help="Critic gradient-norm clip. 0 = off (the norm is still logged).",
    )
    parser.add_argument("--q_lr", type=float, default=3e-4)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--q_weight_decay", type=float, default=0.0)
    parser.add_argument("--q_lr_decay", default="false")
    parser.add_argument("--aug_shift", type=int, default=0)
    parser.add_argument("--reward_scale", default="0", help="0 off | float | auto")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument(
        "--alpha_init",
        type=float,
        default=1.0,
        help="Initial SAC temperature (autotuned afterwards).",
    )
    parser.add_argument(
        "--standardise_obs",
        default="false",
        help="true: standardise vector observations inside the networks.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a .pt checkpoint produced by save_checkpoint() to resume from.",
    )
    parser.add_argument(
        "--resume_warmup",
        type=int,
        default=0,
        help="Continue the training of --resume: the checkpoint has no replay buffer, so its policy (no random "
        "action) first plays this many decisions without any gradient step, then learning restarts. The warm-up "
        "counts in --total_timesteps and replaces --learning_starts. 0 = off (unchanged behaviour).",
    )
    parser.add_argument("--name", default="TME_V2")
    parser.add_argument("--wandb", default="true")
    parser.add_argument("--entity", default="corporate-manu-sureli")
    parser.add_argument("--tumor", type=int, default=128)
    parser.add_argument("--Macrophage", type=int, default=32)
    parser.add_argument("--T_cells", type=int, default=32)
    parser.add_argument(
        "--threshold_min",
        type=float,
        default=0.55,
        help="network_field IC threshold; drawn per episode in [min, max] when they differ.",
    )
    parser.add_argument("--threshold_max", type=float, default=0.55)
    parser.add_argument(
        "--ic_reverse",
        default="false",
        help="true: train on rectangles and test on network fields (lot 7). "
        "false (default): train on network fields, test on rectangles (lots 1-6).",
    )
    parser.add_argument(
        "--matched_ic",
        default="false",
        help="Sample network_field ICs without replacement so every episode starts "
        "at exactly --tumor/--Macrophage/--T_cells cells, whatever the threshold.",
    )
    parser.add_argument(
        "--influx",
        default="false",
        help="C13: deliver drug_1_dose as a Dirichlet value on the x_min wall "
        "(set_wall_influx) instead of a disc. Charged at the commanded value.",
    )
    parser.add_argument(
        "--drug_D",
        type=float,
        default=None,
        help="Override drug_1's diffusion coefficient (micron^2/min). C13 uses 30.",
    )
    parser.add_argument("--frequence_episode_test", type=int, default=4)
    parser.add_argument(
        "--calib_online",
        default="true",
        help="Score the critic on played episodes (all test episodes, one train episode in "
        "--calib_train_every) against the exact soft return; async actor only.",
    )
    parser.add_argument("--calib_train_every", type=int, default=5, help="0 = test episodes only")
    parser.add_argument(
        "--final_calib_episodes",
        type=int,
        default=0,
        help="After training, freeze the networks and score this many train and this many test episodes (0 = off).",
    )
    parser.add_argument("--final_calib_minutes", type=float, default=30.0)
    parser.add_argument("--final_calib_discard_s", type=float, default=120.0)
    parser.add_argument("--img_mc_grid_size", type=int, default=64)
    parser.add_argument("--w_cell", type=float, default=0.3)
    parser.add_argument(
        "--w_dose",
        type=float,
        default=1.0,
        help="Weight for dose penalty in reward function.",
    )
    parser.add_argument(
        "--w_smooth",
        type=float,
        default=0.0,
        help="Weight for action-smoothness penalty: reward -= w_smooth * ||a_t - a_{t-1}||^2",
    )
    parser.add_argument(
        "--action_repeat",
        type=int,
        default=1,
        help="Number of steps the same action is repeated (frame skip). Default 1 = no repeat.",
    )
    parser.add_argument(
        "--async_actor",
        default="true",
        help="If true (default), collect env steps asynchronously (per-env, no "
        "lock-step barrier) instead of the batched actor. Pass false to use the "
        "batched actor. Throughput is ~tied at current grid sizes; async may "
        "help on larger/slower sims.",
    )
    parser.add_argument(
        "--delta_dose",
        type=float,
        default=None,
        help="Max change in dose per step (normalised [0,1]). None = unconstrained.",
    )
    parser.add_argument(
        "--delta_x",
        type=float,
        default=None,
        help="Max change in x per step (normalised [0,1]). None = unconstrained.",
    )
    parser.add_argument(
        "--delta_y",
        type=float,
        default=None,
        help="Max change in y per step (normalised [0,1]). None = unconstrained.",
    )
    parser.add_argument(
        "--delta_radius",
        type=float,
        default=None,
        help="Max change in radius per step (normalised [0,1]). None = unconstrained.",
    )
    parser.add_argument("--action_mode", type=str, default="full")
    parser.add_argument(
        "--dose_max",
        type=float,
        default=1.0,
        help="Upper bound of the commanded dose (default 1). 0.063 = 1/15.9: the uniform "
        "action then costs what the largest targeted disc costs.",
    )
    parser.add_argument(
        "--heuristic_radius",
        type=float,
        default=10.0,
        help="For --mode heuristic: radius (microns) within which a macrophage "
        "counts as tumour-adjacent. Tune over a few values (e.g. 5/10/20).",
    )
    parser.add_argument(
        "--heuristic_dose",
        type=float,
        default=0.5,
        help="For --mode heuristic: fixed normalised dose applied when a "
        "tumour-adjacent M2 macrophage exists.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "random", "zero", "heuristic"],
        help="'train' runs SAC; 'random' runs a random-policy baseline; 'zero' the same with no drug (dose at its "
        "low bound); "
        "'heuristic' runs the macrophage-aware rule-based baseline "
        "(inject at tumour-adjacent macrophages).",
    )

    args = parser.parse_args()

    # ── Best hyperparameters from reward_analysis ──────────────────────────
    # Recommended: w_cell=0.3, w_dose=2.0, w_smooth=0.0 (composite_score=2.972)
    # These are the optimal hyperparameters found via offline reward sweeping.

    i_seed = None if str(args.seed).lower() == "none" else int(args.seed)
    b_gpu = args.gpu.lower().startswith("t")
    b_wandb = args.wandb.lower().startswith("t")
    b_async_actor = str(args.async_actor).lower().startswith("t")

    d_arg_simulation = {
        "name": args.name,
        "cuda": b_gpu,
        "wandb_track": b_wandb,
        "seed": i_seed,
        "max_time": args.max_time_episode,
        "influx": args.influx.lower() == "true",
        "drug_D": args.drug_D,
    }

    d_arg_wandb = {
        "entity": args.entity,
        "project": args.wandb_project,
        "sync_tensorboard": True,
        "monitor_gym": True,
        "save_code": True,
    }

    d_arg_physigym_model = {
        "id": "physigym/ModelPhysiCellEnv-v0",
        "settingxml": args.settingxml,
        "settingcells": args.settingcells,
        "cell_type_cmap": {
            "tumor": "red",
            "t_cell": "blue",
            "macrophage": "green",
        },
        "figsize": (6, 6),
        "observation_mode": args.observation_mode,
        "render_mode": None,
        "verbose": False,
        "img_rgb_grid_size_x": args.img_mc_grid_size,
        "img_rgb_grid_size_y": args.img_mc_grid_size,
        "img_mc_grid_size_x": args.img_mc_grid_size,
        "img_mc_grid_size_y": args.img_mc_grid_size,
        "normalization_factor": args.tumor,
        "action_mode": args.action_mode,
    }

    _var_names = (
        ["drug_1_dose"]
        if args.action_mode == "full"
        else ["drug_1_dose", "drug_1_x", "drug_1_y", "drug_1_radius"]
    )

    # Build per-component delta-max array only when action_mode == "targeted"
    # and at least one spatial delta limit is specified.
    # Order matches _var_names: [dose, x, y, radius].
    # Components left as None default to unconstrained (1.0 = full range).
    if args.action_mode == "targeted" and any(
        v is not None
        for v in [args.delta_dose, args.delta_x, args.delta_y, args.delta_radius]
    ):
        _action_delta_max = [
            args.delta_dose if args.delta_dose is not None else 1.0,
            args.delta_x if args.delta_x is not None else 1.0,
            args.delta_y if args.delta_y is not None else 1.0,
            args.delta_radius if args.delta_radius is not None else 1.0,
        ]
    else:
        _action_delta_max = None

    d_arg_physigym_wrapper = {
        "list_variable_name": _var_names,
        "w_cell": args.w_cell,
        "w_dose": args.w_dose,
        "w_smooth": args.w_smooth,
        "action_delta_max": _action_delta_max,
        "frequence_episode_test": args.frequence_episode_test,
        "action_mode": args.action_mode,
        "dose_max": args.dose_max,
    }

    if args.resume_warmup > 0 and not (args.resume and b_async_actor):
        parser.error("--resume_warmup needs --resume and the asynchronous actor")
    d_arg_rl = {
        "total_timesteps": args.total_timesteps,
        "buffer_size": args.buffer_size,
        "rb_on_gpu": str(args.rb_on_gpu).lower().startswith("t"),
        "batch_size": args.batch_size_multiplier * args.num_envs,
        "learning_starts": args.resume_warmup if args.resume_warmup > 0 else args.learning_starts,
        # decisions played with random actions; none when a run continues a checkpoint
        "random_steps": -1 if args.resume_warmup > 0 else args.learning_starts,
        "resume_warmup": args.resume_warmup,
        "num_loops": args.num_loops,
        "policy_frequency": args.policy_frequency,
        "target_network_frequency": args.target_network_frequency,
        "checkpoint_frequency": args.checkpoint_frequency,
        "grad_utd": args.grad_utd,
        "action_repeat": args.action_repeat,
        "heuristic_radius": args.heuristic_radius,
        "heuristic_dose": args.heuristic_dose,
        "async_actor": b_async_actor,
        "resume_path": args.resume,
        "autotune": True,
        "alpha": 0.05,
        "tau": args.tau,
        "q_weight_decay": args.q_weight_decay,
        "q_lr_decay": str(args.q_lr_decay).lower().startswith("t"),
        "aug_shift": args.aug_shift,
        "reward_scale": args.reward_scale,
        "calib_online": str(args.calib_online).lower().startswith("t"),
        "calib_train_every": args.calib_train_every,
        "final_calib_episodes": args.final_calib_episodes,
        "final_calib_minutes": args.final_calib_minutes,
        "final_calib_discard_s": args.final_calib_discard_s,
        "q_lr": args.q_lr,
        "alpha_init": args.alpha_init,
        "huber": str(args.huber).lower().startswith("t"),
        "grad_clip": args.grad_clip,
        "bootstrap_truncation": str(args.bootstrap_truncation).lower().startswith("t"),
        "standardise_obs": str(args.standardise_obs).lower().startswith("t"),
        "policy_lr": 3e-4,
        "gamma": args.gamma,
    }

    d_arg_vect = {
        "num_envs": args.num_envs,
        "rl_threads": args.rl_threads,
    }

    threshold = (
        args.threshold_min
        if args.threshold_min == args.threshold_max
        else [args.threshold_min, args.threshold_max]
    )
    params = {
        "tumor": {
            "correlation_length": 45,
            "threshold": threshold,
            "number_cells": args.tumor,
        },
        "macrophage": {
            "correlation_length": 45,
            "threshold": threshold,
            "number_cells": args.Macrophage,
        },
        "t_cell": {
            "correlation_length": 45,
            "threshold": threshold,
            "number_cells": args.T_cells,
        },
    }

    d_arg_generation = {
        "params": params,
        "seed": i_seed,
        "matched": args.matched_ic.lower() == "true",
        "mode_train": ["rectangle"] if args.ic_reverse.lower() == "true" else ["network_field"],
        "mode_test": ["network_field"] if args.ic_reverse.lower() == "true" else ["rectangle"],
    }

    d_arg = {
        "simulation": d_arg_simulation,
        "vectorization": d_arg_vect,
        "wandb": d_arg_wandb,
        "rl": d_arg_rl,
        "wrapper": d_arg_physigym_wrapper,
        "model": d_arg_physigym_model,
        "neural_architecture_image": args.neural_architecture_image,
        "generation": d_arg_generation,
    }

    d_arg["model"]["output_dir"] = (
        f"data/"
        f"{d_arg['simulation']['name']}_"
        f"{d_arg['simulation']['seed']}_"
        f"{d_arg['model']['observation_mode']}_"
        f"{d_arg['wrapper']['action_mode']}_"
        f"{int(time.time())}"
    )

    if args.mode == "random":
        run_random_policy(d_arg=d_arg)
    elif args.mode == "zero":
        run_random_policy(d_arg=d_arg, zero_dose=True)
    elif args.mode == "heuristic":
        run_heuristic_policy(d_arg=d_arg)
    else:
        run_async_sac(d_arg=d_arg)
