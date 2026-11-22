"""Exact calibration of the SAC critic against the soft return, per decision block.

Critic study, 2026-11-22. Pure numpy (plus an optional torch helper), so it can be unit-tested
without the simulator. Definitions (phd/docs/critic_report/critic_metrics_fr.tex, section 7):

    Q(s_t, a_t) = r_t + gamma E[V(s_{t+1})],   V(s) = E_a[Q(s, a) - alpha log pi(a|s)]

so, along ONE played episode of T decision blocks (r_t = reward summed over the block, gamma per block),

    G_t = r_t + sum_{k>=1} gamma^k ( r_{t+k} - alpha log pi(a_{t+k} | s_{t+k}) ),   G_T = 0 at a terminal state.

The entropy term of a_t itself is NOT in Q(s_t, a_t); it appears in the target of the next transition.
"""
import numpy as np


def soft_return(r, logp, alpha, gamma):
    """G_t of the module docstring, by a backward recursion.

    S_t = (r_t - alpha logp_t) + gamma S_{t+1} is the discounted soft reward from t on (own entropy
    included); G_t = r_t + gamma S_{t+1}.  Time limit treated as terminal (the `base` arm): S_T = 0.
    """
    r = np.asarray(r, dtype=np.float64)
    logp = np.asarray(logp, dtype=np.float64)
    G = np.zeros(len(r))
    S = 0.0
    for t in range(len(r) - 1, -1, -1):
        G[t] = r[t] + gamma * S
        S = (r[t] - alpha * logp[t]) + gamma * S
    return G


def soft_return_direct(r, logp, alpha, gamma):
    """The same quantity by the double sum of the docstring (slow, for the unit test)."""
    T = len(r)
    return np.array([r[t] + sum(gamma ** k * (r[t + k] - alpha * logp[t + k]) for k in range(1, T - t))
                     for t in range(T)])


def episode_summary(q1, q2, G):
    """Per-episode bias and error of Q1 and min(Q1, Q2) against G (return units)."""
    q1, q2, G = (np.asarray(x, dtype=np.float64) for x in (q1, q2, G))
    qmin = np.minimum(q1, q2)
    return {
        "bias_q1": float(np.mean(q1 - G)),
        "bias_qmin": float(np.mean(qmin - G)),
        "mae_q1": float(np.mean(np.abs(q1 - G))),
        "n_blocks": int(len(G)),
    }


def q_values(qf1, qf2, obs, act, device, chunk=128):
    """Q1 and Q2 on stacked (obs, act) of one episode, in chunks, no gradient. Vector or image obs
    (graph observations are not supported: the caller skips them)."""
    import torch

    q1s, q2s = [], []
    with torch.no_grad():
        for i in range(0, len(act), chunk):
            s = torch.as_tensor(obs[i:i + chunk], dtype=torch.float32, device=device)
            a = torch.as_tensor(act[i:i + chunk], dtype=torch.float32, device=device)
            q1s.append(qf1(s, a).reshape(-1).cpu().numpy())
            q2s.append(qf2(s, a).reshape(-1).cpu().numpy())
    return np.concatenate(q1s), np.concatenate(q2s)
