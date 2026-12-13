"""Unit tests of calib.py (no simulator): python test_calib.py"""
import numpy as np
from calib import soft_return, soft_return_direct, episode_summary


def test_recursion_equals_double_sum():
    rng = np.random.default_rng(0)
    for T in (1, 2, 5, 80):
        r, lp = rng.normal(size=T), rng.normal(size=T)
        assert np.allclose(soft_return(r, lp, 0.3, 0.99), soft_return_direct(r, lp, 0.3, 0.99))


def test_entropy_of_own_action_is_excluded():
    # one block: G_0 = r_0 whatever logp_0 is
    assert soft_return([2.0], [123.0], 0.5, 0.9)[0] == 2.0


def test_constant_case_closed_form():
    # r = 1, logp = -1 (entropy +1), alpha = 0.1, gamma = 0.9, T = 4:
    # G_0 = 1 + sum_{k=1..3} 0.9^k (1 + 0.1) = 1 + 1.1 * (0.9 + 0.81 + 0.729)
    G = soft_return(np.ones(4), -np.ones(4), 0.1, 0.9)
    assert np.isclose(G[0], 1 + 1.1 * (0.9 + 0.81 + 0.729))
    assert np.isclose(G[-1], 1.0)


def test_alpha_zero_is_plain_discounted_return():
    r = np.array([1.0, 2.0, 3.0])
    G = soft_return(r, np.array([5.0, -7.0, 2.0]), 0.0, 0.5)
    assert np.allclose(G, [1 + 0.5 * 2 + 0.25 * 3, 2 + 0.5 * 3, 3])


def test_perfect_critic_has_zero_bias():
    r, lp = np.arange(5.0), np.zeros(5)
    G = soft_return(r, lp, 0.2, 0.9)
    s = episode_summary(G, G + 1.0, G)
    assert s["bias_q1"] == 0 and s["bias_qmin"] == 0 and s["mae_q1"] == 0


def test_alias_floor_detects_hidden_variable():
    # G depends on a hidden bit h; the observation shows only x (identical for both h): floor ~ 1.
    # With h visible in the observation, the floor falls to ~ 0.
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    try:
        from analyse_calib import alias_floor
    except ImportError:
        return
    rng = np.random.default_rng(1)
    n = 600
    h = rng.integers(0, 2, n)
    x = rng.normal(size=(n, 1))
    G = 10.0 * h + 0.1 * rng.normal(size=n)
    ep = np.arange(n)  # each point its own episode
    hidden = alias_floor(x, G, ep, k=5)
    visible = alias_floor(np.hstack([x, 10.0 * h[:, None]]), G, ep, k=5)
    assert hidden > 0.8, hidden
    assert visible < 0.05, visible


def test_slope_of_G_on_Q_is_one_for_a_perfect_critic():
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from analyse_calib import run_table
    except ImportError:
        return
    rng = np.random.default_rng(2)
    eps = []
    for _ in range(40):
        q = rng.normal(0, 10, 80)           # the critic is exactly E[G | s, a]
        G = q + rng.normal(0, 8, 80)        # one noisy rollout around it; hard=True keeps G as stored
        eps.append(dict(split="test", q1=q, q2=q, r=G, logp=np.zeros(80), alpha=0.0, gamma=0.0))
    row = run_table(eps, hard=True)[0]       # gamma 0 -> G_t = r_t
    assert abs(row["slope"] - 1.0) < 0.1, row["slope"]
    Gc = np.concatenate([e["r"] for e in eps]); Qc = np.concatenate([e["q1"] for e in eps])
    assert np.polyfit(Gc, Qc, 1)[0] < 0.8     # the wrong regression would have blamed a perfect critic


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
