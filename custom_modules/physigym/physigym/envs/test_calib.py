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


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
