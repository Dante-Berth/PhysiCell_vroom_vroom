"""Unit test of occupancy_grid_cnn (no simulator): python test_grid_cnn.py

The CNN must read the same flat vector as occupancy_grid, with channel c at index c*64 + 8*x + y, i.e. the layout of
get_occupancy_grid (cells then substrates, each (8, 8) in (x, y) order), and must not rescale it by 255."""
import numpy as np
import torch

import nn as N


def cfg(mode, dim=512):
    return dict(is_graph=False, observation_mode=mode, observation_space_shape=(dim,), standardise_obs=False,
                action_space_shape=(4,), action_space_high=np.ones(4, np.float32), action_space_low=-np.ones(4, np.float32))


def test_layout_and_scale():
    f = N.FeatureExtractor(cfg("occupancy_grid_cnn"))
    assert f.grid_shape == (8, 8, 8) and f.is_grid_cnn and not f.is_image
    x = torch.zeros(2, 512)
    x[0, 3 * 64 + 8 * 2 + 5] = 0.01  # channel 3, bin (x=2, y=5)
    g = f.feature_extractor[0](x)
    assert g.shape == (2, 8, 8, 8) and g[0, 3, 2, 5] == 0.01 and g.sum() == 0.01  # no /255, no shift
    out = f(x)
    assert out.shape == (2, f.feature_size) and torch.isfinite(out).all()
    assert not torch.allclose(out[0], out[1])  # a single bin of count 5/512 changes the features


def test_mlp_grid_unchanged():
    f = N.FeatureExtractor(cfg("occupancy_grid"))
    assert not f.is_grid_cnn and f.feature_size == 512


def test_critic_and_actor_build():
    for cls in (N.QNetwork, N.Actor):
        net = cls(cfg("occupancy_grid_cnn"), "impala")
        x = torch.zeros(2, 512)
        net(x, torch.zeros(2, 4)) if cls is N.QNetwork else net(x)  # lazy layers need one forward
        n = sum(p.numel() for p in net.parameters())
        print(cls.__name__, "params", n, "features", net.feature_extractor.feature_size)


if __name__ == "__main__":
    test_layout_and_scale(); test_mlp_grid_unchanged(); test_critic_and_actor_build(); print("ok")
