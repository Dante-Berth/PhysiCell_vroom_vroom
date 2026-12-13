"""Unit test of the occupancy-grid observation (no simulator): python test_occupancy.py

The cell channels must keep the absolute size of each population: the sum of a channel is count / normalization_factor,
the same scale as the scalar counts (get_cells_scalars gives count / 512 - 1)."""
import types

import numpy as np
import pandas as pd

from physicell_model import ModelPhysiCellEnv


def fake_env(n_tumour, n_macro, n_tcell, grid_n=8):
    rng = np.random.default_rng(0)
    rows = []
    for typ, n in (("tumor", n_tumour), ("macrophage", n_macro), ("tcell", n_tcell)):
        rows += [dict(type=typ, x=x, y=y) for x, y in rng.uniform(0, 63, size=(n, 2))]
    e = types.SimpleNamespace()
    e.grid_n = grid_n
    e.cell_type_count = 3
    e.cell_type_to_id = {"tumor": 0, "macrophage": 1, "tcell": 2}
    e.df_alive = pd.DataFrame(rows, columns=["type", "x", "y"])
    e.x_min, e.y_min, e.width, e.height = 0.0, 0.0, 63.0, 63.0
    e.substrate_unique = ["s0"]
    e.substrate_count = 1
    xs, ys = np.meshgrid(np.arange(63) + 0.5, np.arange(63) + 0.5)
    field = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, 0.3)]
    e._microenv_array = lambda s: field
    e.kwargs = {"normalization_factor": 512}
    return e


def test_channel_sum_is_count_over_512():
    for n in ((100, 30, 20), (250, 5, 0), (1, 1, 1)):
        e = fake_env(*n)
        o = ModelPhysiCellEnv.get_occupancy_grid(e)
        g = o[: 3 * 64].reshape(3, 8, 8)
        assert np.allclose(g.sum(axis=(1, 2)), np.array(n) / 512), (n, g.sum(axis=(1, 2)))
        assert o.shape == ((3 + 1) * 64,) and o.min() >= 0 and o.max() <= 1


def test_population_size_is_visible():
    # same layout shape, twice as many tumour cells: the grid must change (it did not when divided by the total)
    a = ModelPhysiCellEnv.get_occupancy_grid(fake_env(100, 30, 20))
    b = ModelPhysiCellEnv.get_occupancy_grid(fake_env(200, 60, 40))
    assert not np.allclose(a[:192], b[:192])


def test_substrate_mean_per_bin():
    o = ModelPhysiCellEnv.get_occupancy_grid(fake_env(10, 10, 10))
    assert np.allclose(o[192:], 0.3)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
