# Faster image observations in physigym

2026-11-18 · i7-13800H, 1 thread pinned to a P-core · commit `b8334d28` (substrates, macrophages) and the cell-image change after it

## Summary

- In the image modes, building the observation took **17–20 ms per gym step** on top of a ~49 ms simulation step. It now takes **0.4–0.9 ms** (the upper figure is with the M1/M2 channels).
- A gym step is **1.27–1.39× faster** in `img_mc_cells_substrates` and `img_mc_cells_substrates_m1m2`.
- **The results are bit-identical.** The images are byte-for-byte the same, and so are all observations and rewards of whole episodes. The simulation itself was not touched.

## What an image observation is

At each gym step, the agent sees a stack of 64×64 uint8 images of the 63×63 µm domain:

| channels | builder | content of one pixel |
|---|---|---|
| 3, one per cell type | `get_matrix_cells` → `get_matrix(df)` | number of cells of that type in the pixel, scaled to [0, 1] |
| 5, one per substrate | `get_matrix_substrates` | highest concentration among the voxels that fall in the pixel, clipped to [0, 1] |
| 2, M1 / M2 (only in `_m1m2` modes) | `get_matrix_macrophage_polarization` | macrophages counted as M1 or M2, depending on whether anti- or pro-tumoral factor dominates at their voxel |

## Where the time went

Cost of each builder per gym step, before the change (from `tools/obs_pixel_check.py`, disc config):

| builder | before | share of a gym step (67 ms, 73 ms with M1/M2) |
|---|---|---|
| substrates | 15.6 ms | 23% |
| macrophage M1/M2 | 3.4 ms | 5% (`_m1m2` modes only) |
| cells (alive) | 1.2 ms | 2% |

The simulation step itself (`physicell.step`, C++) is about 49 ms. So in the image modes, about a quarter of every gym step was spent turning simulation data into pictures.

## Why it was slow

**1. One Python object per number.** `physicell.get_microenv(name)` returns a Python list with one `[x, y, z, concentration]` list per voxel:
- One substrate is 3,969 voxels, so it costs 3,969 lists and 15,876 Python float objects.
- Each object is allocated separately, about 30 bytes of header for 8 bytes of data.
- `np.asarray` then has to walk all of them to rebuild a numpy array.
- The substrate image does this for all 5 substrates at every step, for one useful column, the concentration.

**2. pandas on small, fixed problems.**
- The substrate image merged the 5 tables on `(x, y, z)` and then ran `groupby(["x_bin", "y_bin"]).max()`. This recomputed, on every step, a voxel-to-pixel mapping that never changes, since the mesh is fixed.
- The cell image ran a chain of pandas Series operations on ~170 rows. Each pandas operation carries roughly 50–100 µs of fixed overhead, whatever the data size: `.map`, `-`, `/`, `*`, `.astype`, `.clip`, done separately for x and y.

The arithmetic itself (binning a few thousand numbers, taking maxima, counting) takes microseconds. Almost all the time was overhead around it.

## What changed

**C++ extension** (`custom_modules/extending/physicellmodule.cpp`). Two new read-only functions return the data as one block of raw float64 bytes. numpy wraps that block directly with `np.frombuffer`, so no Python objects are created.
- `get_microenv_conc(name)` returns the concentration of one substrate in every voxel, in the same voxel order as `get_microenv`.
- `get_voxel_centers()` returns the (n_voxels, 3) voxel centers.

`get_microenv` is unchanged. If the installed extension is older and lacks the new functions, the Python code falls back to `get_microenv`. The images are still identical in that case, but the substrate image then takes ~8 ms instead of ~0.3 ms.

**Substrate image** (`get_matrix_substrates`):
1. Compute each voxel's pixel with the same float64 formula as before: `((x - x_min) / width * (64 - 1)).astype(int).clip(0, 63)`, and the same for y.
2. Sort the voxels by pixel once. The voxels of each pixel are then contiguous.
3. For each substrate, `np.fmax.reduceat` takes the maximum within each contiguous run, in one vectorised call, instead of `merge` + `groupby`.

**Macrophage image** (`get_matrix_macrophage_polarization`):
- The voxel positions and the two concentrations now come from the new functions instead of `get_microenv`.
- The KD-tree over the voxel centers used to be rebuilt on every call. It is now built once and reused for as long as the voxel centers are byte-identical, which is the whole run, since the mesh never moves. The same tree gives the same nearest voxels.
- The M1/M2 rule is unchanged.

**Cell image** (`get_matrix`): the same formulas, written on the numpy arrays behind the DataFrame columns (`df["x"].to_numpy()`, …) instead of on pandas Series. The cell type → channel lookup is a plain dict lookup.

## Why the results are exactly the same

Bit-identity is not luck. Each step either keeps the same floating-point operations in the same order, or uses an operation that involves no rounding.

- **Same input values.** The new C++ functions copy the very same `double`s, in the same voxel order, that `get_microenv` turned into Python floats. Python floats are float64, so nothing was ever rounded there.
- **Same binning.** `(x - x_min) / width * 63` is evaluated in float64 with the same operations in the same order. Then comes the same truncation to an integer (`astype(int)`) and the same clipping.
- **The maximum is exact.** A max only picks one of its inputs; it never rounds. So the order in which the voxels of a pixel are compared cannot change the result. `fmax` ignores NaN the way pandas `groupby().max()` does; this path was not exercised, because no NaN occurred.
- **Same counts and scaling.** Cells are counted with the same `np.add.at` into a float32 image. Adding 1.0 is exact for any realistic count. The image is then divided by the same pixel area, clipped, and converted with the same `ski.util.img_as_ubyte`.
- **Same pixels without data.** Pixels that contain no voxel, or no cell, stay 0 as before.

The simulation is not affected at all: the new functions only read memory.

## How it was verified

Two independent checks, against the code before these commits (`17d13812`):

1. **Image by image** (`tools/obs_pixel_check.py`).
   - At every gym step, each builder runs once with the old method and once with the new one, on the same simulation state.
   - Coverage: 3 seeds × 96 steps × 2 configs (disc dosing, C13 wall influx).
   - Result: 0 differing pixels out of 30.7 million compared. About a third of those pixels are nonzero, so the comparison is not dominated by empty images.
2. **Whole episodes** (`tools/obs_episode_ab.py`).
   - The same env and seed run once with the old methods and once with the new ones.
   - A SHA-256 hash covers every observation and reward of the 96-step episode.
   - Result: the hashes are identical in both image modes and both configs.

| builder | pixels compared | nonzero | differing | before | after |
|---|---|---|---|---|---|
| cells (alive) | 7,077,888 | 104,679 | 0 | 1.2 ms | 0.09 ms |
| cells (dead) | 7,077,888 | 6,478 | 0 | 1.1 ms | 0.07 ms |
| substrates | 11,796,480 | 9,618,366 | 0 | 15.7 ms | 0.28 ms |
| macrophage M1/M2 | 4,718,592 | 17,856 | 0 | 3.5 ms | 0.95 ms (0.45 ms with the cached KD-tree) |

## Effect on a gym step

1 thread, 96-step episodes, median of 3 interleaved runs per version:

| observation mode | config | before | after | speedup | episode hash |
|---|---|---|---|---|---|
| `img_mc_cells_substrates` | disc | 67.2 ms | 51.0 ms | 1.32× | identical |
| `img_mc_cells_substrates` | influx | 75.1 ms | 59.1 ms | 1.27× | identical |
| `img_mc_cells_substrates_m1m2` | disc | 73.5 ms | 52.9 ms | 1.39× (noisy old runs: 70.8–76.6) | identical |
| `img_mc_cells_substrates_m1m2` | influx | 78.9 ms | 61.0 ms | 1.29× | identical |

With 12 envs in parallel, each env does the same work per step. The same per-step saving should therefore carry over to vec-env throughput, but that was not measured.

The scalar modes do not use these builders. They read the substrates through the same new functions: `_microenv_array(name)` returns the same (N, 4) `[x, y, z, conc]` array as `np.asarray(get_microenv(name))`, byte for byte. With it, `get_substrates_scalars` takes 0.17 ms instead of 7 ms. The other scalar and cluster features use the same helper, and the cached KD-tree.

## What is left

- **The whole observation, ~1.4 ms** in `img_mc_cells_substrates_m1m2`. pandas accounts for 0.54 ms of it: building the cell DataFrame (0.15 ms), the alive/dead filters (0.24 ms) and the tumour count (0.14 ms). Replacing pandas, by Polars for example, could save under 1% of a step, and every user of `df_alive` would have to change.
- **The simulation itself, ~49 ms.** This is now ~95% of a gym step in the image modes, so further gains must come from the C++ side (see `REPORT.md`).

## Reproduce

From a directory containing `config/` and the initial-condition CSVs under `data/`:

```bash
git show 17d13812:custom_modules/physigym/physigym/envs/physicell_model.py > /tmp/old_model.py
SP=$(python -c "import extending, os; print(os.path.dirname(os.path.dirname(extending.__file__)))")
taskset -c 2 python exploration/perf_bench/tools/obs_pixel_check.py $SP config/disc.xml /tmp/old_model.py 1,2,3
taskset -c 2 python exploration/perf_bench/tools/obs_episode_ab.py  $SP config/disc.xml img_mc_cells_substrates /tmp/old_model.py 3
```

After changing `physicellmodule.cpp`, the extension must be reinstalled in the venv: `pip install --no-deps --no-build-isolation custom_modules/extending`. Otherwise the slower fallback path is used.
