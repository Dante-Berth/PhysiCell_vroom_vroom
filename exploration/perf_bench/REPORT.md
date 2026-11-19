# PhysiCell / physigym speedups, 2026-11: full report

i7-13800H (CPUs 0–11 P-core threads, 12–19 E-cores), 1 OpenMP thread pinned to a P-core unless stated.
This file covers the 2026-11 work in the order it landed. [BENCHMARKS.md](../../BENCHMARKS.md) has the
overview and the commands; [docs/dev-notes/HISTORY.md](../../docs/dev-notes/HISTORY.md) has the 2026-05 to 07 work.

## Summary

| part | commits | what | physigym ms per gym step (disc, 1 env) | identity check |
|---|---|---|---|---|
| [1](#1-lod_2d-kernel-rework) | `bbade8eb` | LOD_2D sweeps vectorised, Dirichlet voxel cache, contiguous D=0 decay, gradient loop | 110.9 → 70.7 (1.57×) | 10 episodes, every step's obs/reward/flags hash |
| [2](#2-second-pass-biofvm-physicell-and-3d) | `3f61881c`..`76c4ce3c` | by-ref hot calls, exact mechanics pre-filter, fused x-sweep, 3D LOD vectorised | 71.6 → 57.0 (1.26×) | 10 episodes + all classic 2D/3D output files byte-identical |
| [3](#3-observations) | `b8334d28`, `b038bec4` | raw-buffer substrate getters, numpy binning, cached KD-tree | image modes 67.2 → 51.0 (1.32×), scalar modes ~57 → ~49 | 0 / 30.7 M pixels differ, episode hashes identical |
| [4](#4-crash-fixes-and-reset) | `a5f46ebf`, `72bdb669`, `dc998f4c` | neighbour-list use-after-free (reset and mid-episode), 1 s sleep on reset removed | reset 1030 → 11–24 ms | 97/97 step hashes, ASan clean over ~4,700 steps |

Net for one env with the disc dose: **110.9 → ~49 ms per gym step (~2.3×)** in scalar modes and
**→ 51 ms** in image modes, of which ~49 ms is now the C++ simulation step. Throughput with 12 envs
on the P-core threads (influx config): **37.7 → 58.0 → 73.4 gym steps/s** before part 1, after part 1 and
after part 2. Not re-measured after part 3.

The same observation code was ported to the PhysiGym repo models (part 3, last section).

## 1. LOD_2D kernel rework

2026-11-17 · commit `bbade8eb` (new) vs the same tree with that commit reverted (old). Scripts in `exploration/lod2d_bench/`.

### Summary

- **Correctness:** the new build is bit-identical to the old one. Every observation, reward and termination flag matches over 10 physigym episodes (2 configs × 5 seeds × 97 steps), and all 17 output files of a classic 600-min run match byte for byte.
- **One env, 1 thread:** physigym runs **1.53–1.57× faster** (111 → 71 ms per gym step with the disc dose; 124 → 81 ms with the C13 wall influx).
- **Whole machine, 20 envs at once:** **46 → 73 gym steps/s (1.57×)**.
- **Opt-in `BIOFVM_LOD_RECIPROCAL=1`:** 1.67–1.74×, but it is *not* bit-identical. Trajectories split from the default after 20–24 gym steps, and I have not checked whether it changes the statistics.

### What was tested

| Test | Result |
|---|---|
| physigym `ModelPhysiCellEnv`, disc dosing (env0), seeds 1–5, 1440 min, seeded random actions: SHA-256 hash of obs + reward + flags at every step, old vs new | 5/5 episodes identical at all 97 steps |
| Same with the C13 wall influx (`drug_1_influx=1`, `drug_D=30`), where the Dirichlet wall is turned on and off by the action each step. This exercises the new Dirichlet voxel cache | 5/5 identical at all 97 steps |
| Classic `project`, env0, 600 min, 1 thread: all `output*.mat` | 17/17 files byte-identical |
| Commit built on its own (HEAD + committed files only, clean tree) | compiles, byte-identical output |
| `make test-cuda-integration`, `test-spectral`, `test-gpu-autoselect` | PASS |
| `BIOFVM_LOD_RECIPROCAL=1` vs default | first difference at gym step 24 (disc) / 20–22 (influx); single-episode returns then differ widely (e.g. −54.7 vs −26.0), as for any round-off perturbation in this chaotic model |

Not tested: 3D grids through physigym; multi-threaded bit-identity. BioFVM's multi-cell-per-voxel secretion is order-dependent with >1 thread, so even the old code is not reproducible there.

### Speed

#### One env, 1 thread, pinned to a P-core (5 episodes each, ms per gym step = 15 sim-min)

| config | old | new | new + reciprocal |
|---|---|---|---|
| disc (env0) | 110.9 ± 0.4 | 70.7 ± 0.8 (**1.57×**) | 63.7 ± 0.9 (1.74×) |
| C13 influx | 123.8 ± 1.8 | 80.9 ± 2.1 (**1.53×**) | 74.0 ± 2.0 (1.67×) |

The times include Python and observation building, not just the C++ step.

#### Throughput, N envs in parallel (one process per logical CPU, 1 thread each, influx config, 1 episode each)

| N, CPUs | old steps/s | new steps/s | gain | new: ms/step per env |
|---|---|---|---|---|
| 1, one P-core | 8.4 | 12.3 | 1.46× | 81 |
| 6, one per physical P-core | 42.6 | 54.6 | 1.28× | 110 |
| 12, all P-core hyperthreads | 37.7 | 58.0 | 1.54× | 207 |
| 8, E-cores only | 25.6 | 35.1 | 1.37× | 228 |
| 20, all CPUs | 46.4 | 72.8 | **1.57×** | 281 (max 341) |

Observations:
- Each env slows down when many run at once (81 → 110 ms with 6 envs): all-core turbo is lower and L3 is shared.
- With the old code, filling the hyperthreads (12 envs) *lowered* total throughput below 6 envs. The new code gains slightly from them.
- Envs on E-cores take ~2× longer per step than a lone P-core env. In a synchronous vec-env, the slowest env sets the pace. physigym's `assign_cpu_affinity` maps env_id to a core, so envs mapped to CPUs 12–19 land on E-cores.

#### Classic `project` (env0, 600 min, 3 runs)

| | old | new | gain |
|---|---|---|---|
| 1 thread | 4.00 s | 2.45 s | 1.63× |
| 3 threads | 2.22 s | 1.53 s | 1.45× |

#### Diffusion step only, by grid size (µs per step, 5 substrates)

| grid | old 1t | new 1t | gain | old 3t | new 3t | gain |
|---|---|---|---|---|---|---|
| 63×63 | 51.8 | 21.9 | 2.37× | 24.7 | 15.3 | 1.61× |
| 128×128 | 194 | 97 | 2.01× | 101 | 51 | 2.00× |
| 256×256 | 907 | 694 | 1.31× | 344 | 279 | 1.23× |

The gain shrinks at 256×256 because the field no longer fits in cache and the solve becomes memory-bound.

### Caveats

- **Seed bug (found here, fixed in the next commit):** with the disc config, the 5 seeds produced *one* identical trajectory. There were two causes, both unrelated to the LOD change:
  1. `CorePhysiCellEnv.reset(seed=…)` set `<random_seed>` only in the in-memory XML. The `x_tree.write` call was dropped in `c33595ed`, and `physicell.start()` reads the file, so PhysiCell always ran with the seed on disk (42). Training calls `reset()` with no seed, which also means 42, so training was not affected.
  2. With `action_mode="full"`, the bare env only sends `drug_1_dose`. `drug_1_x/y/radius` stayed at 0, and `add_local_substrate` skips a radius-0 disc, so the bare env never dosed. `PhysiCellModelWrapper` sets those values, so training did dose.
  
  So the disc rows above time a run with no drug. They are still a valid old-vs-new comparison, because both builds ran the same no-drug simulation. After the fix, the same seed reproduces bit-for-bit, seeds 1 and 2 diverge from gym step 1 (also with fixed actions), and the disc return goes from −54.7 to +12 / +16.
- **Precision of the numbers:** the throughput rows are one episode per process. The single-env rows have SD < 3%.
- **Reciprocal option:** only use it after checking that return distributions over many seeds are unchanged, e.g. with the paired-dt method in [`speedup_notes.md`](../speedup_notes.md) §5e.

### Reproduce

Everything is in `exploration/lod2d_bench/`:
- `drive.py EXT_DIR XML SEED N_EP OUT.json`: one physigym run.
- `summ.py DIR`: rebuilds the per-episode tables from `results/episodes/`.
- `configs/`: the disc and influx settings files.
- `bench_lod2d.cpp`: diffusion-only benchmark.
- `kern.cpp`: standalone sweep variants.

The old/new extensions were built with `pip install --no-deps --target <dir> custom_modules/extending` from the two source trees. Run from a dir containing `config/` (with the two xmls) and `data/`, with `OMP_NUM_THREADS=1`, and pin with `taskset`.

## 2. Second pass: BioFVM, PhysiCell and 3D

2026-11-17 · baseline = commit `3f61881c` (already includes part 1).

### Summary

- **Bit-identical everywhere it was checked.** Every output file of a 720-min 2D run (76/76) and a 30-min 3D run (31/31) is byte-identical to the baseline. So are obs, reward and flags at every step of 10 physigym episodes.
- **physigym (what training runs): 1.25× faster per gym step.** disc dosing 71.6 → 57.0 ms, C13 wall influx 80.4 → 64.3 ms.
- **3D: 2.7× faster on 1 thread, 2.3× on 6 threads.** The 3D LOD solver never got the 2D rework. The classic 2D binary is 1.29–1.31× faster.

### What changed

| # | Technique | Where | Classic 2D gain (cumulative) |
|---|---|---|---|
| 1 | Pass large arguments by `const&`. `is_neighbor_voxel` copied two `std::vector<double>` (malloc + free) per neighbour voxel, 4% of runtime. The interaction-rate accessors took `std::string` by value. | `core/PhysiCell_cell.{h,cpp}`, `core/PhysiCell_phenotype.{h,cpp}` | 1.064× |
| 2 | Exact pre-filter in front of `Cell::add_potentials`: skip pairs that provably have no effect (details below). Also, one cell-type name hash per neighbour instead of four in `standard_cell_cell_interactions`. | `core/PhysiCell_standard_models.cpp` | 1.134× |
| 3 | 2D x-sweep with the transposes fused into the Thomas passes (AVX2, details below). | `BioFVM/BioFVM_solvers.cpp` (`lod2d_x_block_fused`) | 1.29–1.31× |
| 4 | 3D LOD solver: x rows go through the same fused kernel; y and z are vectorised over 64 contiguous x voxels (16 AVX2 chains instead of ~4 scalar chains) with masked tails; the D=0 decay loop is contiguous. | `BioFVM/BioFVM_solvers.cpp` (LOD_3D, `fast3`) | 3D only |

**Pre-filter (2).** `add_potentials(other)` changes nothing except the scratch vector `displacement` when `distance > R` and `distance >= S`. The test `d² > L²·(1+1e-12)` with `L = max(R, S)` guarantees that the rounded `sqrt` exceeds `L`, so only no-effect pairs are skipped. Pairs with a non-finite or negative repulsion product are never skipped. `displacement` is restored as if the last pair had been visited.

**Fused x-sweep (3).** Two columns are built per step from 128-bit row loads plus `insert`/`unpack`, and the chain value stays in a register. The back substitution writes the transposed result straight into the rows. Per element the arithmetic expression and its order are unchanged.

`BIOFVM_LOD3D_SCALAR=1` selects the old 3D loops for A/B tests. Without AVX2 (`-march` without it), the old 2D code runs, and 3D uses plain loops; those are correct (0 mismatches in the harness) but give little gain (4.7 → 4.5 ms per step).

### Results

#### physigym (`exploration/lod2d_bench/drive.py`, 1 thread, pinned, 96 gym steps × 15 min, seeded random actions)

| config | baseline ms/step | new ms/step | speedup | identical steps |
|---|---|---|---|---|
| disc (seeds 1–5) | 71.6 ± 2.5 | 57.0 ± 1.3 | 1.256× | 5/5 episodes, all 96 steps |
| C13 influx (seeds 1–5) | 80.4 ± 2.2 | 64.3 ± 1.1 | 1.252× | 5/5 episodes, all 96 steps |

The time per step includes Python and observation building. Raw JSONs are in `results/physigym/`; summarise them with `tools/physigym_summ.py results/physigym`.

#### physigym, many envs at once (influx config, 1 thread per env, one process per CPU, 96 steps each)

Throughput here is the rate of a synchronous vec-env: total steps divided by the wall time of the slowest env.

| envs, CPUs | morning build `452b69e9` (steps/s) | current (steps/s) | ms/step per env (current) |
|---|---|---|---|
| 6, physical P-cores 0, 2, …, 10 | 36.5 | 68.1 | 85–89 |
| **12, P-core threads 0–11** | 48.0 / 39.1 (noisy) | **73.4** | 155–164 |
| 20, all CPUs | 41.5 | 62–67 | 182–299 (E-cores are the slow ones) |

This is why `run.py` now defaults to `--num_envs 12 --rl_threads 0`. physigym places env *i* on CPU `rl_threads + i`, so these values put the envs on CPUs 0–11.

#### Classic `project`, 2D (`configs/bench2d.xml`: env0 disc config, 63×63, 5 substrates, ~190 cells, 720 min, saves off; main-loop wall time, median of 5 interleaved runs)

| build | s | vs baseline |
|---|---|---|
| baseline | 2.92 | 1.00× |
| + by-reference (1) | 2.73 | 1.07× |
| + mechanics pre-filter (2) | 2.57 | 1.13× |
| + fused x-sweep (3) = final | 2.21–2.27 | 1.29–1.31× (three separate sessions) |
| final + `-flto=auto` | 2.21 | 1.32× (bit-identical here, not adopted, see below) |
| final + PGO | 2.25 | 1.30×, **not** bit-identical, rejected |

x-sweep alone, standalone kernel (`kernels/xsweep_variants.cpp`), 4 diffusing substrates:

| grid | old | load+insert transposes | fused (adopted) |
|---|---|---|---|
| 63×63 | 15.9 µs | 13.6 µs | 9.0 µs |
| 128×128 | 73 µs | 57 µs | 40 µs |
| 256×256 | 583 µs | 286 µs | 333 µs |

#### Classic `project`, 3D (`configs/bench3d.xml`: same model, 63×63×48 voxels, 30 min, saves off)

| threads | baseline | new | speedup |
|---|---|---|---|
| 1 | 15.45 s | 5.70 s | 2.71× |
| 6 (P-cores 0,2,…,10) | 3.41 s | 1.49 s | 2.28× |

One 3D diffusion step (harness): 4567 → 1415 µs (3.2×).

#### Where the time goes now (2D, sampling profiler)

| | baseline | final |
|---|---|---|
| diffusion | 52% | 57% |
| mechanics | 16% (`add_potentials` 13%) | ~12% (pre-filter loop 8%, `add_potentials` 3%) |
| gradients | 6% | 8% |
| secretion | 3–5% | 5% |

In 3D (final): y/z sweeps 43%, x 29%, gradients 21%. The y/z sweeps are now limited by loads and stores: the 6 MB field does not fit in L2.

### Tried, no gain or rejected

- **Exact division through FMA** (Markstein: `q=n·(1/d)` plus two residual corrections). It is correctly rounded: 0 mismatches against `/` over 2.0·10⁹ random dividends × 9970 divisors, including ±0. But it is no faster than `vdivpd` at 16, 32 or 64 rows per block. The chain was latency-bound (store → reload through the buffer), not divider-bound. Fusing the transposes fixed that instead. The code is in `kernels/xsweep_variants.cpp` and `kernels/fma_division_test.cpp`.
- **Gradient pointer cache + loop reorder:** 0.99× in 2D, 1.01× in 3D. Reverted.
- **Lazy gradients:** not bit-identical. Signals read gradients at phenotype time, after the field has changed.
- **PGO:** +0.7%, and cell state diverges from the first save (see the x87 note below).
- **LTO** (`-flto=auto`): +2.5% and bit-identical in this test, but not adopted. Its bit-identity relies on the same x87 placement luck. Also, the LTO link step may re-optimise the core files that the Makefile deliberately keeps at `-O2`.

### Findings that matter for future work

1. **The build uses FMA contraction.** GCC applies `-ffp-contract=fast` even with `-std=c++11`, so `a += c*b` becomes one `vfmadd`. Every bit-identity claim here holds only under the same contraction. New kernels write `add(mul())` and let the compiler apply the same policy; they don't hard-code `fmadd`.
2. **`-mfpmath=both` (Makefile and `setup.py`) is a reproducibility hazard.** It lets GCC compute some scalar ops on the x87 unit, at 80-bit precision and then rounded to double, which is off by 1 ulp now and then. Which ops land there depends on register allocation, so unrelated code changes can flip bits:
   - The first 3D version differed in 5 of 1.7M values because GCC put the scalar tail of one loop on x87 (`fdivrl`). Masked AVX tails fixed it.
   - The baseline itself already has x87 arithmetic in `standard_domain_edge_avoidance_interactions` and the basement-membrane code.
   - PGO's divergence is the same effect.
   - Recommendation: switch to `-mfpmath=sse`. That changes results once versus old runs, but afterwards they stop depending on code layout. I have not measured the speed effect.
3. **Mechanics is O(N²) in this model.** The mechanics voxel is hard-coded at 30 µm (`main.cpp`, `physicellmodule.cpp`). With ~1 µm cells in a 63 µm domain, nine voxels cover everything, so every cell checks every other cell. The pre-filter makes each check cheap, but cost still grows with N². A ~5 µm voxel would scale linearly. It is *not* bit-identical (it changes the order of force summation and of `state.neighbors`, hence RNG use), and I have not measured it.
4. **perf is blocked** (`perf_event_paranoid=4`). `tools/sampler.c` is a working replacement: SIGPROF with backtrace. Build with `EXTRA_FLAGS=-g` for inline-aware attribution.

### Not tested

- Bit-identity with more than 1 OpenMP thread. BioFVM's multi-cell-per-voxel secretion is order-dependent there, even in the baseline. 3D timings at 6 threads are reported, identity is not.
- 3D through physigym.
- Grids with Dirichlet nodes in 3D (the 2D influx config does exercise them).
- Runtime of a non-AVX2 build of the full program (the solver paths were checked in a harness only).
- Episodes with many more cells (the pre-filter gain should grow with N).

### Reproduce

All paths are relative to this folder:
- `tools/run_classic.sh BIN configs/bench2d.xml OUT` runs in a scratch dir and never touches `./output`.
- `tools/same_outputs.sh OUT_A OUT_B` byte-compares the outputs.
- `OMP=1 CPUS=2 tools/ab_time.sh 5 configs/bench2d.xml BIN_A BIN_B` runs an interleaved timing.
- physigym: build both extensions with `pip install --no-deps --no-build-isolation --target DIR custom_modules/extending` from the two trees, then run `exploration/lod2d_bench/drive.py DIR config/disc.xml SEED 1 out.json` from a dir with `config/` and the initial-condition CSV under `data/`.
- Baseline binary: `git worktree add --detach /tmp/base 3f61881c && make -C /tmp/base classic EXTRA_FLAGS=-g`.

## 3. Observations

2026-11-18 · commits `b8334d28` (substrates, macrophages) and `b038bec4` (cell image, scalar features, KD-tree cache).

### Summary

- In the image modes, building the observation took **17–20 ms per gym step** on top of a ~49 ms simulation step. It now takes **0.4–0.9 ms** (the upper figure is with the M1/M2 channels).
- A gym step is **1.27–1.39× faster** in `img_mc_cells_substrates` and `img_mc_cells_substrates_m1m2`.
- **The results are bit-identical.** The images are byte-for-byte the same, and so are all observations and rewards of whole episodes. The simulation itself was not touched.

### What an image observation is

At each gym step, the agent sees a stack of 64×64 uint8 images of the 63×63 µm domain:

| channels | builder | content of one pixel |
|---|---|---|
| 3, one per cell type | `get_matrix_cells` → `get_matrix(df)` | number of cells of that type in the pixel, scaled to [0, 1] |
| 5, one per substrate | `get_matrix_substrates` | highest concentration among the voxels that fall in the pixel, clipped to [0, 1] |
| 2, M1 / M2 (only in `_m1m2` modes) | `get_matrix_macrophage_polarization` | macrophages counted as M1 or M2, depending on whether anti- or pro-tumoral factor dominates at their voxel |

### Where the time went

Cost of each builder per gym step, before the change (from `tools/obs_pixel_check.py`, disc config):

| builder | before | share of a gym step (67 ms, 73 ms with M1/M2) |
|---|---|---|
| substrates | 15.6 ms | 23% |
| macrophage M1/M2 | 3.4 ms | 5% (`_m1m2` modes only) |
| cells (alive) | 1.2 ms | 2% |

The simulation step itself (`physicell.step`, C++) is about 49 ms. So in the image modes, about a quarter of every gym step was spent turning simulation data into pictures.

### Why it was slow

**1. One Python object per number.** `physicell.get_microenv(name)` returns a Python list with one `[x, y, z, concentration]` list per voxel:
- One substrate is 3,969 voxels, so it costs 3,969 lists and 15,876 Python float objects.
- Each object is allocated separately, about 30 bytes of header for 8 bytes of data.
- `np.asarray` then has to walk all of them to rebuild a numpy array.
- The substrate image does this for all 5 substrates at every step, for one useful column, the concentration.

**2. pandas on small, fixed problems.**
- The substrate image merged the 5 tables on `(x, y, z)` and then ran `groupby(["x_bin", "y_bin"]).max()`. This recomputed, on every step, a voxel-to-pixel mapping that never changes, since the mesh is fixed.
- The cell image ran a chain of pandas Series operations on ~170 rows. Each pandas operation carries roughly 50–100 µs of fixed overhead, whatever the data size: `.map`, `-`, `/`, `*`, `.astype`, `.clip`, done separately for x and y.

The arithmetic itself (binning a few thousand numbers, taking maxima, counting) takes microseconds. Almost all the time was overhead around it.

### What changed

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

### Why the results are exactly the same

Bit-identity is not luck. Each step either keeps the same floating-point operations in the same order, or uses an operation that involves no rounding.

- **Same input values.** The new C++ functions copy the very same `double`s, in the same voxel order, that `get_microenv` turned into Python floats. Python floats are float64, so nothing was ever rounded there.
- **Same binning.** `(x - x_min) / width * 63` is evaluated in float64 with the same operations in the same order. Then comes the same truncation to an integer (`astype(int)`) and the same clipping.
- **The maximum is exact.** A max only picks one of its inputs; it never rounds. So the order in which the voxels of a pixel are compared cannot change the result. `fmax` ignores NaN the way pandas `groupby().max()` does; this path was not exercised, because no NaN occurred.
- **Same counts and scaling.** Cells are counted with the same `np.add.at` into a float32 image. Adding 1.0 is exact for any realistic count. The image is then divided by the same pixel area, clipped, and converted with the same `ski.util.img_as_ubyte`.
- **Same pixels without data.** Pixels that contain no voxel, or no cell, stay 0 as before.

The simulation is not affected at all: the new functions only read memory.

### How it was verified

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

### Effect on a gym step

1 thread, 96-step episodes, median of 3 interleaved runs per version:

| observation mode | config | before | after | speedup | episode hash |
|---|---|---|---|---|---|
| `img_mc_cells_substrates` | disc | 67.2 ms | 51.0 ms | 1.32× | identical |
| `img_mc_cells_substrates` | influx | 75.1 ms | 59.1 ms | 1.27× | identical |
| `img_mc_cells_substrates_m1m2` | disc | 73.5 ms | 52.9 ms | 1.39× (noisy old runs: 70.8–76.6) | identical |
| `img_mc_cells_substrates_m1m2` | influx | 78.9 ms | 61.0 ms | 1.29× | identical |

With 12 envs in parallel, each env does the same work per step. The same per-step saving should therefore carry over to vec-env throughput, but that was not measured.

The scalar modes do not use these builders. They read the substrates through the same new functions: `_microenv_array(name)` returns the same (N, 4) `[x, y, z, conc]` array as `np.asarray(get_microenv(name))`, byte for byte. With it, `get_substrates_scalars` takes 0.17 ms instead of 7 ms. The other scalar and cluster features use the same helper, and the cached KD-tree.

### What is left

- **The whole observation, ~1.4 ms** in `img_mc_cells_substrates_m1m2`. pandas accounts for 0.54 ms of it: building the cell DataFrame (0.15 ms), the alive/dead filters (0.24 ms) and the tumour count (0.14 ms). Replacing pandas, by Polars for example, could save under 1% of a step, and every user of `df_alive` would have to change.
- **The simulation itself, ~49 ms.** This is now ~95% of a gym step in the image modes, so further gains must come from the C++ side (see part 2).

### Reproduce

From a directory containing `config/` and the initial-condition CSVs under `data/`:

```bash
git show 17d13812:custom_modules/physigym/physigym/envs/physicell_model.py > /tmp/old_model.py
SP=$(python -c "import extending, os; print(os.path.dirname(os.path.dirname(extending.__file__)))")
taskset -c 2 python exploration/perf_bench/tools/obs_pixel_check.py $SP config/disc.xml /tmp/old_model.py 1,2,3
taskset -c 2 python exploration/perf_bench/tools/obs_episode_ab.py  $SP config/disc.xml img_mc_cells_substrates /tmp/old_model.py 3
```

After changing `physicellmodule.cpp`, the extension must be reinstalled in the venv: `pip install --no-deps --no-build-isolation custom_modules/extending`. Otherwise the slower fallback path is used.

### Port to the PhysiGym repo models

The same two getters and the same numpy code went into the sibling PhysiGym repo (commits `96bfa1c`, `08381a5`):
`tumor_immune_tcells_v2` (identical to this tree), `tumor_immune_paper`, `tumor_immune_tcells`,
`tumor_immune_base`, `txtbook_immune` and `tibbue`. `episode`, `template` and `tutorial` read substrates only
in render code and were left alone.

- Checked against each model's previous `physicell_model.py` on a mock simulator: 300 checks, 0 differing
  bytes. Grids 64×64, 50×50 and 33×47; 1 and 3 z-layers; with and without NaN; every observation mode.
- Mock timings (50×50 mesh, 3 substrates): substrate image 5.8 → 0.1 ms, substrate scalars 1.3 → 0.01 ms,
  `tumor_immune_base` image observation 7.4 → 1.1 ms, `tibbue` observation 4.0 → 1.3 ms.
- Not run on the real simulator. Each model's extension must be rebuilt to get the getters; without them
  the code falls back to `get_microenv` with the same results.

## 4. Crash fixes and reset

These change no results. Each fix touches only code that ran on freed memory or did no work.

- **Neighbour-list use-after-free on reset** (`a5f46ebf`, `physicellmodule.cpp`). On `physicell.start(reload=True)`,
  `die()` → `delete_cell()` → `remove_self_from_all_neighbors()` dereferences every `Cell*` in `state.neighbors`.
  That list is rebuilt only in the cell's own velocity update. Neighbour lists are asymmetric: the
  interaction range depends on radius and type. So a cell can still list a neighbour deleted since then
  (death, lysis, kill). The reload now empties every list before deleting cells. This was the "second,
  separate crash in the reset path" in [docs/DEBUGGING_RANDOM_POLICY_SEGFAULT.md](../../docs/DEBUGGING_RANDOM_POLICY_SEGFAULT.md).
- **The same use-after-free mid-episode** (`72bdb669`, `core/PhysiCell_cell.cpp`). Upstream
  `remove_self_from_all_neighbors` cleaned only the lists of the deleted cell's own neighbours. A cell X
  that listed it without being listed back kept a dangling pointer until X's next velocity update. If X
  was deleted in that window (e.g. two cells eaten in the same mechanics step), X's cleanup read freed
  memory. Now the deleted cell is erased from every cell's list, one pass per deletion. Results: 97/97
  identical step hashes in 6 physigym episodes (disc, influx). AddressSanitizer: no errors in ~4,700
  physigym steps.
- **1 s sleep on every reset** (`dc998f4c`, `modules/PhysiCell_geometry.cpp`). `load_cells_from_pugixml` ran
  `system("sleep 1")` so console output could be read. A physigym reset went from 1030 ms to 11–24 ms. In a
  synchronous vec-env that second stalled every env.

The PhysiGym repo's own `PHYSICELL/` copy does not have parts 2 and 4 yet.

## 5. Sample projects against upstream PhysiCell

2026-11-19. Results and plots are in [BENCHMARKS.md](../../BENCHMARKS.md#against-upstream-physicell-the-sample-projects); raw data and scripts in `sample_projects/`.

- Baseline: upstream PhysiCell at commit `69a23dbe` (1.14.2 state), built with each project's own Makefile. The fork: `git archive HEAD` with the same `main.cpp`, `custom_modules/` and `config/`, built with the fork's `make classic`.
- The fork's Makefile needed two additions by hand: `physimess` links the PhysiMeSS addon objects (`addons/PhysiMeSS/*.cpp`, rules copied from the upstream project Makefile, added to `ALL_OBJECTS`), and `cancer_immune` needs a rule for its own `cancer_immune_3D.o`. Both build and run.
- Third tree, "BioFVM only": `git archive HEAD` of the fork with `core/` and `modules/` replaced by upstream's, built with `make classic CFLAGS="-march=native -O3 -fomit-frame-pointer -fopenmp -m64 -std=c++11" SAFE_COMPILE_COMMAND="g++ <same flags>"`. The fork's Makefile otherwise defaults to `-mfpmath=both` and `-O2` for core/modules, which would have mixed compiler settings into the BioFVM comparison. Upstream's core compiles unchanged against the fork's BioFVM headers.
- Runners: `runbench_3way.py THREADS CPUS OUT` times upstream, BioFVM only and full fork alternately (3 reps, same simulated minutes from the earlier calibration, which took the upstream build to ~10 s); `runbench_par.py` runs all 17 at once on CPUs 0–16, the builds of one project alternating on its own CPU; `runbench_sweep.py` runs 1, 2, 3, 4, 6 threads on three projects.
- **Start-up sleep.** Upstream's `load_cells_from_pugixml` runs `system("sleep 1")`; the fork removed it. A first set of timings included that second for upstream only, which inflated short runs (`custom_division` 7.4×, `asymmetric_division` 12.4×; BioFVM-only 1.4× and 3.0×, because its upstream core also sleeps). All four timing passes were rerun with a no-op `sleep` first on `PATH` (`fakebin/sleep`): `system()` resolves `sleep` through `PATH`, so the upstream binaries stay unmodified. The first results are in `results/with_sleep/`.
- Seed study (`multi_seed.py 30`, then `analyse_seeds.py`): 17 projects × 30 seeds × 2 builds, 16 runs at a time, same simulated time as the single-thread timing, no saves except the last frame. Results and plots are in BENCHMARKS.md. The effect-size plot of a first version was dropped: an unpaired bootstrap CI is about ±0.5 SD for any 30-vs-30 comparison, even for identical samples, so it said nothing. The paired per-seed difference and the scatter against y = x replaced it.
- A first chaining script waited with `pgrep -f runbench.py`, which also matches the shell that contains that text, and sat idle for ~25 minutes. Waiters should poll a done-file, not `pgrep -f`.

## Tools

In `tools/`:

- `sampler.c`: LD_PRELOAD SIGPROF sampler with call stacks (perf is blocked here, `perf_event_paranoid=4`).
  `gcc -O2 -shared -fPIC -o sampler.so sampler.c`, then
  `SAMPLER_EXE=project SAMPLER_OUT=prof LD_PRELOAD=./sampler.so ./project cfg.xml`.
  `python3 stacks.py prof prof.maps ./project` prints inclusive time and the callers of libc/hash-map time.
  Build the binary with `EXTRA_FLAGS=-g` (no codegen change) so addr2line can resolve inlined frames.
- `run_classic.sh`, `same_outputs.sh`, `ab_time.sh`: run the classic binary in a scratch dir, byte-compare outputs, interleaved A/B timing.
- `matdiff.py A.mat B.mat`: value-level diff of two BioFVM .mat files (which rows, how many ulps).
- `physigym_summ.py DIR`: per-step hash identity and ms/step from `exploration/lod2d_bench/drive.py` JSONs.
- `obs_pixel_check.py`, `obs_episode_ab.py`: old vs new observation builders, pixel by pixel and as whole-episode hashes (part 3).
