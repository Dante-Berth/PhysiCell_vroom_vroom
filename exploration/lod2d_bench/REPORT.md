# LOD_2D kernel speedup: test and benchmark report

2026-11-17 · commit `bbade8eb` (new) vs. the same tree with that commit reverted (old) · i7-13800H

## Summary

- **Correctness:** the new build is bit-identical to the old one. Every observation, reward and termination flag matches over 10 physigym episodes (2 configs × 5 seeds × 97 steps), and all 17 output files of a classic 600-min run match byte for byte.
- **One env, 1 thread:** physigym runs **1.53–1.57× faster** (111 → 71 ms per gym step with the disc dose; 124 → 81 ms with the C13 wall influx).
- **Whole machine, 20 envs at once:** **46 → 73 gym steps/s (1.57×)**.
- **Opt-in `BIOFVM_LOD_RECIPROCAL=1`:** 1.67–1.74×, but it is *not* bit-identical. Trajectories split from the default after 20–24 gym steps, and I have not checked whether it changes the statistics.

## What was tested

| Test | Result |
|---|---|
| physigym `ModelPhysiCellEnv`, disc dosing (env0), seeds 1–5, 1440 min, seeded random actions: SHA-256 hash of obs + reward + flags at every step, old vs new | 5/5 episodes identical at all 97 steps |
| Same with the C13 wall influx (`drug_1_influx=1`, `drug_D=30`), where the Dirichlet wall is turned on and off by the action each step. This exercises the new Dirichlet voxel cache | 5/5 identical at all 97 steps |
| Classic `project`, env0, 600 min, 1 thread: all `output*.mat` | 17/17 files byte-identical |
| Commit built on its own (HEAD + committed files only, clean tree) | compiles, byte-identical output |
| `make test-cuda-integration`, `test-spectral`, `test-gpu-autoselect` | PASS |
| `BIOFVM_LOD_RECIPROCAL=1` vs default | first difference at gym step 24 (disc) / 20–22 (influx); single-episode returns then differ widely (e.g. −54.7 vs −26.0), as for any round-off perturbation in this chaotic model |

Not tested: 3D grids through physigym; multi-threaded bit-identity. BioFVM's multi-cell-per-voxel secretion is order-dependent with >1 thread, so even the old code is not reproducible there.

## Speed

### One env, 1 thread, pinned to a P-core (5 episodes each, ms per gym step = 15 sim-min)

| config | old | new | new + reciprocal |
|---|---|---|---|
| disc (env0) | 110.9 ± 0.4 | 70.7 ± 0.8 (**1.57×**) | 63.7 ± 0.9 (1.74×) |
| C13 influx | 123.8 ± 1.8 | 80.9 ± 2.1 (**1.53×**) | 74.0 ± 2.0 (1.67×) |

The times include Python and observation building, not just the C++ step.

### Throughput, N envs in parallel (one process per logical CPU, 1 thread each, influx config, 1 episode each)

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

### Classic `project` (env0, 600 min, 3 runs)

| | old | new | gain |
|---|---|---|---|
| 1 thread | 4.00 s | 2.45 s | 1.63× |
| 3 threads | 2.22 s | 1.53 s | 1.45× |

### Diffusion step only, by grid size (µs per step, 5 substrates)

| grid | old 1t | new 1t | gain | old 3t | new 3t | gain |
|---|---|---|---|---|---|---|
| 63×63 | 51.8 | 21.9 | 2.37× | 24.7 | 15.3 | 1.61× |
| 128×128 | 194 | 97 | 2.01× | 101 | 51 | 2.00× |
| 256×256 | 907 | 694 | 1.31× | 344 | 279 | 1.23× |

The gain shrinks at 256×256 because the field no longer fits in cache and the solve becomes memory-bound.

## Caveats

- **Seed bug (found here, fixed in the next commit):** with the disc config, the 5 seeds produced *one* identical trajectory. There were two causes, both unrelated to the LOD change:
  1. `CorePhysiCellEnv.reset(seed=…)` set `<random_seed>` only in the in-memory XML. The `x_tree.write` call was dropped in `c33595ed`, and `physicell.start()` reads the file, so PhysiCell always ran with the seed on disk (42). Training calls `reset()` with no seed, which also means 42, so training was not affected.
  2. With `action_mode="full"`, the bare env only sends `drug_1_dose`. `drug_1_x/y/radius` stayed at 0, and `add_local_substrate` skips a radius-0 disc, so the bare env never dosed. `PhysiCellModelWrapper` sets those values, so training did dose.
  
  So the disc rows above time a run with no drug. They are still a valid old-vs-new comparison, because both builds ran the same no-drug simulation. After the fix, the same seed reproduces bit-for-bit, seeds 1 and 2 diverge from gym step 1 (also with fixed actions), and the disc return goes from −54.7 to +12 / +16.
- **Precision of the numbers:** the throughput rows are one episode per process. The single-env rows have SD < 3%.
- **Reciprocal option:** only use it after checking that return distributions over many seeds are unchanged, e.g. with the paired-dt method in `speedup_notes.md` §5e.

## Reproduce

Everything is in `exploration/lod2d_bench/`:
- `drive.py EXT_DIR XML SEED N_EP OUT.json`: one physigym run.
- `summ.py DIR`: rebuilds the per-episode tables from `results/episodes/`.
- `configs/`: the disc and influx settings files.
- `bench_lod2d.cpp`: diffusion-only benchmark.
- `kern.cpp`: standalone sweep variants.

The old/new extensions were built with `pip install --no-deps --target <dir> custom_modules/extending` from the two source trees. Run from a dir containing `config/` (with the two xmls) and `data/`, with `OMP_NUM_THREADS=1`, and pin with `taskset`.
