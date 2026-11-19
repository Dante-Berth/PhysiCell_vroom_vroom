# Speedups, benchmarks and correctness

This fork speeds up PhysiCell, BioFVM (its diffusion solver) and the physigym observation code. The rule:
**a speedup only counts if it gives the same results as the reference.** Every speed number below has a
matching correctness check, bit-for-bit wherever the table says "identical".

Details live in two files:
- [exploration/perf_bench/REPORT.md](exploration/perf_bench/REPORT.md): the 2026-11 work (techniques, every table, how to reproduce).
- [docs/dev-notes/HISTORY.md](docs/dev-notes/HISTORY.md): the 2026-05 to 07 work (CPU BioFVM rewrite, the `make verify` bug hunt, CUDA port).

GPU runbook: [BioFVM/CUDA_GPU_NOTES.md](BioFVM/CUDA_GPU_NOTES.md). New machine: [docs/dev-notes/SETUP.md](docs/dev-notes/SETUP.md).

## What got faster

Measured on an i7-13800H, physigym env with the disc dose (63×63, 5 substrates), 1 thread pinned to a P-core
unless stated. "Step" is one gym step (15 simulated minutes), including Python and observation building.

| when | what | effect | correctness |
|---|---|---|---|
| 2026-05/06 | BioFVM CPU: SoA layout, flat Thomas coefficients, compact D>0 / D=0 lists, lazy AoS↔SoA sync, fused secretion | classic run 16.6 → 10.2 s (1.63×, 1 thread); physigym random policy 215 → 52 ms/step at 8 threads (4.1×) | `make verify` PASS (5e-14), same cell counts |
| 2026-06 | CUDA GPU-resident diffusion (dual backend, CPU fallback) | only large 3D grids: 1.1× @256K, 1.6× @2M, 2.0× @4M voxels vs 32-thread CPU | 0.000e+00 vs CPU solver |
| 2026-11 part 1 | LOD_2D sweeps vectorised, Dirichlet voxel cache, contiguous D=0 decay, gradient loop | 110.9 → 70.7 ms/step (1.57×) | 10 episodes, every step identical |
| 2026-11 part 2 | by-ref hot calls, exact mechanics pre-filter, fused x-sweep, 3D LOD vectorised | 71.6 → 57.0 ms/step (1.26×); 3D 2.7× (1 thread) / 2.3× (6 threads) | 10 episodes + all classic 2D/3D outputs byte-identical |
| 2026-11 part 3 | observations: raw-buffer substrate getters, numpy binning, cached KD-tree | image modes 67.2 → 51.0 ms/step (1.27–1.39×); scalar modes ~57 → ~49 ms | 0 / 30.7 M pixels differ, episode hashes identical |
| 2026-11 part 4 | removed the 1 s sleep after loading cells; fixed two neighbour-list use-after-free crashes (reset and mid-episode) | reset 1030 → 11–24 ms | 97/97 step hashes, AddressSanitizer clean |

**Net, one env:** 110.9 ms → ~49 ms per gym step since 2026-11-17 (~2.3×). ~49 ms of that is now the C++
simulation step: diffusion ~57%, mechanics ~12%, gradients ~8%. Observation building is 0.4–1.4 ms.
**Many envs:** 12 envs on the P-core threads, influx config: 37.7 → 58.0 → 73.4 gym steps/s (before part 1,
after part 1, after part 2). `run.py` therefore defaults to `--num_envs 12 --rl_threads 0`. Envs on E-cores
run ~1.6× slower and set the pace of a synchronous vec-env.

Against pristine upstream PhysiCell on its 17 sample projects the fork is **3.5× faster on average on one thread (1.0–12.4×)**, see [below](#against-upstream-physicell-the-sample-projects).

The part 3 observation code is also in the PhysiGym repo models (mock-simulator check only, see REPORT.md part 3).

## Against upstream PhysiCell: the sample projects

2026-11-19. This fork (`dde2a47e`) against pristine upstream PhysiCell 1.14.2, on the 17 buildable projects of
[`sample_projects/` at upstream commit `69a23dbe`](https://github.com/MathCancer/PhysiCell/tree/69a23dbe7eaac4f41dc9548ad85072eff7921a03/sample_projects)
(that commit is the 1.14.2 state). i7-13800H, g++ 11.4 `-O3 -march=native`, each project built with the same flags in both trees
(the fork keeps `-O2` for core/modules as shipped), median of 3 runs, upstream and fork alternating.

![Speedup per project](docs/img/sample_projects_speedup.png)

| project | sim. minutes | 1 thread, idle machine: upstream → fork (s) | 1 thread, all 17 at once (s) | 6 threads on P-cores (s) | final agents |
|---|---|---|---|---|---|
| asymmetric_division | 687 | 4.10 → 0.33 (**12.4×**) | 6.6 → 0.7 (9.9×) | 2.62 → 0.74 (3.5×) | 9 |
| template | 1843 | 8.08 → 0.84 (**9.6×**) | 22.6 → 3.4 (6.7×) | 6.37 → 2.47 (2.6×) | 11 |
| custom_division | 968 | 1.90 → 0.26 (**7.4×**) | 2.5 → 0.5 (4.8×) | 1.86 → 0.66 (2.8×) | 5 |
| biorobots | 382 | 9.57 → 2.07 (**4.6×**) | 18.9 → 4.0 (4.8×) | 9.89 → 3.51 (2.8×) | 489 |
| episode | 425 | 9.24 → 2.00 (**4.6×**) | 23.5 → 4.1 (5.7×) | 10.06 → 2.98 (3.4×) | 36 |
| immune_function | 848 | 2.78 → 0.70 (**4.0×**) | 4.6 → 1.3 (3.5×) | 2.53 → 0.84 (3.0×) | 21 |
| worm | 582 | 5.54 → 1.42 (**3.9×**) | 12.9 → 4.9 (2.6×) | 3.44 → 1.36 (2.5×) | 261 |
| pred_prey_farmer | 1319 | 8.42 → 2.37 (**3.6×**) | 22.3 → 9.8 (2.3×) | 7.76 → 3.62 (2.1×) | 107 / 109 |
| heterogeneity | 295 | 10.14 → 3.12 (**3.2×**) | 21.4 → 7.6 (2.8×) | 9.35 → 3.61 (2.6×) | 907 |
| cancer_immune | 6 | 18.59 → 5.82 (**3.2×**) | 38.2 → 10.2 (3.7×) | 9.75 → 2.24 (4.3×) | 18317 |
| celltypes3 | 1292 | 8.94 → 2.98 (**3.0×**) | 15.4 → 5.0 (3.1×) | 10.93 → 6.86 (1.6×) | 129 |
| cancer_biorobots | 451 | 9.44 → 3.26 (**2.9×**) | 23.4 → 8.2 (2.9×) | 9.74 → 4.12 (2.4×) | 604 |
| mechano | 472 | 6.61 → 2.28 (**2.9×**) | 14.4 → 5.9 (2.4×) | 4.04 → 1.71 (2.4×) | 602 |
| rules_sample | 232 | 8.48 → 4.20 (**2.0×**) | 22.9 → 14.4 (1.6×) | 6.16 → 3.49 (1.8×) | 1299 |
| interactions | 842 | 11.03 → 5.78 (**1.9×**) | 22.4 → 10.2 (2.2×) | 11.04 → 6.68 (1.7×) | 908 |
| virus_macrophage | 556 | 9.33 → 5.53 (**1.7×**) | 27.3 → 14.4 (1.9×) | 8.65 → 6.18 (1.4×) | 1056 |
| physimess | 8 | 9.47 → 9.42 (**1.0×**) | 21.1 → 14.1 (1.5×) | 9.60 → 9.14 (1.1×) | 1931 |
| **geometric mean** | | **3.5×** (1.0–12.4×) | **3.2×** (1.5–9.9×) | **2.3×** (1.1–4.3×) | |

- **Idle machine:** one project at a time, `taskset` to one P-core, `OMP_NUM_THREADS=1`. This is the headline column.
- **All 17 at once:** every project on its own CPU (0–16, which includes E-cores). For each project the two builds alternate on the *same* CPU, so the ratio is fair even where the core is slow. It is the physigym vec-env situation: speedups drop a little (3.5× → 3.2×) because the L3 cache and turbo budget are shared.
- **6 threads:** `OMP_NUM_THREADS=6` pinned to the 6 physical P-cores. Each column calibrates its own simulated time to ~10 s of upstream, so the minutes in column 2 apply only to the idle-machine column.
- Everything else is as shipped: saves reduced to the first and last frame, SVG off, same seeds as the project configs.

### Thread scaling

![Thread scaling](docs/img/sample_projects_threads.png)

The fork on **1 thread is already about as fast as upstream on 6**: biorobots 2.2 s vs 3.4 s, heterogeneity 3.1 s vs 3.2 s, template 0.9 s vs 3.3 s.
Extra threads help the fork far less than upstream (biorobots 2.2 → 1.3 s at 6 threads, upstream 9.9 → 3.4 s) because the fork has removed
most of the work these small grids (63×63 to 100×100 voxels) give to OpenMP. For `template` more threads even make it slower (0.9 → 1.4 s). **For many small
simulations, run one single-thread process per core** (what physigym's vec-env does) instead of threading one simulation.

### Correctness against upstream

- **Not bit-identical to upstream.** The fork's BioFVM differs from pristine upstream at ~5e-14 (floating-point reassociation, see [HISTORY.md §2](docs/dev-notes/HISTORY.md#2-the-make-verify-discrepancy-resolved)),
  and a few model decisions amplify it. 15 of the 17 projects wrote different `.mat` bytes at the end of the run; `episode` writes into
  `output/episodeNNNNNNNN/` and was not compared.
- **Same biology, tested over 30 seeds** (`random_seed` = 1…30, both builds, same simulated time as the timing table, 1,020 runs, none failed).
  Metric: number of agents at the end of the run.

  ![Per-seed scatter](docs/img/sample_projects_seeds_scatter.png)

  ![Paired difference](docs/img/sample_projects_seeds_effect.png)

  - **Same seed, same count in 15 of 17 projects (30/30 seeds).** The `.mat` bytes differ (~5e-14), but the cell decisions did not change at this horizon.
  - **`interactions`: 21/30 seeds identical** (largest gap 10 agents, mean gap −0.4, SD over seeds 21.7). **`pred_prey_farmer`: 4/30 identical** (largest gap 10, mean gap −0.7, SD over seeds 17.7).
    There the trajectories separate, the usual sensitive dependence on rounding, but the spread of results over seeds is the same: means 923.7 vs 923.3 and 100.6 vs 99.9,
    Mann–Whitney p = 0.98 and 0.97, Wilcoxon signed-rank on the paired differences p = 0.48 and 0.52.
  - **No test rejects equality:** 0 of 15 Mann–Whitney tests below 0.05 (smallest p = 0.96; 2 projects are constant and equal), Kolmogorov–Smirnov agrees. Note the limit of the test: with 30 seeds per build it can only exclude differences larger than ~0.5 SD across seeds when treating the builds as independent samples; the paired comparison above is the sharper evidence.
  - `episode` (36 agents) and `worm` (261) give the same count for every seed in both builds: the seed does not change that outcome (`episode`'s `main.cpp` has no `SeedRandom` call).
  - Not tested: other metrics (positions, per-type counts), longer horizons (the divergence grows with time), more than 1 thread.
- **Bit-identity claims elsewhere in this file** are against the previous version of the fork at 1 thread.
- **`physimess` (1.0×)** is almost all setup and fibre mechanics, which the fork did not touch; the other lower ones (`virus_macrophage` 1.7×, `interactions` 1.9×) are dominated by cell-cell interactions and mechanics, not diffusion.
- **`worm` segfaulted once in 3 runs at 6 threads, in both the upstream and the fork build** (same repetition). It looks like an upstream threading problem in that sample; it was not investigated, and the median ignores the crashed run.

Reproduce: `exploration/perf_bench/sample_projects/` holds `build.sh`, the four runners (`runbench*.py`), `plot.py` and the raw results
(`results/*.json`). The scripts expect a work directory with `base/` (upstream checkout) and `ours/` (`git archive HEAD`); `physimess` needs the
PhysiMeSS objects and `cancer_immune` its own custom object added to our Makefile, which the build script does not do (see REPORT.md part 5).

## Known limits

- **Bit-identity holds at 1 OpenMP thread.** With more threads, BioFVM's multi-cell-per-voxel secretion is
  order-dependent, even in upstream PhysiCell.
- **FMA contraction and `-mfpmath=both`.** GCC contracts `a += c*b` to FMA; identity claims hold only under the
  same flags. `-mfpmath=both` puts some scalar ops on x87, so unrelated code changes can flip 1 ulp. That is why
  PGO was rejected and LTO was not adopted. Switching to `-mfpmath=sse` would fix it, at the cost of one change
  of results versus old runs.
- **Opt-in, not identical:** `BIOFVM_LOD_RECIPROCAL=1` (1.67–1.74× in part 1) and a larger `dt_diffusion`
  (see [exploration/speedup_notes.md](exploration/speedup_notes.md) §5). Both change trajectories; check return
  distributions over many seeds before using them.
- **Mechanics is O(N²) in this model:** the 30 µm mechanics voxel covers the whole 63 µm domain.

## Reference and accelerated trees

| Tree | Role |
|------|------|
| `BioFVM copy/` | **Original / reference** BioFVM, untouched. *(Untracked on purpose: a local reference copy to diff against.)* |
| `BioFVM/` | **Accelerated** BioFVM: CPU optimizations plus the dual-backend GPU solver. |

The `*_baseline.cpp` files in `BioFVM/` are the original algorithm compiled against the *current* header
(same ABI), so the original and optimized builds link against the same core objects.

## Commands

**BioFVM CPU, original vs optimized:**
```
make benchmark        # wall time: project_orig vs project_opt on one episode
make verify           # correctness: same run, diff the output fields (pinned to 1 thread)
```

**GPU:**
```
make test-cuda              # unit: kernel vs independent reference Thomas solver
make test-cuda-integration  # engine: diffusion / diffusion+secretion / interleaved reads
make bench-cuda             # wall time + transfer counts, CPU two-call vs GPU-resident
make test-cuda-gpu          # (needs nvcc) build & run kernels on a real device
make bench-cuda-gpu         # (needs nvcc) real-GPU wall time vs CPU
make test-gpu-autoselect[-gpu]  # size-based GPU solver selection
```
`initialize_microenvironment` picks the GPU solver only with a CUDA build, a 3D grid and
≥ `BIOFVM_GPU_MIN_VOXELS` voxels (default 1,000,000). The physigym model (2D, 4K voxels) never uses it.

**Three-way micro-benchmark:** `make bench3` (or `bench3-ref` / `bench3-cpu` / `bench3-gpu`) times just the
diffusion+secretion loop of `benchmark_biofvm.cpp` against reference, CPU-opt and GPU. Pass
`ARGS="NX NY NZ AGENTS STEPS"`. 4M voxels, 32 threads: ref 84.1 / cpu 36.2 / gpu 21.2 ms per step.

**Mechanics:**
```
make verify-mech   # baseline vs optimized mechanics, 1 thread; diffs cells AND microenvironment -> 0.000e+00
make bench-mech    # wall-time A/B
```
Both use the same `project` binary; `PHYSICELL_MECH_BASELINE=1` selects the frozen
`Cell::add_potentials_baseline`. Rebuild `PhysiCell_cell_container.o` with `-DPHYSICELL_PROFILE_STEP` for a
per-phase breakdown of `update_all_cells`.

**Whole-run and physigym A/B** (part 1–3 tools, in `exploration/perf_bench/tools/` and `exploration/lod2d_bench/`):
- `tools/run_classic.sh BIN CFG OUT` + `tools/same_outputs.sh A B`: byte-compare every output file of two builds.
- `tools/ab_time.sh N CFG BIN_A BIN_B`: interleaved timing.
- `lod2d_bench/drive.py`: seeded physigym episodes with per-step hashes of obs, reward and flags.
- `tools/obs_pixel_check.py`, `tools/obs_episode_ab.py`: old vs new observation builders.
- `tools/sampler.c`: sampling profiler (perf is blocked on this machine).

## How to add a speedup

1. Profile first, with wall-clock timers or `tools/sampler.c`. Callgrind understates diffusion badly: the Thomas
   chains run at low IPC.
2. Add the correctness check before timing:
   - BioFVM: extend `BioFVM/tests/test_diffusion_cuda_integration.cpp`, or run `make verify`.
   - PhysiCell core: keep the original as a `*_baseline` function behind an env var and run `make verify-mech`.
   - Whole program: compare all output files, or per-step physigym hashes.
3. Only once it matches, report the speedup.
4. **Pin threads and cores** (`OMP_NUM_THREADS=N`, `taskset`). Oversubscription, E-cores and link-order alignment
   each move timings by 10% or more. The Makefile pins alignment of the hot BioFVM objects for this reason.
5. After any header change, `rm -f *.o`: the Makefile has no header dependencies.
6. After changing `custom_modules/extending/physicellmodule.cpp`, reinstall the extension
   (`pip install --no-deps --no-build-isolation custom_modules/extending`), or physigym runs the old code.

## Repo hygiene

Large research/experiment outputs (`data/`, `wandb_csv_exports/`, root-level `*.csv`/`*.png`/`*.pdf`/`*.py`) are
**git-ignored**: they are RL experiment data and must never enter history. Real simulation inputs under `config/`
(e.g. `config/cell_rules.csv`) are kept.
