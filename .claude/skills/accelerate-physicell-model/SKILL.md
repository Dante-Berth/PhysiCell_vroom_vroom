---
name: accelerate-physicell-model
description: How to make a PhysiCell model run faster on the vroom fork (BioFVM SoA/LOD solver, mechanics pre-filter, dt_diffusion check, thread placement, one process per core, optional GPU), with the measured gains and the correctness check each one needs. Use before changing a solver, a dt, a build flag or a thread setting, and when a model feels slow.
---

# Accelerating a PhysiCell model on the vroom fork

Rule of the repo: a speedup counts only if the results match the reference. Time nothing before you have a check.
All numbers below come from `BENCHMARKS.md` and `exploration/perf_bench/REPORT.md` (i7-13800H, median of 3 or more runs, one pinned P-core unless stated). Read those two files for tables, commits and reproduction scripts.

## Workflow

1. **Measure the baseline.** Idle machine, `OMP_NUM_THREADS=1 taskset -c 0 ./project config.xml`, median of 3 runs. For physigym use `exploration/lod2d_bench/drive.py` (ms per gym step, per-step hashes of obs, reward, flags).
2. **Profile.** Use wall-clock timers or `exploration/perf_bench/tools/sampler.c` (SIGPROF, build with `EXTRA_FLAGS=-g`). `perf` is blocked on this machine and callgrind understates diffusion, because the Thomas chains run at low IPC. Rebuild `PhysiCell_cell_container.o` with `-DPHYSICELL_PROFILE_STEP` for the phases of `update_all_cells`.
3. **Pick the technique from where the time goes** (ladder below).
4. **Write the correctness check first** (section "Correctness"), then time.
5. **Report** the number with n, machine, thread count and the check that passed.

## Where the time goes, and what to do

Typical 2D physigym model today: diffusion about 57%, mechanics 12%, gradients 8%, observations 0.4 to 1.4 ms per step.

| Cost | Technique (already in the fork unless marked opt-in) | Measured gain |
|---|---|---|
| Diffusion | BioFVM CPU rewrite: SoA layout, flat Thomas coefficients, compact D>0 and D=0 lists, lazy AoS/SoA sync, fused secretion | classic run 16.6 to 10.2 s (1.63x); physigym random policy 215 to 52 ms/step at 8 threads (4.1x) |
| Diffusion, 2D | Vectorised LOD_2D sweeps, Dirichlet voxel cache, contiguous D=0 decay | 110.9 to 70.7 ms/step (1.57x) |
| Diffusion, 2D and 3D | By-reference hot calls, fused x-sweep, vectorised 3D LOD | 71.6 to 57.0 ms/step (1.26x); 3D 2.7x on 1 thread |
| Mechanics | Exact pre-filter on a packed per-voxel copy of `agent_grid`, one SIMD pass per voxel | 1.04 to 1.06x (December); part of the 1.26x above |
| Gradients | Computed lazily, only when a signal reads them | 1.09x |
| Reset | Removed `system("sleep 1")` after loading cells from CSV | reset 1030 to 11 to 24 ms |
| Observations | Raw-buffer substrate getters, numpy binning, cached KD-tree | image modes 67.2 to 51.0 ms/step |
| Big 3D grids only | CUDA solver, picked at run time when the grid is 3D and has at least `BIOFVM_GPU_MIN_VOXELS` voxels (default 1,000,000) | 1.1x at 256K voxels, 1.6x at 2M, 2.0x at 4M; never used by a 2D model |
| Large `dt_diffusion` (opt-in) | Fewer diffusion steps per mechanics step; decide with `exploration/dt_check` | changes trajectories, see below |
| Opt-in solvers | `BIOFVM_SOLVER=cn_adi` (2D, needs r = D dt / dx^2 at most 1), `BIOFVM_CELL_STEP=exp_strang`, `BIOFVM_LOD_RECIPROCAL=1` | LOD_RECIPROCAL 1.67 to 1.74x in part 1; none of these is bit-identical |

Net for the lot 6 disc model: 110.9 to about 49 ms per gym step (2.3x), 12 envs from 37.7 to 73.4 gym steps/s.
Against upstream PhysiCell on 17 sample projects (1 thread): BioFVM alone 2.52x geometric mean (1.0 to 8.8x), full fork 3.05x. Diffusion-heavy projects gain most (template 10.5x), fibre mechanics gains nothing (physimess 1.0x). A model with few substrates and many cells will gain less than one with many substrates on a fine grid, so profile before you promise a factor.

## Choosing dt_diffusion

A larger dt_diffusion is the biggest free gain for a new model and the one most likely to be wrong. Use `exploration/dt_check`:

1. Build: `exploration/dt_check/build.sh` gives `dt_check_harness`.
2. Run `dt_check.py PROJECT_DIR --harness ...`. It checks (1) admissibility from the XML, (2) stability indicators, (3) a strict field test against a Richardson reference, (4) a paired-seed test (`exploration/dt_seeds`) on the quantity you care about (cell counts, Phi).
3. Keep the value only if all four pass. Name the validated value in the model README.

LOD (the default solver) is unconditionally stable but loses accuracy when D dt / dx^2 is large, so stability is not the criterion. The field test is.

## Threads and placement

- One simulation, big grid: one thread per physical P-core, `OMP_NUM_THREADS=6 OMP_PROC_BIND=true taskset -c 0,2,4,6,8,10 ./project`, and the same value in `<omp_num_threads>`. Never all logical CPUs, never E-cores (20 to 60% slower, 45 to 270% with all 20 threads), hyper-threading gains nothing.
- Small grids (63x63 to 100x100): 1 thread is fastest for `template` (1.92 s against 2.92 s on 6 threads).
- Many simulations (RL, seed sweeps, gates): one single-thread process per core, each in its own cwd because output goes to `output/` relative to the cwd. The fork on 1 thread is about as fast as upstream on 6. On a synchronous vec-env the E-cores (1.6x slower) set the pace, so use P-core threads only. `run.py` defaults to 12 envs with `--rl_threads 0`.
- Keep `schedule(static)`. A test with guided, dynamic and dynamic,4 on 44 loops was 1.3 to 3.4x slower than static. Do not add `-ffast-math`: it breaks bit-identity and the hot loops are already hand-written AVX2.

## Correctness (every speedup, before timing)

- BioFVM change: `make verify` (same run, diff the fields, 1 thread, passes at 5e-14) or extend `BioFVM/tests/test_diffusion_cuda_integration.cpp`.
- Mechanics change: keep the original as a `*_baseline` function behind an environment variable and run `make verify-mech` (expected diff 0.000e+00). `PHYSICELL_MECH_BASELINE=1` selects the frozen baseline.
- Whole program: `exploration/perf_bench/tools/run_classic.sh BIN CFG OUT` then `tools/same_outputs.sh A B` (byte compare of every output file), or per-step hashes with `lod2d_bench/drive.py`.
- Observation code: `tools/obs_pixel_check.py`, `tools/obs_episode_ab.py`.
- Timing A/B: `tools/ab_time.sh N CFG BIN_A BIN_B` (interleaved).
- A change that is not bit-identical (larger dt, cn_adi, exp_strang, LOD_RECIPROCAL) needs a paired-seed study on the model's own outcome, as the fork did for 17 projects over 30 seeds: same count in 15 of 17 projects, no test rejected equality. State the limit of that test (with 30 seeds it excludes differences above about 0.5 SD).

## Recommendations from the acceleration review (exploration/acceleration_review.md, 12 December 2026)

Measured on the lot 6 physigym model (64 x 64 grid, 5 substrates, about 160 cells, 1 thread). Cost model: step = R + c n with R = 27 ms and c = 34 us per diffusion step, so an infinitely fast diffusion solver gives at most 1.76x. Re-measure on any other model before you reuse a factor.

Profile of one gym step at dt 0.025 (45 ms): diffusion 16.6 ms (37%), velocity 10.2 (23%), cell-cell interactions 9.5 (21%), Python and bridge 2.8, secretion and uptake 2.1, the rest 3.1.

Ranked, in the order to try them:

1. **`dt_diffusion` 0.05 to 0.1 with LOD and `BIOFVM_CELL_STEP=exp_strang`.** 300 seeds per arm: equivalent to dt 0.01, every 95% CI within 0.24 SD. Paired speed against dt 0.01: dt 0.1 2.50x, dt 0.05 2.11x, dt 0.025 with both options 2.01x. LOD stays positive at every dt; the error grows linearly with dt (order 1.07). CN-ADI is unstable from r about 5.7, so it is excluded at 0.1. Trap: a gym step lasts 15 + dt minutes, so compare episode lengths in minutes, not in steps. An earlier note advised 0.05 to 0.1 from synthetic tests whose rates were 10x too weak; the limit must include the factor V_cell / V_voxel (about 3 for 2 to 3 um^3 cells in 1 um^3 voxels). Always run the real-episode seed study.
2. **Faster `UniformRandom`** (default now, bit-identical, 2 full episodes and 6 episodes against the earlier study): 48 to 35 ns per draw, cell-cell interactions 12.6 to 8.4 ms, wall -10%.
3. **`PHYSICELL_SKIP_ZERO_DRAWS=1`** (opt-in, same model law, different random stream): no draw when the probability is 0 or less. Interactions 13.2 to 2.95 ms.
4. **`PHYSICELL_MECH_VOXEL=5`** (opt-in, default 30 um): the voxel must stay at least as large as the largest interaction distance (1.25 (r_i + r_j), about 2.8 um for the thesis cells). Velocity per cell 541 ns at 30 um, 370 at 5 um. Items 3 and 4 together: wall 55.9 to 39.2 ms (-30%) on one seed; seed study at 300 seeds: equivalent, 1.21x at dt 0.025. For the 500 um cold model set the voxel from its own largest cell radius.
5. **More envs per machine.** Throughput scales with physical cores. EnvPool-style async stepping beats Python subprocesses by 2.8x in the literature, but the physigym singletons force one env per process.
6. **Not yet done:** skip the tridiagonal solve for D = 0 substrates (decay only, rho / (1 + lambda dt); needs a measurement because the loop already vectorises over substrates); SIMD across independent lines (BioFVM-B layout, gain unknown at 4096 voxels); Morton sorting of cells (low priority, hot data is small); float32 fields (at most 1.2x on the step, needs a seed study).

Rejected or not worth it here, with the reason:
- GPU, MPI, distributed BioFVM: a 4096-voxel grid fits in cache and a GPU launch costs about as much as the whole 34 us step. A GPU pays only with many envs in one kernel.
- Parallelising over mechanics voxels: slower in Clasca et al. 2023 (empty voxels, imbalance).
- Freezing a slow substrate (cytokine D 0.003 set to 0): 7% error after 15 min, 29% after 240 min.
- Coarser voxels (dx 2): changes the model.
- Exact DCT diffusion: same accuracy as LOD at dt 0.076 but 5x the cost per step; second-order CN with exp_strang gave only 4% over LOD at 0.025.
- Learned surrogates and world models: they change the problem, so they need their own validation.

## Pitfalls

- Bit-identity holds at 1 OpenMP thread only. With more threads multi-cell-per-voxel secretion is order dependent, even upstream.
- GCC contracts `a += c*b` to FMA and `-mfpmath=both` puts some scalar operations on x87, so unrelated code changes can flip 1 ulp. Identity claims hold only under the same flags. PGO (+0.7%) and LTO (+2.5%) were rejected for this reason.
- After any header change run `rm -f *.o`: the Makefile has no header dependencies.
- After changing `custom_modules/extending/physicellmodule.cpp`, reinstall the extension (`pip install --no-deps --no-build-isolation custom_modules/extending`), or physigym runs the old code.
- Pin cores and threads when timing. Oversubscription, E-cores and link-order alignment each move timings by 10% or more. The Makefile pins alignment of the hot BioFVM objects.
- Mechanics is O(N^2) when the 30 um mechanics voxel covers the whole domain (the 63 um thesis model). A 500 um cold-tumor domain does not have this problem, so the pre-filter gain is smaller there. Not measured for that model.
- Leave `fakebin/sleep` on `PATH` when you time an upstream build, because upstream sleeps 1 s on cell loading.
- `worm` segfaulted once in 3 runs at 6 threads in both builds. Do not run untested threaded models unattended.

## Not measured

Bit-identity above 1 thread, 3D through physigym, 3D grids with Dirichlet nodes, a non-AVX2 build, episodes with many more cells, and the cold-tumor models of this branch (their `dt_diffusion` 0.01 is the lot 6 value, not validated).
