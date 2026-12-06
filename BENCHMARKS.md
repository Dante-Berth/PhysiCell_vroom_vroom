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
| 2026-12 | lazy gradients: `compute_all_gradient_vectors` snapshots the field (22 → 2.3 µs/call), each voxel is filled on its first read; `log_output` takes the microenvironment by `const&` instead of copying it | classic disc run 4.298 → 3.945 s (1.09×, 1 thread, median of 7); ~1.03× at 6 threads | disc + influx: 11/11 output files identical; `make test-gradients` |
| 2026-12 | inline per-cell secretion helpers; one field sync before the parallel secretion loop (fixes a `pack_to_soa` race) | 3.941 → 3.910 s (1.008×, median of 15) | disc + influx 11/11 identical |
| 2026-12 | mechanics pre-filter on a packed per-voxel copy of `agent_grid`, one SIMD pass per voxel | 4.210 → 3.959 s median, 3.914 → 3.771 s min (1.04–1.06×, n=15, load avg 3) | disc + influx 11/11 identical |

**Net, one env:** 110.9 ms → ~49 ms per gym step since 2026-11-17 (~2.3×). ~49 ms of that is now the C++
simulation step: diffusion ~57%, mechanics ~12%, gradients ~8%. Observation building is 0.4–1.4 ms.
**Many envs:** 12 envs on the P-core threads, influx config: 37.7 → 58.0 → 73.4 gym steps/s (before part 1,
after part 1, after part 2). `run.py` therefore defaults to `--num_envs 12 --rl_threads 0`. Envs on E-cores
run ~1.6× slower and set the pace of a synchronous vec-env.

Against pristine upstream PhysiCell on its 17 sample projects the BioFVM changes alone are **2.5× faster on average on one thread (1.0–8.8×)** and the full fork **3.1×** (3.2× after the December commits), see [below](#against-upstream-physicell-the-sample-projects).

The part 3 observation code is also in the PhysiGym repo models (mock-simulator check only, see REPORT.md part 3).

## Against upstream PhysiCell: the sample projects

2026-11-19. Pristine upstream PhysiCell 1.14.2 against this fork on the 17 buildable projects of
[`sample_projects/` at upstream commit `69a23dbe`](https://github.com/MathCancer/PhysiCell/tree/69a23dbe7eaac4f41dc9548ad85072eff7921a03/sample_projects)
(the 1.14.2 state). i7-13800H, g++ 11.4, median of 3 runs, the builds alternating on the same CPU. Three builds of every project:

| build | what it is |
|---|---|
| **upstream** | PhysiCell 1.14.2, the project's own Makefile (`-O3 -march=native`) |
| **BioFVM only** | upstream `core/` and `modules/`, **only the fork's `BioFVM/` directory swapped in**, compiled with upstream's own flags. Isolates what the BioFVM work alone gives |
| **full fork** | this repository as shipped: BioFVM plus the core changes (mechanics pre-filter, by-reference hot calls, neighbour-list fix), `-O2` for core/modules |

![BioFVM only vs full fork](docs/img/sample_projects_biofvm.png)

| project | sim. minutes | upstream (s) | BioFVM only (s) | full fork (s) | 6 threads: BioFVM only / full | all 17 at once: full |
|---|---|---|---|---|---|---|
| template | 1843 | 8.03 | 0.92 (**8.8×**) | 0.87 (9.3×) | 2.6× / 2.5× | 6.3× |
| asymmetric_division | 687 | 3.02 | 0.37 (**8.3×**) | 0.37 (8.3×) | 2.3× / 2.3× | 8.1× |
| episode | 425 | 9.34 | 2.12 (**4.4×**) | 2.02 (4.6×) | 3.3× / 3.3× | 5.4× |
| biorobots | 382 | 9.45 | 2.62 (**3.6×**) | 2.02 (4.7×) | 2.6× / 2.7× | 4.6× |
| pred_prey_farmer | 1319 | 8.48 | 2.67 (**3.2×**) | 2.37 (3.6×) | 2.1× / 2.1× | 2.8× |
| celltypes3 | 1292 | 9.04 | 3.38 (**2.7×**) | 3.02 (3.0×) | 1.7× / 1.7× | 3.1× |
| custom_division | 968 | 0.82 | 0.32 (**2.6×**) | 0.27 (3.1×) | 1.2× / 1.3× | 2.8× |
| cancer_immune | 6 | 18.43 | 7.29 (**2.5×**) | 5.74 (3.2×) | 3.6× / 4.0× | 3.5× |
| heterogeneity | 295 | 9.94 | 4.33 (**2.3×**) | 3.02 (3.3×) | 2.1× / 2.5× | 3.2× |
| worm | 582 | 4.38 | 1.92 (**2.3×**) | 1.42 (3.1×) | 1.6× / 1.8× | 2.8× |
| immune_function | 848 | 1.72 | 0.77 (**2.2×**) | 0.72 (2.4×) | 1.7× / 1.8× | 2.7× |
| cancer_biorobots | 451 | 9.39 | 4.53 (**2.1×**) | 3.18 (3.0×) | 1.9× / 2.3× | 3.4× |
| mechano | 472 | 5.53 | 3.22 (**1.7×**) | 2.32 (2.4×) | 1.5× / 1.9× | 2.4× |
| interactions | 842 | 11.10 | 7.38 (**1.5×**) | 5.78 (1.9×) | 1.5× / 1.8× | 2.0× |
| virus_macrophage | 556 | 9.24 | 6.63 (**1.4×**) | 5.33 (1.7×) | 1.2× / 1.3× | 2.1× |
| rules_sample | 232 | 7.44 | 6.08 (**1.2×**) | 4.33 (1.7×) | 1.2× / 1.4× | 1.8× |
| physimess | 8 | 9.09 | 9.04 (**1.0×**) | 8.94 (1.0×) | 1.0× / 1.0× | 1.2× |
| **geometric mean** | | | **2.52×** | **3.05×** | 1.82× / 1.99× | 3.09× |

- **Headline: the BioFVM changes alone give 2.5× on one thread (geometric mean; 1.0–8.8×), and 1.8× on 6 threads.** The full fork adds the core changes on top: 3.1× and 2.0×.
- BioFVM is the larger share: for the projects with a full-fork gain above 5%, **the BioFVM changes alone account for a median 81% of the full-fork speedup** (log scale; plot below). Core mechanics matter most where cells interact heavily: `heterogeneity`, `cancer_biorobots`, `worm`, `mechano`, `rules_sample` (3.3 vs 2.3, 3.0 vs 2.1, 3.1 vs 2.3, 2.4 vs 1.7, 1.7 vs 1.2).
- `template` (8.8×) and `asymmetric_division` (8.3×) are almost pure diffusion; `physimess` (1.0×) is fibre mechanics, which neither change touches.
- **Idle machine:** one project at a time, `taskset` to one P-core, `OMP_NUM_THREADS=1`, same simulated time for all three builds.
- **6 threads:** pinned to the 6 physical P-cores. **All 17 at once:** every project on its own CPU (0–16, which includes E-cores); the builds of a project alternate on the *same* CPU, so the ratio stays fair. The speedup drops a little when the machine is full (the L3 cache and turbo budget are shared).
- **Not timed: the 1 s start-up sleep.** Upstream runs `system("sleep 1")` after every CSV cell load (`modules/PhysiCell_geometry.cpp`); the fork removed it (`dc998f4c`). That second is a real saving at start-up, but it is not simulation speed, and in short runs it dominated: a first version of these tables credited `custom_division` 7.4× and `asymmetric_division` 12.4×, now 3.1× and 8.3×. Every build is therefore run with a no-op `sleep` first on `PATH` (`fakebin/sleep`; `system()` finds it through `PATH`), which leaves the upstream binaries untouched. The first measurements are kept in `exploration/perf_bench/sample_projects/results/with_sleep/`.

### Re-run 2026-12-06 (fork at `fa8c95d5`: lazy gradients, inlined secretion, SIMD velocity pre-filter)

Same method and builds as above; raw data `results/dec_1t.json`, `results/dec_6t.json`. Machine load was up to 3 during the run, so single numbers move by a few percent (`interactions` upstream read 17.6 s against 11.1 s in November); compare the ratios, not the seconds.

| project | upstream (s) | BioFVM only (s) | full fork (s) | Nov. full fork | 6 threads: BioFVM only / full |
|---|---|---|---|---|---|
| template | 8.08 | 0.77 (10.5×) | 0.77 (**10.5×**) | 0.87 (9.3×) | 2.7× / 2.7× |
| asymmetric_division | 3.02 | 0.37 (8.3×) | 0.32 (**9.5×**) | 0.37 (8.3×) | 2.6× / 2.4× |
| episode | 9.34 | 1.97 (4.7×) | 1.92 (**4.9×**) | 2.02 (4.6×) | 3.5× / 3.2× |
| biorobots | 9.55 | 2.48 (3.9×) | 1.97 (**4.8×**) | 2.02 (4.7×) | 2.8× / 2.9× |
| pred_prey_farmer | 8.39 | 2.42 (3.5×) | 2.22 (**3.8×**) | 2.37 (3.6×) | 2.1× / 2.2× |
| heterogeneity | 10.10 | 4.33 (2.3×) | 2.97 (**3.4×**) | 3.02 (3.3×) | 2.1× / 2.5× |
| cancer_immune | 18.53 | 6.94 (2.7×) | 5.58 (**3.3×**) | 5.74 (3.2×) | 3.9× / 4.4× |
| worm | 4.38 | 1.87 (2.3×) | 1.37 (**3.2×**) | 1.42 (3.1×) | 1.8× / 1.8× |
| celltypes3 | 9.14 | 3.17 (2.9×) | 2.92 (**3.1×**) | 3.02 (3.0×) | 1.6× / 1.6× |
| custom_division | 0.82 | 0.27 (3.1×) | 0.27 (**3.1×**) | 0.27 (3.1×) | 1.2× / 1.2× |
| cancer_biorobots | 9.54 | 4.48 (2.1×) | 3.13 (**3.0×**) | 3.18 (3.0×) | 2.0× / 2.4× |
| immune_function | 1.77 | 0.77 (2.3×) | 0.72 (**2.5×**) | 0.72 (2.4×) | 1.8× / 1.7× |
| mechano | 8.23 | 4.67 (1.8×) | 3.52 (**2.3×**) | 2.32 (2.4×) | 1.5× / 1.9× |
| interactions | 17.64 | 10.48 (1.7×) | 8.13 (**2.2×**) | 5.78 (1.9×) | 1.5× / 1.7× |
| virus_macrophage | 9.18 | 6.38 (1.4×) | 5.09 (**1.8×**) | 5.33 (1.7×) | 1.2× / 1.3× |
| rules_sample | 7.19 | 5.79 (1.2×) | 4.18 (**1.7×**) | 4.33 (1.7×) | 1.2× / 1.5× |
| physimess | 8.98 | 9.03 (1.0×) | 8.89 (**1.0×**) | 8.94 (1.0×) | 1.0× / 1.0× |
| **geometric mean** | | **2.67×** | **3.19×** | 3.05× | 1.89× / 2.00× |

- One thread: full fork **3.05× → 3.19×**. The gain is where cells interact: `heterogeneity` 3.3→3.4×, `worm` 3.1→3.2×, `mechano` 2.4→2.3× (all three builds ran ~50% slower than in November, load), `rules_sample` 1.7×, `interactions` 2.2×. Diffusion-only projects (`template`, `asymmetric_division`) are unchanged by these commits.
- 6 threads: 2.00× geometric mean, unchanged within noise; at 6 threads most projects run in 1–3 s, where start-up and output dominate.

- Everything else as shipped: saves reduced to the first and last frame, SVG off, the projects' own configs.

![Share of the speedup that comes from BioFVM](docs/img/sample_projects_biofvm_share.png)

### Thread scaling

![Thread scaling](docs/img/sample_projects_threads.png)

The fork on **1 thread is about as fast as upstream on 6**: biorobots 2.1 s vs 3.4 s, heterogeneity 3.2 s vs 3.1 s, template 0.9 s vs 3.1 s.
Extra threads help the fork far less than upstream (biorobots 2.1 → 1.2 s at 6 threads, upstream 9.8 → 3.4 s): the fork has removed most of the work that these small grids
(63×63 to 100×100 voxels) give to OpenMP. For `template` more threads even make it slower (0.9 → 1.2 s). **For many small simulations, run one single-thread process per core**
(what physigym's vec-env does) instead of threading one simulation. (Thread-scaling sweep: full fork vs upstream, three projects.)

### Thread placement and OpenMP schedule: recommendations

**How to run:**
- **One simulation:** one thread per physical P-core (6 on the i7-13800H, 8 on an i9-13900K/14900K), pinned:
  `OMP_NUM_THREADS=6 OMP_PROC_BIND=true taskset -c 0,2,4,6,8,10 ./project`, and set `<omp_num_threads>` in the XML to match.
  Never all logical CPUs, never the E-cores.
- **Many simulations** (RL, seed sweeps): one single-thread process per core (physigym's default).
- **Small grids** (`template`-sized): 1 thread is fastest.
- **Keep `schedule(static)`.** The code already uses it: the hot loops have it explicitly, and the loops without a clause get static by GCC's default. Don't use `guided` or `dynamic`.
- **Don't add `-ffast-math`.** It allows reassociation and FMA contraction, which breaks the bit-identity checks. The hot loops are already AVX2 by hand, so there is little left for it to gain.

**Measured 2026-11-20**, full fork, i7-13800H (governor powersave), median of 3 runs, in seconds, at 2× the calibrated simulated minutes:

| project | 1 thread | 6 P-cores | 6 P-cores + `PROC_BIND` | 12 (P-cores + HT) | 14 (+ E-cores) | 20 (all) |
|---|---|---|---|---|---|---|
| template | **1.92** | 2.92 | 2.78 | 3.43 | 4.48 | 7.13 |
| biorobots | 4.58 | 2.57 | **2.48** | 2.57 | 3.12 | 3.58 |
| heterogeneity | 7.08 | **2.47** | 2.48 | 2.47 | 3.02 | 3.73 |
| cancer_biorobots | 7.78 | 3.27 | **3.22** | 3.43 | 4.27 | 5.08 |

- **E-cores:** adding them costs 20–60%, and all 20 threads costs 45–270%.
- **Hyper-threading:** gains nothing.
- **`OMP_PROC_BIND=true`:** gains 2–4%.

**Schedule test.** A copy of the fork with `schedule(runtime)` on all 44 parallel loops, timed under `OMP_SCHEDULE`, pinned (s):

| project | threads | static | guided | dynamic | dynamic,4 |
|---|---|---|---|---|---|
| template | 6 / 14 / 20 | **3.7 / 5.7 / 7.7** | 4.8 / 7.9 / 11.5 | 4.8 / 7.0 / 9.7 | 4.5 / 6.7 / 9.6 |
| biorobots | 6 / 14 / 20 | **2.8 / 3.3 / 4.0** | 3.5 / 5.5 / 7.7 | 5.9 / 7.8 / 7.7 | 4.6 / 5.9 / 7.3 |
| heterogeneity | 6 / 14 / 20 | **2.9 / 3.3 / 4.1** | 4.3 / 6.2 / 10.1 | 9.8 / 12.1 / 11.2 | 5.5 / 6.0 / 6.9 |
| cancer_biorobots | 6 / 14 / 20 | **3.5 / 4.6 / 4.8** | 5.5 / 10.4 / 13.2 | 10.5 / 13.8 / 11.6 | 7.1 / 9.0 / 9.1 |

- **Static wins every time, by 1.3–3.4×, even with the slower E-cores in the team.**
- **Likely reasons (not profiled):**
  - The loops are short (63–100 grid lines, or a few hundred cells) with even cost per iteration.
  - Under static, each thread keeps the same lines in every sweep, so they stay in its L2.
  - Dynamic hand-out costs more than the work it balances.
- **Choosing the schedule at run time costs 10–30% by itself:** runtime-static vs compiled static is 3.7 vs 2.8 s for `template`.
- **`OMP_SCHEDULE` does nothing on the normal build:** no loop uses `schedule(runtime)`.

Script and raw data: `exploration/perf_bench/sample_projects/placement.py`, `results/placement_ours.json`, `results/placement_ours_rt.json`.

### Correctness against upstream

- **Not bit-identical to upstream.** The fork's BioFVM differs from pristine upstream at ~5e-14 (floating-point reassociation, see [HISTORY.md §2](docs/dev-notes/HISTORY.md#2-the-make-verify-discrepancy-resolved)),
  and a few model decisions amplify it. 15 of the 17 projects wrote different `.mat` bytes at the end of the run; `episode` writes into
  `output/episodeNNNNNNNN/` and was not compared. This was measured for the full fork; the BioFVM-only build was not compared byte-wise.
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

Reproduce: `exploration/perf_bench/sample_projects/` holds the build scripts (`build.sh` upstream and full fork, `build_bf.sh` BioFVM only), the runners
(`runbench_3way.py` for the 1-thread and 6-thread tables, `runbench_par.py` all at once, `runbench_sweep.py` thread scaling, `multi_seed.py` and `analyse_seeds.py` for the seed study),
`plot.py`, `plot_3way.py`, `fakebin/sleep` and the raw results (`results/*.json`). The scripts expect a work directory with `base/` (upstream checkout), `ours/` (`git archive HEAD`),
`biofvm/` (`ours/` with `core/` and `modules/` replaced by upstream's) and `run/<tree>/<project>/` build directories; `results.json` (copy of `results/calibration_single_thread.json`) gives the simulated minutes.
`physimess` needs the PhysiMeSS objects and `cancer_immune` its own custom object added to the fork's Makefile; `build_bf.sh` does this, `build.sh` does not (see REPORT.md part 5).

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
   For production runs, see [Thread placement and OpenMP schedule](#thread-placement-and-openmp-schedule-recommendations).
5. After any header change, `rm -f *.o`: the Makefile has no header dependencies.
6. After changing `custom_modules/extending/physicellmodule.cpp`, reinstall the extension
   (`pip install --no-deps --no-build-isolation custom_modules/extending`), or physigym runs the old code.

## Repo hygiene

Large research/experiment outputs (`data/`, `wandb_csv_exports/`, root-level `*.csv`/`*.png`/`*.pdf`/`*.py`) are
**git-ignored**: they are RL experiment data and must never enter history. Real simulation inputs under `config/`
(e.g. `config/cell_rules.csv`) are kept.
