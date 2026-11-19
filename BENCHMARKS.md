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

The part 3 observation code is also in the PhysiGym repo models (mock-simulator check only, see REPORT.md part 3).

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
