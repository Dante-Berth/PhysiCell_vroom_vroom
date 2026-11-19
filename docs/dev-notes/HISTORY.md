# Acceleration history (2026-05 to 2026-07)

Session notes from the first acceleration phase: the BioFVM CPU rewrite, the bug hunt that made
`make verify` pass, the first mechanics changes, the CUDA port and the first end-to-end physigym
benchmark. They are point-in-time: check `file:line` citations against the current code. Current
numbers and methods are in [BENCHMARKS.md](../../BENCHMARKS.md); the detailed report of the
2026-11 work is [exploration/perf_bench/REPORT.md](../../exploration/perf_bench/REPORT.md).

- [1. BioFVM CPU optimizations](#1-biofvm-cpu-optimizations)
- [2. The `make verify` discrepancy (resolved)](#2-the-make-verify-discrepancy-resolved)
- [3. PhysiCell mechanics](#3-physicell-mechanics)
- [4. CUDA / GPU port](#4-cuda--gpu-port)
- [5. physigym end-to-end random-policy benchmark](#5-physigym-end-to-end-random-policy-benchmark)

## 1. BioFVM CPU optimizations

Applied the following optimizations to BioFVM/ (2026-05-22):

**BioFVM_vector.cpp**
- `axpy`, `naxpy`: added `#pragma omp simd` + `__restrict__` pointers via `.data()`
- `operator+=/-=/*=/=/=` (all in-place variants): same SIMD treatment
- `operator/=(scalar)`: replaced division with `1/a` reciprocal multiply
- `norm_squared`: added `#pragma omp simd reduction(+:out)`

**BioFVM_microenvironment.cpp**
- Added SoA (Structure-of-Arrays) flat buffers: `soa_density1/2`, `soa_p`, `soa_old`
- `pack_to_soa()`: AoS→SoA transpose before diffusion solver
- `unpack_from_soa()`: SoA→AoS transpose after diffusion solver
- `compute_all_gradient_vectors`: reads from `soa_p` directly (stride-1 per substrate)
- `compute_gradient_vector` (lazy per-voxel): updated to read `soa_p` directly
- Added `soa_is_authoritative` flag, `sync_to_aos_if_needed()` (public), `get_soa_p()` (public accessor)

**BioFVM_solvers.cpp** (LOD_2D and LOD_3D, the hot paths)
- **Opt 1 (SoA layout)**: Replaced AoS pointer indirection with flat `soa_p[substrate*nv+voxel]` access
  - Pre-built flat arrays: `denom_x`, `cx_flat`, `denom_y`, `cy_flat` (stride-1 per substrate)
  - Single `#pragma omp parallel for collapse(2)` per sweep direction (row-outer)
  - Substrate loop INSIDE the parallel region (no fork/join per substrate)
- **Opt 2 (compact index lists)**: Separated D>0 and D=0 substrates
  - `diff_subs2[]`/`nodiff_subs2[]` — for D=0: pure scalar decay `soa[s*nv+v] *= decay_factor2[s]`
  - `decay_factor2[s] = 1/(1+c2)^2` for LOD_2D (2 passes), `1/(1+c2)^3` for LOD_3D (3 passes)
  - Skips all Thomas forward/back substitution for zero-diffusion substrates

**TIMING (omp=1, 1440min sim, 64x64 domain, 5 substrates, ~300 cells):**
- Baseline (original AoS solver, O2): ~2m45s
- Opt 1+2 (SoA + compact indices, O3): ~85s (omp=1), ~52s (omp=2)
- Opt 2 alone improved: from ~95s (buggy substrate-outer loop) to ~85s (correct row-outer)

**BENCHMARK INFRASTRUCTURE:**
- `BioFVM/BioFVM_solvers_baseline.cpp`: original AoS solver compiled with current header (avoids ABI mismatch)
- `BioFVM/BioFVM_basic_agent_baseline.cpp`: original 3-step secretion compiled with current header
- `config/PhysiCell_settings_benchmark.xml`: max_time=1440
- `config/PhysiCell_settings_benchmark_omp2.xml`: omp=2 variant
- `main_timed.cpp`: diffusion vs cell-update timing split
- Makefile targets: `classic`, `project_opt`, `project_orig`, `benchmark`

**IMPORTANT - STALE OBJECT FILES:**
- When `BioFVM_microenvironment.h` changes, ALL `.o` files that include it must be recompiled
- The Makefile does NOT have header dependencies — run `rm -f *.o && make classic` after any header change
- This caused a "double free or corruption" crash that was misdiagnosed as a code bug

**OPT 3 (ABANDONED):**
- Goal: skip `unpack_from_soa()` after diffusion to save one AoS←SoA transpose per step
- Problem: cell agents read substrate concentrations via `(*pS)(voxel_index)` (AoS path)
  - Skipping unpack means cells see stale pre-diffusion concentrations → wrong biology (divergent cell counts)
- Full Opt 3 requires converting ALL cell signal reads to use `soa_p` directly — large scope change affecting PhysiCell core
- Current state: pack+unpack kept as before; gradient and file I/O already read soa_p natively

**CRITICAL BUG FOUND + FIXED (2026-06-05):**
- The fused secretion loop (`simulate_secretion_and_uptake`) AND `release_internalized_substrates`
  were writing sources **into the SoA buffer** via `get_soa_p()` instead of the AoS density vector.
- `simulate_diffusion_decay` calls `pack_to_soa()` (AoS->SoA) EVERY step, so it overwrote the
  secretion in SoA with stale (zero) AoS values before the solver ran. Result: all D>0 substrates
  were silently **zeroed** for the whole sim. AoS is authoritative, NOT SoA.
- The earlier "cell counts diverge, expected, both valid" note was WRONG — that divergence (295 vs
  298) was this bug, not FP noise.
- FIX: both functions now write `(*pS)(current_voxel_index).data()` (AoS), keeping the fused SIMD
  loop. After fix, fields match baseline bit-for-bit (omp=1) and cell counts are identical (298 vs 298).

**VERIFICATION HARNESS (use this to check correctness):**
- `config/PhysiCell_settings_verify.xml` (max_time=60, omp=1), `/tmp/compare_me.py` loads both runs'
  `output*_microenvironment0.mat` via scipy and reports max|abs|/|rel| diff per substrate row.
  Rows 0-3 = x,y,z,vol; rows 4.. = substrates. PASS = max|rel| < ~1e-12.
- Build the two changed TUs explicitly if needed:
  `g++ -march=native -O3 -fopenmp -m64 -std=c++11 -c ./BioFVM/BioFVM_<tu>.cpp` then `make project_opt`.

**y-SWEEP TILING (BioFVM_solvers.cpp LOD_2D, 2026-06-05):**
- y-diffusion sweep is column-blocked (BW=8 adjacent x-columns) to fix stride-nx cache thrashing.
  Thomas recurrence stays sequential in j; all BW columns advance j in lockstep. Verified == untiled.
- Reciprocal-multiply (1/dy2) in the tiled sweep gives ~1.5e-13 rel diff vs baseline (FP reassoc, fine).

**LAZY TRANSPOSE ELIMINATION (§11, 2026-06-05) — SUPERSEDES the "secretion writes AoS" fix above:**
- Profiling: diffusion = 76% solve + 24% per-step AoS<->SoA transpose (pack 13% + unpack 11%), run ~every step.
- Made SoA authoritative across steps via dirty flags `aos_dirty`/`soa_dirty` (in BioFVM_microenvironment.h).
  Secretion + release_internalized now read/write SoA directly (`soa_p[s*nv+voxel]`); simulate_diffusion_decay
  packs only if aos_dirty, never eager-unpacks (sets soa_dirty). AoS accessors (operator()/density_vector/
  nearest_density_vector) + write_to_matlab call sync_aos_from_soa_if_dirty() before exposing AoS.
  In-solver apply_dirichlet_conditions writes RAW p_density_vectors/soa_p (NOT accessor) to avoid nested-parallel
  sync mid-solve.
- Result: pack 24000->112, unpack 24000->64 calls (~99.6% gone). Solo speedup 1.4x -> 1.6x vs pristine.
- BIG CORRECTNESS FINDING: lazy build matches PRISTINE upstream PhysiCell bit-for-bit for >1500 min
  (field ~1e-14), unlike the pre-§11 SoA build which drifted from pristine (296 vs 298, then -32 over long runs).
  Root cause of the OLD drift: gradients read SoA while secretion wrote AoS -> compute_all_gradient_vectors ran on
  PRE-secretion field (latent timing bug). §11 makes secretion write SoA so gradients see post-secretion = upstream.
  So the 296<->298 gap I earlier called "pre-existing microenv FP chaos" was partly THIS gradient-timing bug.
- Late drift (after ~t=2145min) lazy vs pristine is genuine chaotic FP (the y-sweep 1e-14 flips a cell decision);
  pristine itself is deterministic run-to-run (Δ=0), so it's a real but benign sub-ULP sensitivity, not a logic bug.

**HARDWARE: i7-13800H = 14 physical cores (6 P + 8 E), 20 logical. 9 SubprocVecEnv envs fit without oversubscription.**
**9-ENV THROUGHPUT (the real RL metric): ~27-37% gain (single-thread per-process speedup multiplies across envs).**
**Multi-thread scaling of ONE sim is poor (1.77x @ 4 threads = 44% eff) — irrelevant if each env stays omp=1.**

**VERIFIED TIMING (omp=1, vs pristine "BioFVM copy"): ~1.6x solo after §11 (was 1.4x). Correct vs upstream.**

**Why:** accelerating PhysiCell for RL training via PhysiGym / stable-baselines3 SubprocVecEnv (9 parallel envs)

## 2. The `make verify` discrepancy (resolved)

**FIXED.** `make verify` now PASSES at 5.16e-14 (pure FP reassociation, well under tol).
Two-part fix:

1. **Real bug — stale SoA read in gradient computation.** `compute_all_gradient_vectors`
   and `compute_gradient_vector` (BioFVM_microenvironment.cpp) read `soa_p` directly
   WITHOUT first flushing pending AoS writes. Cells sense the field via AoS accessors,
   which set `aos_dirty=true` (an accessor may be written through). With `aos_dirty` set,
   `soa_p` is stale, so gradients were computed on a stale field. The reference computes
   gradients from the live field → cells made different chemotaxis decisions → the field
   diverged field-wide over ~1500 steps. FIX: both gradient functions now call
   `sync_soa_from_aos_if_dirty()` before reading `soa_p` (no-op when aos_dirty is false).
2. **Test harness footgun — `make verify` defaulted to 4 threads.** BioFVM's
   multi-cell-per-voxel secretion is `#pragma omp parallel` and order-dependent, so >1
   thread makes the REFERENCE itself nondeterministic (~1e-3 run-to-run) and the diff
   reports false ~0.99 "swaps". `make verify` is now pinned to OMP_NUM_THREADS=1.

**Two diagnostic traps that cost time (avoid next time):**
- **Stale `.o` files:** changing a header without `rm -f *.o` left old objects linked, so a
  correct fix appeared to have "no effect". Always `rm -f *.o` after editing any BioFVM
  header. (The same hazard is noted in section 1.)
- **Stale output dirs:** the original 0.99 measurement came from `output_orig`/`output_opt`
  left over from a 4-thread run; re-diffing without regenerating compared old files.

**Correctness + speed now established (2026-06-15, omp=1):** `make verify` PASS (5e-14);
`make benchmark` orig ~16.6s vs opt ~10.2s = **1.63x** solo speedup. CUDA integration
tests still 0.000e+00.

---
#### Original (INCORRECT) analysis, kept for the record

The "low/zero-D substrate" pattern below was a red herring: it came from diffing against
4-thread (nondeterministic) reference output. The real bug was diffusion-coefficient-
independent (the gradient stale-read). Original notes follow.

`make verify` (added 2026-06-13: runs project_orig from `BioFVM copy/` vs project_opt from `BioFVM/` on config/PhysiCell_settings_verify.xml, diffs microenvironment .mat via BioFVM/tests/diff_microenvironment_mat.py) FOUND A REAL DISCREPANCY between the optimized and reference BioFVM.

**Symptom:** max abs diff 0.99 (rel 585x). Deterministic — project_orig is bit-for-bit reproducible against itself (0.000e+00), so it is NOT RL randomness. Initial frame + frame 0 MATCH; divergence starts at frame 1.

**Localized pattern:** only LOW/ZERO-diffusion substrates diverge. In the verify config: drug_1 (D=0), cytokine (D=0.003), and a 6th substrate diverge; high-D substrates (anti/pro_tumoral D=3, tumor_molecule D=2) match exactly. Optimized decays these toward ~0 while original holds them ~0.99.

**Ruled out:**
- NOT the diffusion solver in isolation: a standalone 1-step D=0 probe gives 1.0000000000 in BOTH BioFVM copy and BioFVM/ (identical; neither decays a D=0 substrate in isolation — note auto_choose may route D=0 oddly).
- NOT Dirichlet: all substrates have Dirichlet disabled in the verify config.
- NOT the CUDA work: all 3 CUDA integration tests still pass 0.000e+00.

**Strong suspect:** interaction bug in the optimized path under the FULL multi-cell app — most likely the optimized SoA-direct fused secretion (Basic_Agent::simulate_secretion_and_uptake writing soa_p directly) + the lazy AoS<->SoA sync protocol (soa_dirty/aos_dirty/soa_is_authoritative), vs the original's AoS-based secretion ((*pS)(voxel) += ...). The baseline secretion (BioFVM_basic_agent_baseline.cpp) is verified identical-algorithm to BioFVM copy. Only manifests with cells present over multiple steps.

**REFINED 2026-06-13 (extensive probing):**
- App uses **LOD_2D** (use_2D=true in verify config), not LOD_3D. Confirmed both builds use LOD_2D.
- Divergence is **field-wide** at frame 1: substrate rows 5,7,8 (drug_1 D=0, cytokine D=0.003, and a 6th substrate — note the .mat has 6 substrate rows but XML configures only 5; custom code adds one) differ in 3967-3969 of 3969 voxels. NOT clustered at cells or edges → not a local secretion effect. Pattern = small/zero diffusion-LENGTH-SCALE substrates (drug_1 len 0, cytokine len 0.55 sub-voxel) diverge; len>=4.47 substrates match exactly.
- **Solver RULED OUT definitively:** isolated LOD_2D probes (D=0, uniform AND non-uniform init field, with and without secretion) give BIT-IDENTICAL results between BioFVM copy and BioFVM/. So neither the solver nor isolated secretion is the bug.
- **Root cause is an interaction only present in the full app:** the app reads densities/gradients mid-loop via Basic_Agent::nearest_density_vector / nearest_gradient (core/PhysiCell_standard_models.cpp:870,917,941,962 in phenotype updates), which triggers the optimized lazy sync_aos_from_soa_if_dirty -> unpack_from_soa. The isolated probes don't exercise this mid-loop unpack. Suspect: lazy SoA<->AoS sync produces a stale/double-applied state for low-D substrates field-wide (e.g. an unpack/re-pack round-trip that loses or re-applies decay).

**Next concrete step:** instrument the sync flags (soa_dirty/aos_dirty/soa_is_authoritative) across ONE full app step with a mid-loop density read, comparing low-D substrate SoA vs AoS values, to find the stale/double point. OR add a debug build that forces eager unpack after every solve and see if divergence vanishes (would confirm lazy-sync as culprit).

This is PRE-CUDA optimization work, separate from the GPU port. See sections 1 and 4. Repo is now standalone at github.com/Dante-Berth/PhysiCell_vroom_vroom (origin/main).

## 3. PhysiCell mechanics

Applying the BioFVM methodology (every speedup has a matching bit-identical
correctness check) to PhysiCell's core, whose per-step cost is dominated by cell
mechanics, not diffusion.

#### Where the time goes

Per-phase profile of `update_all_cells` (compile `PhysiCell_cell_container.o`
with `-DPHYSICELL_PROFILE_STEP`; prints a stderr breakdown at exit; zero cost
otherwise). First measurement (prof config, 311 cells, 8 threads):

| phase | share |
|-------|-------|
| `update_velocity` (cell-cell forces) | ~52% |
| `std_interactions` (phago/attack/fusion) | ~19% |
| gradients | ~12% |
| secretion | ~12% |
| everything else | <6% |

**Mechanics is ~86% of cell-update time.** `update_velocity` (which calls
`Cell::add_potentials` per cell pair over the Moore-neighbor voxels) is the
single biggest slice.

#### Optimizations (all bit-identical, verified by `make verify-mech`)

1. **Squared-distance early-out in `add_potentials`** — the function contributes
   nothing once a pair is beyond the adhesion cutoff `max_interactive_distance`,
   so rejecting on `distance^2 >= max_interactive_distance^2` *before* the `sqrt`
   is exact. Gain scales with cell density: ~5% at ~320 cells, ~11% at 736.
2. **`is_neighbor_voxel` voxel centers by `const&`** — it took two
   `std::vector<double>` *by value* (two heap allocs/copies per call), called per
   Moore-neighbor voxel per cell per step, and only reads `[0..2]`. By-ref cut
   `update_velocity` 3.81s -> 2.98s (-22%) and `update_all_cells` -10%.

##### A rejected change (kept as a lesson)
A per-thread memo of `find_cell_definition_index(type)` gave **zero** measurable
gain — the map lookups weren't the cost. It was removed. Profile, then measure
each change; don't keep optimizations that don't move the profiler.

#### Harness

- `make verify-mech` — runs the SAME `project` binary twice (env
  `PHYSICELL_MECH_BASELINE=1` selects the frozen `Cell::add_potentials_baseline`),
  1 thread, diffs both `*_cells.mat` and microenvironment. Must be 0.000e+00.
- `make bench-mech` — wall-time A/B on the benchmark config.
- `BioFVM/tests/diff_cells_mat.py` — cell-state `.mat` differ (companion to the
  microenvironment one).

#### Not done / not viable
- `std_interactions` (~19%) — another neighbor scan; candidate for the same
  early-out treatment. Open.
- GPU mechanics — impractical: the neighbor grid is pointer-linked and the
  per-cell work goes through user function pointers, neither GPU-resident-friendly.



## 4. CUDA / GPU port

User wants a GPU port of BioFVM/PhysiCell to avoid CPU↔GPU transfer. Agreed scope: **GPU-resident fields (Scope B)** — the whole *field* solver (diffusion/decay/secretion/uptake/gradients) on GPU, but **cell decision logic stays on CPU** (3500-line PhysiCell_cell.cpp has 341 branches + 113 dynamic-alloc/function-pointer sites → warp divergence, dynamic topology, user C++ rules don't exist on GPU; porting it = rewriting PhysiCell's programming model). Avoiding per-step field transfer comes from full field-residency + compact source/sink list, NOT from putting cells on GPU.

User has **no GPU currently** → hard constraint: must compile + be correct on CPU today, run fast on GPU later with zero source changes. Solution = compile-time backend switch.

**Architecture (dual-backend):**
- `BioFVM/BioFVM_diffusion_cuda.h` — backend-agnostic interface (gpu_field opaque handle, gpu_field_alloc/free, gpu_upload/download, gpu_solve_3D_LOD, gpu_set_dirichlet).
- `BioFVM/BioFVM_diffusion_cuda.cu` — `#ifdef __CUDACC__ && BioFVM_USE_CUDA` → CUDA kernels (Thomas sweeps + transpose-between-sweeps for coalescing); `#else` → OpenMP fallback that reproduces the production CPU solver bit-for-bit. Built as plain C++ via `g++ -x c++` in default build.
- Solver fn `diffusion_decay_solver__constant_coefficients_LOD_3D_GPU` in BioFVM_solvers.cpp — same `void(Microenvironment&,double)` signature as CPU solver, opt-in (assign to M.diffusion_decay_solver). Added as `friend` in BioFVM_microenvironment.h to read thomas_* coeffs. Keeps SoA residency via static gpu_field keyed to (M,nv,ns).
- Reuses existing SoA dirty-bit protocol (soa_dirty/aos_dirty/soa_is_authoritative) in simulate_diffusion_decay.

**Makefile targets:** `make test-cuda` (CPU unit test), `make test-cuda-gpu` (nvcc), `make test-cuda-integration` (end-to-end CPU-solver vs GPU-solver through live engine). BioFVM_diffusion_cuda.o added to BioFVM_OBJECTS.

**Status (2026-06-12):** PoC + live-engine diffusion integration + secretion/uptake kernel all DONE and validated (CPU fallback, 0.000e+00 diff). Full `make classic` builds clean.

**Secretion/uptake kernel (added 2026-06-12):**
- `gpu_secretion_batch` (SoA: voxel[], temp1[], temp2[], temp_export2[], all per-cell*ns) + `gpu_apply_secretion(g,batch)` in BioFVM_diffusion_cuda.{h,cu} (CUDA kernel one-thread-per-cell + CPU fallback). Math: rho=(rho+t1)/t2+ex at cell voxel, exactly Basic_Agent::simulate_secretion_and_uptake non-internalized path on SoA.
- `Basic_Agent::pack_secretion_row(dt, voxel_out, t1*, t2*, ex*)` packs one cell's row (recomputes consts if volume_is_changed). Added to BioFVM_basic_agent.{h,cpp}.
- `Microenvironment::simulate_diffusion_and_secretion_gpu(dt)` = combined resident step (BioFVM_microenvironment.cpp). Packs batch from all_basic_agents each step, uploads only the batch, diffuses+secretes on resident device field, downloads field to soa_p (the one remaining transfer not yet eliminated). `void* gpu_field_handle` added to Microenvironment to share the device field. `gpu_ensure_field(M)` (BioFVM_solvers.cpp, friend) builds/caches the field.
- Tests: BioFVM/tests/test_diffusion_cuda_integration.cpp now has Test1 (diffusion) + Test2 (diff+secretion), both 0.000e+00. `make test-cuda-integration`.

**KEY FINDING — BioFVM CPU secretion is nondeterministic:** simulate_cell_sources_and_sinks is `#pragma omp parallel for` over agents; when 2 cells share a voxel, rho=(rho+t1)/t2+ex is order-dependent → CPU path differs ~3e-3 run-to-run (verified). GPU kernel processes cells in index order. So Test2 forces omp_set_num_threads(1) on the CPU reference for apples-to-apples; collision-ordering differences are a property of BioFVM, not the GPU port.

**Zero field-transfer residency (added 2026-06-12):** DONE. `Microenvironment::gpu_resident` flag (+ `sync_soa_from_gpu_if_resident()`) means device field is authoritative & soa_p stale. unpack_from_soa() and sync_aos_from_soa_if_dirty() trigger one lazy device->host download only on real host reads. simulate_diffusion_and_secretion_gpu skips upload when already resident (uploads only on aos_dirty/dirichlet/first step). Dirichlet path routes through host (cheap O(nv) scan via mesh.voxels[i].is_Dirichlet — note: dirichlet_indices member is COMMENTED OUT in the header, don't use it). Validated: integration Test3 interleaves mid-sim host reads, all 3 tests still 0.000e+00.

**Transfer counters:** gpu_field_upload_count/download_count/transfer_bytes/reset in BioFVM_diffusion_cuda. Benchmark confirms 1 upload + 1 download over 200 steps (0.01 transfers/step) — residency works.

**Benchmark (`make bench-cuda`, BioFVM/tests/bench_diffusion_cuda.cpp):** 80x80x40, 4 substrates, 5000 agents. CRITICAL: must pin OMP threads — default oversubscription gave wild noise (saw 9.6/17.6 ms phantom slowdowns). Real CPU-fallback numbers (best-of-3): 1 thread GPU 1.07x FASTER, 4thr 1.05x faster, 8thr 0.92x, 16thr 0.91x. I.e. the dual-backend abstraction adds ~0% overhead on CPU; on a real GPU the on-device kernels are the actual speedup (unmeasurable here, no GPU). Batch buffer made persistent (static local in simulate_diffusion_and_secretion_gpu) to avoid per-step realloc of n*ns arrays.

**NOT yet done / next steps:** (1) wire into auto_choose_diffusion_decay_solver; (2) Dirichlet-on-device kernel (still host-routed; stub kernel exists); (3) gradient computation on GPU; (4) internalized-substrate-tracking branch in secretion kernel (only non-tracking path ported); (5) benchmark on real GPU (need hardware); (6) multi-cell-per-voxel: GPU does index-order, CPU omp races — see KEY FINDING above.

**REAL-GPU NUMBERS NOW EXIST (RTX 4090, supersedes the "no GPU / unmeasurable" caveats above):**
the "no GPU" hard constraint in this file is STALE — machine has an RTX 4090 + nvcc 13.1.
`make test-cuda-gpu` PASS @1.78e-15. `make bench3 ARGS="160 160 80 20000 100"` (2M voxels, 8 thr):
ref 40.4 / cpu-opt 27.4 / GPU 9.13 ms/step → GPU 4.4x vs stock BioFVM, 3.0x vs CPU-opt.
`make bench-cuda-gpu`: residency holds (1 upload + 1 download / 200 steps). The dual-backend
abstraction's ~0% CPU overhead PLUS the on-device speedup are both confirmed. See memory
[[gpu-hardware-available]] for the full size/thread sweep and the secretion-cost caveat at high
cell counts.

Prior art to not reinvent: BioFVM-X (published GPU/MPI BioFVM).

## 5. physigym end-to-end random-policy benchmark

Date: 2026-07-02. Measures the **full PhysiGym step path** (Python `env.step` →
C++ `physicellmodule`: BioFVM diffusion + PhysiCell cell update + observation),
not just the isolated diffusion loop that `make benchmark` / `bench3` time.

#### Setup

- Config: `config/PhysiCell_settings_bench_random.xml` — a copy of
  `config/PhysiCell_settings.xml` with `max_time=7200` min (→ 480 gym steps of
  `dt_gym=15` min = one full episode), `omp_num_threads=8`, full_data + SVG
  output **disabled** (removes I/O noise).
- Driver: minimal gymnasium loop, `action_space.sample()` each step, cheapest
  observation mode (`scalars_cells`) to maximize the BioFVM/core signal. No
  torch / wandb / vectorization (unlike `run.py`), so timing is the sim, not the
  RL machinery. (driver kept in the session scratchpad: `bench_random.py`)
- Machine: 32 cores, 8 OpenMP threads.

#### How the two builds were produced

PhysiGym compiles BioFVM into the `extending.physicell` C++ extension via
`custom_modules/extending/setup.py` (untracked). Swapping whole BioFVM trees is
an **ABI trap**: `core/*.h` hardcode `#include "../BioFVM/BioFVM_microenvironment.h"`,
so `BioFVM copy/`'s sources would mismatch the header the core objects see and
crash. Same reason `make benchmark` avoids it.

Instead — identical methodology to `make benchmark` — the baseline swaps only
the two hot sources for their original-algorithm `*_baseline.cpp` variants
(same current header/ABI):
- `BioFVM_solvers.cpp`      → `BioFVM_solvers_baseline.cpp`
- `BioFVM_basic_agent.cpp`  → `BioFVM_basic_agent_baseline.cpp`

`setup.py` was made to honor `PHYSIGYM_BIOFVM_BASELINE=1` for this swap:

```
PHYSIGYM_BIOFVM_BASELINE=1 python setup.py build_ext --inplace   # baseline
python setup.py build_ext --inplace                               # optimized
```

The built `.so` was copied over
`…/.venv/lib/python3.11/site-packages/extending/physicell.…so` for each run.
The optimized `.so` was restored afterward (verified).

#### Results (480 steps = 1 full 7200-min episode)

| Build                | run 1   | run 2    | per step  |
|----------------------|---------|----------|-----------|
| optimized BioFVM/    | 24.29 s | 25.40 s  | ~51–53 ms |
| baseline (original)  | 102.97 s| 104.30 s | ~215–217 ms |

**End-to-end speedup ≈ 4.1x** (25.3s vs 103.6s median) for a full random-policy
episode through PhysiGym.

#### Correctness: same result, not just faster

Ran one deterministic episode (`omp_num_threads=1`, config seed 42) on each build
and compared final **live cell counts** (`physicell.get_cell()`, `dead<0.1`):

| Build      | steps run | total alive | tumor | t_cell | macrophage |
|------------|-----------|-------------|-------|--------|------------|
| optimized  | 156       | 323         | 259   | 48     | 16         |
| baseline   | 156       | 323         | 259   | 48     | 16         |

**Identical** — same terminal tumor count (259), same total, same episode length
(both terminate at step 156). So the ~4x speedup changes nothing about the
biology. (This matches section 2: the CPU BioFVM is bit-equivalent
to baseline within 5e-14 at 1 thread.)

Caveat worth recording: `env.action_space.sample()` uses an **unseeded** RNG —
`reset(seed=42)` seeds PhysiCell's `random_seed` but not the Gymnasium action
sampler. So `action_sum` varies run-to-run *within the same build* (81.3 vs 74.2
on two optimized runs). Yet the cell counts are invariant, which shows that for
this config the terminal tumor count is governed by the PhysiCell seed, not by
the random drug schedule. If you need a fully controlled A/B on actions, seed the
action space explicitly (`env.action_space.seed(...)`).

#### Controlled max-drug variant (no RNG)

Re-ran with a **fixed** action instead of random: `action_mode="full"` applies
maximum dose (`drug_1_dose=1.0`), centered on the domain, with the full-domain
radius `sqrt((w/2)²+(h/2)²)` — exactly what `PhysiCellModelWrapper`'s `full`
branch does. No RNG at all, so it's a clean A/B.

Correctness (omp=1, seed 42) — **identical** again:

| Build     | steps | tumor | t_cell | macrophage | total |
|-----------|-------|-------|--------|------------|-------|
| optimized | 156   | 259   | 48     | 16         | 323   |
| baseline  | 156   | 259   | 48     | 16         | 323   |

Speed — compare **per-step** (not total wall): under omp=8 the episode
terminates a few steps early at slightly different points because multi-thread
secretion is non-deterministic, so total wall is noisy but per-step is stable:

| Build     | omp=1 per-step | omp=8 per-step |
|-----------|----------------|----------------|
| optimized | 111 ms         | ~48.6 ms       |
| baseline  | 180 ms         | ~213 ms        |
| speedup   | 1.6x           | ~4.4x          |

#### Videos (visual dynamics check)

Generated `video.mp4` for one full max-drug episode per build to eyeball that
the spatial dynamics match. Method: build the wrapper with
`frequence_episode_test=1` (every episode is a "test" → frames captured),
`action_mode="full"`, `mode_test=["network_field"]` (single geometry so both
builds start identically), constant max action each step. The video is compiled
by `save_data()` on the *next* reset (ffmpeg + cv2). Outputs saved to
`bench_videos/{optimized,baseline}_maxdrug{,_omp1}.mp4`.

**Trajectory comparison (omp=1, byte-identical starting IC — verified 62 tumor /
7 t_cell / 30 macrophage, same `ic_000001.csv`):**

- `n_tcell`, `n_macrophage`: **bit-identical every step** (max|diff| = 0).
- `number_tumor`: identical for the first **236 steps**, then a slow bounded
  drift (max|diff| = 24 of ~200 cells, mean ≈ 5 over 376 steps).

This drift is *expected and not a BioFVM regression*: the CPU-optimized fields
match baseline only to ~5e-14 (see section 2), and PhysiCell tumor
**division timing** is stochastic, so on an exponentially growing tumor those
femto-scale field differences get amplified through cell-division events after a
few hundred steps — classic sensitive-dependence, not systematic divergence. The
tighter `bench_maxdrug.py` correctness runs (smaller `config/cells.csv` start,
terminating at step 156) matched *exactly* (259 tumor) because they end before
this amplification sets in.

#### Reading the number

This is *larger* than the ~1.63x reported for the isolated diffusion loop
(section 2) because the end-to-end path also benefits from the
optimized 3-step→fused secretion in `BioFVM_basic_agent`, and because this
config (10080→7200 min, `dt_diffusion=0.01`) is diffusion-heavy: 1500 diffusion
solves per gym step dominate the wall clock, so the BioFVM speedup shows through
strongly rather than being diluted by Python/observation overhead. (Contrast the
1.04x of an earlier GPU-fit test (notes not kept), which used an image-observation mode where the
per-step obs download dominated.)
