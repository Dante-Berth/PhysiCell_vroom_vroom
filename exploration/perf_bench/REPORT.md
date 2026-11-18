# BioFVM / PhysiCell speedups: techniques and benchmarks

2026-11-17 · i7-13800H, one P-core (CPU 2) unless stated · baseline = commit `3f61881c` (already includes the LOD_2D rework `bbade8eb`)

## Summary

- **Bit-identical everywhere it was checked.** Every output file of a 720-min 2D run (76/76) and a 30-min 3D run (31/31) is byte-identical to the baseline. So are obs, reward and flags at every step of 10 physigym episodes.
- **physigym (what training runs): 1.25× faster per gym step.** disc dosing 71.6 → 57.0 ms, C13 wall influx 80.4 → 64.3 ms.
- **3D: 2.7× faster on 1 thread, 2.3× on 6 threads.** The 3D LOD solver never got the 2D rework. The classic 2D binary is 1.29–1.31× faster.

The physigym image observations (`img_mc_*` modes) were sped up separately, 1.27–1.39× per gym step and bit-identical: see [IMAGE_OBSERVATIONS.md](IMAGE_OBSERVATIONS.md).

## What changed

| # | Technique | Where | Classic 2D gain (cumulative) |
|---|---|---|---|
| 1 | Pass large arguments by `const&`. `is_neighbor_voxel` copied two `std::vector<double>` (malloc + free) per neighbour voxel, 4% of runtime. The interaction-rate accessors took `std::string` by value. | `core/PhysiCell_cell.{h,cpp}`, `core/PhysiCell_phenotype.{h,cpp}` | 1.064× |
| 2 | Exact pre-filter in front of `Cell::add_potentials`: skip pairs that provably have no effect (details below). Also, one cell-type name hash per neighbour instead of four in `standard_cell_cell_interactions`. | `core/PhysiCell_standard_models.cpp` | 1.134× |
| 3 | 2D x-sweep with the transposes fused into the Thomas passes (AVX2, details below). | `BioFVM/BioFVM_solvers.cpp` (`lod2d_x_block_fused`) | 1.29–1.31× |
| 4 | 3D LOD solver: x rows go through the same fused kernel; y and z are vectorised over 64 contiguous x voxels (16 AVX2 chains instead of ~4 scalar chains) with masked tails; the D=0 decay loop is contiguous. | `BioFVM/BioFVM_solvers.cpp` (LOD_3D, `fast3`) | 3D only |

**Pre-filter (2).** `add_potentials(other)` changes nothing except the scratch vector `displacement` when `distance > R` and `distance >= S`. The test `d² > L²·(1+1e-12)` with `L = max(R, S)` guarantees that the rounded `sqrt` exceeds `L`, so only no-effect pairs are skipped. Pairs with a non-finite or negative repulsion product are never skipped. `displacement` is restored as if the last pair had been visited.

**Fused x-sweep (3).** Two columns are built per step from 128-bit row loads plus `insert`/`unpack`, and the chain value stays in a register. The back substitution writes the transposed result straight into the rows. Per element the arithmetic expression and its order are unchanged.

`BIOFVM_LOD3D_SCALAR=1` selects the old 3D loops for A/B tests. Without AVX2 (`-march` without it), the old 2D code runs, and 3D uses plain loops; those are correct (0 mismatches in the harness) but give little gain (4.7 → 4.5 ms per step).

## Results

### physigym (`exploration/lod2d_bench/drive.py`, 1 thread, pinned, 96 gym steps × 15 min, seeded random actions)

| config | baseline ms/step | new ms/step | speedup | identical steps |
|---|---|---|---|---|
| disc (seeds 1–5) | 71.6 ± 2.5 | 57.0 ± 1.3 | 1.256× | 5/5 episodes, all 96 steps |
| C13 influx (seeds 1–5) | 80.4 ± 2.2 | 64.3 ± 1.1 | 1.252× | 5/5 episodes, all 96 steps |

The time per step includes Python and observation building. Raw JSONs are in `results/physigym/`; summarise them with `tools/physigym_summ.py results/physigym`.

### physigym, many envs at once (influx config, 1 thread per env, one process per CPU, 96 steps each)

Throughput here is the rate of a synchronous vec-env: total steps divided by the wall time of the slowest env.

| envs, CPUs | morning build `452b69e9` (steps/s) | current (steps/s) | ms/step per env (current) |
|---|---|---|---|
| 6, physical P-cores 0, 2, …, 10 | 36.5 | 68.1 | 85–89 |
| **12, P-core threads 0–11** | 48.0 / 39.1 (noisy) | **73.4** | 155–164 |
| 20, all CPUs | 41.5 | 62–67 | 182–299 (E-cores are the slow ones) |

This is why `run.py` now defaults to `--num_envs 12 --rl_threads 0`. physigym places env *i* on CPU `rl_threads + i`, so these values put the envs on CPUs 0–11.

### Classic `project`, 2D (`configs/bench2d.xml`: env0 disc config, 63×63, 5 substrates, ~190 cells, 720 min, saves off; main-loop wall time, median of 5 interleaved runs)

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

### Classic `project`, 3D (`configs/bench3d.xml`: same model, 63×63×48 voxels, 30 min, saves off)

| threads | baseline | new | speedup |
|---|---|---|---|
| 1 | 15.45 s | 5.70 s | 2.71× |
| 6 (P-cores 0,2,…,10) | 3.41 s | 1.49 s | 2.28× |

One 3D diffusion step (harness): 4567 → 1415 µs (3.2×).

### Where the time goes now (2D, sampling profiler)

| | baseline | final |
|---|---|---|
| diffusion | 52% | 57% |
| mechanics | 16% (`add_potentials` 13%) | ~12% (pre-filter loop 8%, `add_potentials` 3%) |
| gradients | 6% | 8% |
| secretion | 3–5% | 5% |

In 3D (final): y/z sweeps 43%, x 29%, gradients 21%. The y/z sweeps are now limited by loads and stores: the 6 MB field does not fit in L2.

## Tried, no gain or rejected

- **Exact division through FMA** (Markstein: `q=n·(1/d)` plus two residual corrections). It is correctly rounded: 0 mismatches against `/` over 2.0·10⁹ random dividends × 9970 divisors, including ±0. But it is no faster than `vdivpd` at 16, 32 or 64 rows per block. The chain was latency-bound (store → reload through the buffer), not divider-bound. Fusing the transposes fixed that instead. The code is in `kernels/xsweep_variants.cpp` and `kernels/fma_division_test.cpp`.
- **Gradient pointer cache + loop reorder:** 0.99× in 2D, 1.01× in 3D. Reverted.
- **Lazy gradients:** not bit-identical. Signals read gradients at phenotype time, after the field has changed.
- **PGO:** +0.7%, and cell state diverges from the first save (see the x87 note below).
- **LTO** (`-flto=auto`): +2.5% and bit-identical in this test, but not adopted. Its bit-identity relies on the same x87 placement luck. Also, the LTO link step may re-optimise the core files that the Makefile deliberately keeps at `-O2`.

## Findings that matter for future work

1. **The build uses FMA contraction.** GCC applies `-ffp-contract=fast` even with `-std=c++11`, so `a += c*b` becomes one `vfmadd`. Every bit-identity claim here holds only under the same contraction. New kernels write `add(mul())` and let the compiler apply the same policy; they don't hard-code `fmadd`.
2. **`-mfpmath=both` (Makefile and `setup.py`) is a reproducibility hazard.** It lets GCC compute some scalar ops on the x87 unit, at 80-bit precision and then rounded to double, which is off by 1 ulp now and then. Which ops land there depends on register allocation, so unrelated code changes can flip bits:
   - The first 3D version differed in 5 of 1.7M values because GCC put the scalar tail of one loop on x87 (`fdivrl`). Masked AVX tails fixed it.
   - The baseline itself already has x87 arithmetic in `standard_domain_edge_avoidance_interactions` and the basement-membrane code.
   - PGO's divergence is the same effect.
   - Recommendation: switch to `-mfpmath=sse`. That changes results once versus old runs, but afterwards they stop depending on code layout. I have not measured the speed effect.
3. **Mechanics is O(N²) in this model.** The mechanics voxel is hard-coded at 30 µm (`main.cpp`, `physicellmodule.cpp`). With ~1 µm cells in a 63 µm domain, nine voxels cover everything, so every cell checks every other cell. The pre-filter makes each check cheap, but cost still grows with N². A ~5 µm voxel would scale linearly. It is *not* bit-identical (it changes the order of force summation and of `state.neighbors`, hence RNG use), and I have not measured it.
4. **perf is blocked** (`perf_event_paranoid=4`). `tools/sampler.c` is a working replacement: SIGPROF with backtrace. Build with `EXTRA_FLAGS=-g` for inline-aware attribution.

## Not tested

- Bit-identity with more than 1 OpenMP thread. BioFVM's multi-cell-per-voxel secretion is order-dependent there, even in the baseline. 3D timings at 6 threads are reported, identity is not.
- 3D through physigym.
- Grids with Dirichlet nodes in 3D (the 2D influx config does exercise them).
- Runtime of a non-AVX2 build of the full program (the solver paths were checked in a harness only).
- Episodes with many more cells (the pre-filter gain should grow with N).

## Reproduce

All paths are relative to this folder:
- `tools/run_classic.sh BIN configs/bench2d.xml OUT` runs in a scratch dir and never touches `./output`.
- `tools/same_outputs.sh OUT_A OUT_B` byte-compares the outputs.
- `OMP=1 CPUS=2 tools/ab_time.sh 5 configs/bench2d.xml BIN_A BIN_B` runs an interleaved timing.
- physigym: build both extensions with `pip install --no-deps --no-build-isolation --target DIR custom_modules/extending` from the two trees, then run `exploration/lod2d_bench/drive.py DIR config/disc.xml SEED 1 out.json` from a dir with `config/` and the initial-condition CSV under `data/`.
- Baseline binary: `git worktree add --detach /tmp/base 3f61881c && make -C /tmp/base classic EXTRA_FLAGS=-g`.
