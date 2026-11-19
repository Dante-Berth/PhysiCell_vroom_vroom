# Speeding up PhysiCell/BioFVM for RL — discussion notes

All gain numbers are back-of-envelope estimates from reasoning, **not measurements**.
Nothing here has been profiled yet. Step 0 below is what turns these into real numbers.

## 0. Measure first
Time separately: `step()`, `reset()`, and the diffusion call inside `step()`.
Everything below only multiplies the **diffusion share** of step time (guessed 70–90%).
If Python-side overhead turns out >5%, revisit the C++ question.

## 1. Why PhysiCell is slow vs Isaac-style simulators
- Isaac batches thousands of envs on GPU, tiny fixed state, ~1000 steps of 1/60 s per episode.
  Quoted steps/s are aggregate over envs, not per env.
- BioFVM: implicit LOD diffusion (3 sequential Thomas sweeps per substrate), memory-bound.
  dt_diffusion 0.01 min vs dt_gym 15 min => ~1500 substeps per gym step.
  Config values seen: dt_diffusion 0.01, dt_mechanics 0.1, dt_phenotype 6, dt_gym 15.
- Dynamic cell count, global singletons (one env per process), OpenMP only inside one env.
- Physigym: Cython bridge per step; `reset()` may re-parse XML, rebuild domain, write output.

## 2. What the repo already has
- `BioFVM/OPTIMIZATION_REPORT.md`: SIMD, SoA Thomas solver, merged OMP regions. ~1.6x on 63x63x1, 5 substrates.
- `BioFVM/CUDA_GPU_NOTES.md`: GPU-resident diffusion, correct to 1.78e-15 on RTX 4090,
  but only 1.1–2x vs 32-thread CPU, and only on large grids (256K–4M voxels).
  Cell secretion kernel is the next bottleneck. Small RL grids don't amortize GPU launch costs.

## 3. Options and rough gains (on diffusion share of step)
| Change | Est. gain on step time | Cost |
|---|---|---|
| Larger `dt_diffusion` (0.01 -> 0.1) | up to ~5–8x if diffusion dominates | config; check accuracy (LOD is unconditionally stable, error not stability) |
| Coarser voxels | ~4x on diffusion (2D, 2x per side) | check accuracy |
| Fewer substrates | ~proportional | model change |
| Spectral/exponential diffusion step (sec. 5) | ~10–100x on diffusion | standalone test first |
| float32 field only (sec. 6) | ~1.3–1.8x | typedef refactor |
| FPGA kernel (sec. 7) | ~3–4x total (Amdahl) | weeks + hardware |
| Pure C++ physigym + RL | ~1% on step() | rewrite, not worth it |
| N envs on N cores, persistent pool | ~Nx throughput | process pool |
| In-memory reset, no SVG/full-data output | unknown, could be large on short episodes | small |

## 4. BioFVM-B (arXiv 2602.05017) — how its speedup works
- Code: `https://github.com/bsc-life/BioFVM-B.git` (from a link in the PDF; not verified public, license unknown).
- Contiguous 4D density array (x,y,z,substrate) instead of `vector<vector<double>>`: less indirection, -26..36% memory.
- SIMD across *independent tridiagonal lines*, not along a line. x-sweep vectorizes over y,z;
  y-sweep over z and substrates. Original BioFVM could only vectorize over ~10 substrates.
- MPI: 1D partition, x-sweep pipelined with non-blocking blocks, blocks = factor x nodes.
- AVX256D, 112 threads/node, no hyper-threading; AVX512 gave nothing (throttling).
- Single-node 4% liver case: 241 ms -> 107.5 ms (2.24x). The 34.8x / 196.8x figures are multi-node.
- For a 63x63x1 grid the y-sweep vector length is only 5 (z=1, 5 substrates), so little gain.
  Idea: make x contiguous so the y-sweep vectorizes over x too (length 63x5 = 315). Not checked against this repo's layout.
- Wider vectors (RISC-V RVV, SVE): future work in the paper; not relevant on an i7-13800H (AVX2). Grid shape is the limit, not vector width.

## 5. Spectral / exponential diffusion step (recommended first experiment)
Per substrate: rho' = D lap(rho) - lambda rho + S.
For constant S over a step T: rho(T) = e^{TA} rho(0) + A^-1 (e^{TA} - I) S.
With zero-flux walls A is diagonalized by a DCT (finite-volume discrete eigenvalues):
`mu_k = D * sum_axes (2 - 2cos(pi k / n)) / dx^2 + lambda`, then per mode
`rho_k <- exp(-mu_k T) rho_k + (1 - exp(-mu_k T)) / mu_k * S_k`.
At 63x63 use dense DCT matrices (two matmuls), no FFT library needed. Keeping only K low modes is a built-in, exact, linear "latent space".
- Uptake is proportional to rho with per-voxel rates -> not diagonal. Use Strang splitting:
  pointwise `exp(-uptake*T/2)`, spectral diffusion for T, pointwise `exp(-uptake*T/2)`.
- Cells change every dt_phenotype (6 min), so use T ~ 1–6 min: 3–15 spectral steps instead of 1500 (~100x).
- Zero-flux walls -> DCT; Dirichlet -> DST. One-sided wall influx = boundary flux, add as source in boundary voxels (flux/dx).
- Test plan (standalone numpy): one substrate with real D, lambda, grid; Gaussian init + wall source.
  Reference = implicit LOD at 0.01 min (and smaller dt to measure its own error; LOD is only 1st-order in time).
  Report max relative error, mass drift, error vs T in {1, 6, 15} min, with/without uptake.
- Then integrate into the BioFVM diffusion hook with precomputed DCT matrices per substrate.
- Conserves mass and keeps positivity under control, unlike a learned surrogate.


## 5b. Spectral step: measured result (C++, 1 thread, T=15 min, vs LOD_2D dt=0.002 as accuracy reference)
Code: `BioFVM/BioFVM_diffusion_spectral.{h,cpp}`, opt-in with `BIOFVM_SOLVER=spectral`; test: `make test-spectral`
(`BioFVM/tests/test_spectral_vs_lod.cpp [NX NY NS N_AGENTS]`). Not yet run inside a full PhysiCell/physigym episode.
**Correction to sec. 5:** the ~100x there came from taking fewer, larger substeps. Plain BioFVM LOD is unconditionally stable and gets the
same speedup by just raising `dt_diffusion` (LOD dt=0.1: 10x, dt=1: ~95x on 63x63). The spectral step is NOT faster than LOD at the same dt
(dense O(n^3) per substrate: ~5-10x slower per step at 63x63, worse on bigger grids: 0.9x at 256x256 for dt=0.1).
What it buys: exact diffusion/decay at any dt. Pure diffusion at dt=1: spectral 1.6e-5 vs LOD 7.9e-3 max rel err.
But with cell secretion/uptake the error at dt=1 is ~0.16-0.17 for BOTH (Lie splitting of the sources dominates), so the accuracy edge mostly vanishes.
Scaling: more substrates ~linear (fine); more cells independent of the solver (agent secretion cost scales with number of diffusion steps, so larger dt helps there too);
bigger grids: spectral gets worse (dense DCT), LOD stays O(N).
Practical lever: raise `dt_diffusion` (project main loop requires dt_diffusion <= dt_mechanics = 0.1 unless mechanics dt is raised too), then check the RL metrics on real episodes.
Test-harness pitfall found: LOD_2D caches coefficients (and bakes in dt) per Microenvironment address; a new Microenvironment at a reused address silently reuses stale coefficients.

## 5c. CORRECTION on the dt limit (found while writing exploration/timestep_speed_limits.pdf)
BioFVM multiplies every cell's secretion/uptake by V_cell / V_voxel (`set_internal_uptake_constants`, BioFVM_basic_agent.cpp:151).
This config: voxel = 1x1x1 = 1 um^3, cells 2-3 um^3 => effective cell rates are 2-3x the XML values (tumor_molecule: 1.0*3 + decay 0.1 = 3.1 /min).
`exploration/max_dt.py` now includes the factor: dt_max = 0.032 min, suggested dt_diffusion = 0.025 (2.5x fewer steps), NOT 0.05-0.1 as said earlier.
My synthetic tests used volume = voxel volume and weaker rates (rate*dt ~10x smaller than the real model), so their errors at dt 0.1 do not transfer.
Next: convergence test on real episodes (dt 0.01 / 0.025 / 0.05) before adopting anything.
Ideas not yet tested: exact exponential cell step instead of implicit Euler, Strang splitting of sources, bigger voxels (changes the model), D=0 for near-static substrates (cytokine), crowding check.

## 5d. Tested ideas (exploration/test_dt_ideas.py -> dt_ideas_results.json/.txt; write-up in timestep_speed_limits.pdf, LaTeX in exploration/latex/)
numpy re-implementation of BioFVM's equations on this config (63x63, 5 substrates, 450 static cells, 15 min, ref = EXACT+EXP+Strang at dt 0.001). Error = worst local voxel error / field max.
Today (LOD, implicit cell step, Lie): 0.65% at dt 0.01, 1.6% at 0.025, 3.2% at 0.05, 6.1% at 0.1 (error ~ dt).
Best practical variant LOD + exact cell step + Strang: 0.32% / 0.80% / 1.6% / 3.2%. Exact DCT diffusion + exact cell + Strang: 0.011% / 0.071% / 0.28% / 1.1% (second order), same accuracy as today at dt 0.076, but per-step cost ~5x (dense DCT).
Modelled wall time (measured per-step C++ costs): equal accuracy -> 1.1x; 2x error budget -> 2.2x (LOD-EXP-STR dt 0.025); 5x budget -> 9x (dt 0.1).
Exact cell step alone: worse (0.94% vs 0.65%); Strang alone: small gain (0.48%). Crowding (3 cells/voxel): error ~2x larger. Freezing cytokine (D 0.003 -> 0): 7% after 15 min, 29% after 240 min -> rejected. dx=2 voxels: 13% tumor_molecule, 138% cytokine vs block-averaged fine -> changes the model.
Not tested: moving/dividing cells, real episodes, dt randomization (needs the LOD cache fix).

## 5e. Real PhysiCell / physigym paired-dt experiments (scripts in exploration/paired_dt/, paths inside are scratchpad-specific)
Classic `project`, same seed, dt 0.01 vs 0.025, no drug, 7200 min: tumor counts identical in 22/24 runs (rho ~1.0); field tumor_molecule -1.05% (matches numpy test).
physigym ModelPhysiCellEnv, RANDOM drug actions, same seed/IC/actions: trajectories diverge within 15-75 min (even dt 0.0125 vs 0.01); same-dt replicate is bit-identical (control).
Distribution over 100 episodes per dt (seeds 101-200): return first 266 steps -79.07 vs -80.28 (CI of diff -3.55..+1.14, p=0.31), episode length 332.3 vs 328.0 (p=0.31), KS p>=0.28.
Full-episode return is ~-99.7 +- 1.75 (near constant, uninformative). Paired-by-seed rho only 0.17-0.33 -> MFPG-style correlation would cut variance by ~rho^2 = 5-10%.
Caveats: random policy only; 100 episodes/arm detect d>=0.4 (80% power); a trained policy may be more sensitive.
physigym pins env_id -> core (assign_cpu_affinity): launching many envs outside vec_envs with env_id 0 puts them all on one core.

## 6. Reduced precision
- float32 for the diffusion field and solver: diagonally dominant, rel. error ~1e-7/op. Fine.
- Keep double: simulation time (float32 breaks at t~1e5 min with dt 0.01), volume/cycle/death accumulators,
  cell positions, reductions (mass checks), source-term accumulation.
- Never float16/bfloat16 (diffusion increments vanish).
- Gain: AVX2 lanes 4 -> 8, half the memory => ~1.5–2x on diffusion, ~1.3–1.8x total.
  Much bigger on consumer GPUs (fp64 is 1/64 rate on RTX 4090).
- Check: fp64 vs fp32 builds, same seeds; compare mass drift, steady profiles, and RL metrics
  (returns binned by `ic_band_frac`) across 5–10 seeds. Trajectories already diverge due to stochastic events.

## 7. FPGA
- Field (63x63x5 doubles ~160 KB) fits on-chip; batched Thomas pipelines well. Kernel maybe 5–10 us/substep vs 100–300 us CPU.
- Amdahl: cells stay on CPU => ~3–4x total. Per-substep source coupling over PCIe (1500 round trips) eats the gain
  unless sources are batched (approximation). Double precision is costly on FPGA.
- Weeks of HLS work + card cost. Not worth it before sec. 3 config changes and sec. 5.

## 8. Learned latent surrogate
- Field part doesn't need learning (sec. 5 is exact and conserves mass).
- Whole-sim world model (Dreamer-style / neural operator): fast and batchable, training data is a byproduct of PhysiCell runs.
  Risks: compounding rollout error, RL exploiting model error, no mass conservation/positivity, dynamic cell counts.
- Use only for pre-training/screening; validate and fine-tune on real PhysiCell.

## 9. How much complexity is needed (ablation)
Coarsen one thing at a time (dt_diffusion, voxel size, substrates, 2D vs 3D), 3–5 seeds each,
compare reward-relevant quantities (tumor size, drug near the wall, T-cell counts, returns by `ic_band_frac`).
Stop when the ranking of policies/conditions is unchanged at ~10x lower cost; keep the full model for validation.

## 10. IsiCell (https://gitlab.com/isicell-irit/isicell) — unverified
- README: web platform for co-designing agent-based models (LGPL v3). No speed claims, no GPU/Python/RL mentioned.
- `core/` has CMake + Doxygen (likely C++). Modular repos: delaunaymassspringdamper, hertzianphysics, diffusion2d, diffusion (3D), grimesoxygen, 2dgrid, spheroidmanager.
- No benchmark vs PhysiCell found. If faster, probably because you compose only the modules you need (guess).
- Next step if wanted: clone, read the diffusion modules, run a matched benchmark (same grid, dt, cell count).

## Next actions (suggested order)
1. Profile `step()` / `reset()` / diffusion fraction.
2. Try larger `dt_diffusion` and coarser grid with the ablation in sec. 9.
3. Standalone spectral-step test (sec. 5).
4. Persistent process pool + in-memory reset + no output files.
5. Only then float32, GPU batching, or FPGA.

## 11–12. Kernel work, 2026-11 (MEASURED, bit-identical)
Moved to [`perf_bench/REPORT.md`](perf_bench/REPORT.md): part 1 (LOD_2D rework, physigym 1.53–1.57x) and part 2
(by-ref calls, mechanics pre-filter, fused x-sweep, 3D LOD; physigym 1.25x more, 3D 2.7x). Observation
builders and crash fixes are parts 3–4 there. Overview: [`BENCHMARKS.md`](../BENCHMARKS.md).
