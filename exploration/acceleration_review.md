# Accelerating PhysiCell/BioFVM for RL: a short literature review (12 Dec 2026)

**Summary.**
- Published accelerations (GPU about 40×, MPI up to 197×, GPU agent codes up to 150×) all target large grids: 10⁵ to 10⁹ voxels. Our grid is 64×64×1 with 5 substrates (about 20k unknowns), so most of these gains do not transfer. The repo's own CUDA test already shows this: only 1.12× at 256K voxels.
- By our cost model, at dt 0.025 a gym step costs 47.4 ms: about 20 ms diffusion (600 × 34 µs) and 27 ms for the rest. Even an infinitely fast diffusion solver therefore gives at most 1.76×. The next gains must come from the 27 ms, from running more envs in parallel, or from needing fewer env steps.
- Ranked for this repo: (1) dt_diffusion = 0.05–0.1 with LOD+exp_strang, then a seed study; (2) profile the 27 ms, and test a mechanics voxel smaller than the current 30 µm (only ≈3×3 mechanics voxels on our 64 µm domain, see idea 3b); (3) skip the tridiagonal solve for substrates with D = 0, and step slow substrates at a larger dt; (4) more envs per machine; (5) learned surrogates or world models, which change the problem being solved.
- **Update (measured, §2b):** the 27 ms is mostly two mechanics loops: velocity ≈10 ms and cell–cell interactions ≈9.5 ms. The interactions are dominated by random draws (≈24 per cell per mechanics step). A faster `UniformRandom` with the same bits gives −33% on that loop (repo default now). Skipping zero-probability draws, plus a 5 µm mechanics voxel, gives about −30% on the gym step; both are opt-in until a seed study confirms them.
- **Seed study done (300 seeds per arm, measured):** dt 0.05 and 0.1 with LOD+exp_strang, and the two options at dt 0.025, are all equivalent to dt 0.01: every 95% CI is within ±0.24 SD. Paired speed-ups against dt 0.01: dt 0.1 ES 2.50×, dt 0.05 ES 2.11×, options at dt 0.025 2.01× (1.21× over plain dt 0.025). The 600 reference episodes reproduce the earlier study bit for bit with the faster `UniformRandom`. Details and the speed against the original PhysiCell are in section F of reports/2026-12-12/dt_solver/.
- Memory management (§1b) and differential-equation methods (§1c) were added on request. The memory ideas act on the 27 ms. Explicit or exact (DCT) diffusion steps act on the 20 ms.

"Measured" below means measured in this repo (dt_solver report, seed studies). "Estimated" means computed from the cost model T(n) = R + c·n (R = 27.0 ms, c = 34 µs) and not run.

## 1. What the literature reports

| Work | What is accelerated | Method | Reported gain (their baseline) | Transfer to our 64×64 grid |
|---|---|---|---|---|
| Stack, Macklin, Searles, Chandrasekaran 2021 [1] | BioFVM diffusion only | OpenACC on A100 | ≈40× vs 1 EPYC core; 9× for 64-core OpenMP vs the same core; 5.5× vs 64 cores on a 21-day run | Poor: GPU launch latency (µs) is comparable to our whole 34 µs step |
| Estragues-Muñoz et al. 2026, BioFVM-B [2] | BioFVM diffusion only | MPI+OpenMP+AVX2, contiguous 4-D array, SIMD across independent tridiagonal lines | 2.24× on one node vs BioFVM; 34.8× / 196.8× multi-node vs BioFVM / BioFVM-X | MPI: no. **SIMD across lines: yes** (see idea 6) |
| Saxena et al. 2021, BioFVM-X [3] | BioFVM kernels | MPI 1-D x-decomposition + OpenMP | Scales to ≈0.5·10⁹ voxels, hundreds of substrates | No (single small domain) |
| Clascà et al. 2023, PASC [4] | Whole PhysiCell (agents + diffusion) | Memory management, load balance, locality-aware parallelization | 2.4× vs original PhysiCell | **Yes, on the 27 ms part**: same code base, same kind of hotspots |
| asmelko/paraBioFVM [5] | Diffusion, secretion, gradients | C++20 OpenMP + vectorization; OpenCL path; float32 by default | No numbers given | Possible source of a float32 vectorized kernel |
| Du et al. 2023, Gell [6] | Whole hybrid simulator | GPU agents + diffusion | ≈150× vs parallel CPU, 1/10 memory | Only with many cells or many envs on one GPU |
| Richmond et al. 2023, FLAME GPU 2 [7]; Chaste + FLAME GPU 2, 2026 [8] | Agent interactions | GPU ABM library (CUDA/Python) | 16M agents (Sugarscape); Chaste proof of concept | Same remark: worth it only for batched envs |
| Breitwieser et al. 2022, BioDynaMo [9] | Whole ABM engine | Optimized C++ engine | 1.72·10⁹ agents on one server; follow-up up to 524× (median 159×) over their unoptimized version | Different engine; would be a rewrite |
| Weng et al. 2022, EnvPool [10] | RL env execution | C++ thread pool, async batched envs | 1M frames/s Atari; 2.8× vs Python subprocesses on a laptop | **Yes**: physigym is already C++ underneath |
| Gymnax / PureJaxRL / JAX-LOB [11] | Env + learner on one GPU | JAX `vmap` over envs | 10× (one run), 7× for JAX-LOB, 4000× when many runs are batched | Only after a JAX rewrite of the env (changes results) |
| Toledo-Marín, Fox, Sluka, Glazier 2021 [12] | Steady diffusion solve | CNN surrogate | ≈1000× vs direct solve | Steady state only; our fields are transient |
| U-Net CPM surrogate 2025 [13]; LSTM PhysiBoSS surrogate [14] | Whole ABM | Learned emulator | 590× (CPM, 100 steps ahead) | Changes the simulator; needs validation |
| Hafner et al. 2025, DreamerV3 [15] | RL sample efficiency | Learned world model | Fewer real env steps | Reduces the number of PhysiCell calls, not their cost |

Numerical methods behind ideas 1–2: Strang splitting [16], exponential integrators [17], mixed precision for ADI and Runge–Kutta [18, 19].

## 1b. Memory management

| Work | Technique | Reported effect | Relevance here |
|---|---|---|---|
| Breitwieser et al. 2023, BioDynaMo PPoPP [21] | Agents sorted along a Morton (Z-order) curve, a pool allocator matched to that order, and a NUMA-aware iterator | Part of the 159× median / 524× max gain over their own unoptimized engine. Morton chosen over Hilbert because Hilbert decoding costs more than it gains | Sorting: maybe (≈100–250 cells in gym episodes; PhysiCell stores `Cell*` scattered on the heap). NUMA: no (one socket) |
| Clascà et al. 2023 [4] | Memory management + locality-aware parallelization in PhysiCell | 2.4× overall. A *voxel-based* parallel velocity update was **slower** (empty voxels, load imbalance) | Yes, same code. Warning: do not parallelize over mechanics voxels |
| SoAx 2017 [22]; PICsar2D [23]; ESPResSo++ [24] | Structure of arrays (SoA), or AoSoA blocks of SIMD width, for the fields a hot loop reads | SoA wins when a loop reads few fields of a large struct; AoS is fine when it reads most of them | Yes: a PhysiCell `Cell` with its `Phenotype` is several kB, but ≈160 cells (gym mean) mostly fit in L2. The SIMD pre-filter (fa8c95d5) already packs the mechanics fields; the cell secretion/uptake step and the phenotype loop do not |
| Batched tridiagonal solvers: Intel compact layout [25], Giles et al. Oxford [26], hipSPARSE `gtsvInterleavedBatch` | Interleave many small systems so that each SIMD lane solves a different system | Up to 4.5–21.6× for tiny systems (Intel's own benchmark); ≈90% of STREAM bandwidth [26] | Yes: this is the BioFVM-B idea (6) applied to our 64+64 lines × 5 substrates per LOD step |
| BioDynaMo neighbour search [27]; PhysiCell PR #413 [28] | Uniform grid sized to the interaction radius, instead of a kd-tree or a fixed large voxel | Up to 100× on BioDynaMo's mechanics step. PhysiCell made `mechanics_voxel_size` configurable (it was 30 µm hard-coded) | **Yes: see idea 3b** |

## 1c. Differential-equation methods

| Method | What it gives | Cost per step vs LOD | Our case |
|---|---|---|---|
| Forward Euler, 5-point stencil | Positive if 1 − 4r − λΔt ≥ 0 (2D), r = DΔt/Δx² | One pass, no recurrence, fully vectorizable (estimated cheaper than the 2 Thomas sweeps) | anti/pro (D = 3): r = 0.075 at Δt 0.025, so positive. r = 0.30 at Δt 0.1, so **not** positive. The cell step stays implicit/exponential |
| Runge–Kutta–Chebyshev (RKC) [29, 30] | Explicit, stability interval grows as s² with s stages; IMEX-RKC treats the stiff reaction implicitly | s stencil passes | Δt 0.1 with s = 2 stages would cover r = 0.30 (estimated). Positivity is not guaranteed in general |
| IMEX Runge–Kutta [31] | Explicit diffusion + implicit reaction, higher order | Several stages | Order is not our limit (the seed study shows equivalence at order 1) |
| Exponential integrators [17]; exact DCT step [32, 33] | Exact diffusion+decay for any T when D, λ are constant: the Neumann Laplacian is diagonal in the cosine basis | Two 64×64 matrix products per substrate (estimated), done once per cell-update period T instead of T/Δt steps | Already planned in `speedup_notes.md` §5 with Strang splitting for uptake. Earlier spectral runs were invalidated by the gradient bug (dt_solver report, Prop. "bug"), so they must be redone |
| Multirate (Savcenco-type) [20] | Different Δt per component | — | Per substrate: drug_1 (D = 0) and cytokine (D = 0.003) need no diffusion solve at Δt ≤ dt_phenotype |
| Mixed precision [18, 19] | FP32 inner solves, FP64 accumulation | ≈1.5× in the literature | Idea 5 |

## 2. Ideas for this repo, ranked

**1. dt_diffusion = 0.05–0.1 with LOD+exp_strang (config + a seed study).**
- Basis: LOD stays positive and bounded at every Δt (Prop. "safe" in the dt_solver report), and the steady-state shift is O(Δt) and confined near the cells. The literature supports splitting the stiff local part (uptake) exactly and the diffusion implicitly [16, 17].
- Estimated cost: dt 0.05 gives 300 steps, so 37.2 ms (1.27× vs 0.025). dt 0.1 = dt_mechanics gives 150 steps, so 32.1 ms (1.48× vs 0.025, 2.43× vs 0.01).
- Measured so far: LOD+ES is equivalent at 0.025. The harness error grows linearly with Δt (order 1.07) up to 0.1.
- **Done (12 Dec):** equivalent at 0.05 and 0.1 (300 seeds, |d| ≤ 0.24); 2.11× and 2.50× faster than dt 0.01. Trap: each gym step lasts 15 + Δt min (`physicellmodule.cpp:263` resets the countdown at each call, and the test at line 344 runs before the decrement), so the episodes cut by the time limit have 480 / 479 / 477 steps at Δt 0.01 / 0.05 / 0.1; compare lengths in minutes.
- Risk: the episode-level effect at 0.1 is unknown. CN-ADI is excluded at 0.1 because it is unstable from r ≈ 5.7 (measured).

**2. Per-substrate work (C++, small).**
- drug_1 has D = 0 in the base config, so its "diffusion" is pure decay: replace the tridiagonal solve by ρ ← ρ/(1+λΔt), or by e^{−λΔt}ρ.
- cytokine has D = 0.003, so r = 3·10⁻⁴ at Δt 0.1. It could be stepped at dt_phenotype (multirate idea; Savcenco-type schemes [20]).
- Estimated gain: up to 2/5 of the diffusion share (≈8 ms of 20 at dt 0.025), *if* the Thomas sweep cost scales with the number of substrates. It may not: the current loop vectorizes over substrates, so this needs a measurement.
- The D = 0 case changes results only at round-off level.

**3. Profile the 27 ms residual — done, see §2b.**
- Clascà et al. [4] obtained 2.4× on the same code base with memory layout, load balance and locality.

**3b. Mechanics voxel size (one constant; results change at round-off level).**
- `custom_modules/extending/physicellmodule.cpp:116,175` (the gym path; also `main.cpp`, `main_timed.cpp`) set `mechanics_voxel_size = 30`. On a 63 µm domain that makes a 3×3 mechanics grid. Gym episodes start with 104 cells (≈160 on average over an episode) of volume 2–3 µm³ (radius ≈ 0.8 µm), so each cell's 3×3 neighbourhood holds almost all the other cells. (`cells.csv`, 640 cells, is not used by the gym.)
- Largest interaction distance: 1.25·(r_i + r_j) ≈ 2.8 µm for grown cells, so any voxel ≥ 3 µm is safe.
- Measured (seed 1, per cell and per call): velocity 541 ns at 30 µm, 430 at 15, 382 at 10, 370 at 5, 385 at 3.5. So about −30%, far below the ≈100× pair count estimate: the SIMD pre-filter already makes rejected pairs cheap.
- Now opt-in: `PHYSICELL_MECH_VOXEL=5`. The pair visit order changes, so outputs are not byte-identical. Seed study done: equivalent (with skip-zero, |d| ≤ 0.21 against dt 0.025), 1.21× faster at dt 0.025.
- PhysiCell only searches neighbour voxels, so the voxel must stay ≥ the maximum interaction distance. PR #413 [28] made the size configurable; BioDynaMo reports up to 100× on its mechanics step from a well-sized uniform grid [27].
- The SIMD pre-filter (fa8c95d5) already makes each rejected pair cheap, so the real gain is unknown until profiled (idea 3). The pair visit order changes, so outputs will not be byte-identical, and an equivalence seed study is needed.

**3c. Memory layout of cells (no result change if the order of sums is kept).**
- Sort cells along a Morton curve every k mechanics steps, and keep the hot per-cell fields (position, radius, velocity, secretion/uptake rates) in SoA arrays [21, 22]. This extends the packed copy of fa8c95d5 to the secretion/uptake and phenotype loops.
- Low priority after the profile: with ≈160 cells the hot data is small, and the loops measured are dominated by random draws and the pair tests.

**4. More envs per machine (throughput, no result change per env).**
- The seed studies ran 1 thread per env (`threads_per_env = 1`). The training factory already has `num_envs`.
- EnvPool [10] shows that a C++ thread pool with async stepping beats Python subprocesses by 2.8× even on a laptop. The physigym global singletons currently force one env per process, which is the obstacle.
- Gain: throughput ≈ number of physical cores (estimated). The P/E core asymmetry on the i7-13800H (6P + 8E) will make envs on E-cores slower; see the benchmarking memory.

**5. float32 fields (results change at round-off level, then chaotically).**
- Literature: FP32 gives ≈1.5× on GPU diffusion solvers [18, 19]. FP16 alone is not accurate enough.
- paraBioFVM [5] is float32 by default.
- Estimated gain: ≤1.5× on the 20 ms, so ≤1.2× on the step. It needs a seed study, because the trajectories diverge.

**6. SIMD across independent lines (BioFVM-B layout [2]).**
- With a 64×64×1 grid and 5 substrates, the y-sweep has vector length 5 today. Making x contiguous gives 64×5 = 320 independent lines.
- Gain unknown at this size: the measured single-node gain of BioFVM-B (2.24×) was on a much larger grid.
- Bit-identical if the arithmetic order per line is kept.

**7. GPU (not recommended alone).**
- Literature [1] and repo notes (`BioFVM/CUDA_GPU_NOTES.md`): 1.12× at 256K voxels, 2.05× at 4M, vs 32 CPU threads. At 4096 voxels the GPU loses.
- A GPU becomes useful only when many envs share it in one kernel (batch dimension = env), as in Gell, FLAME GPU 2 and Gymnax [6, 7, 11]. That is a rewrite of the env.

**8. Surrogates and world models (change the problem).**
- A CNN surrogate of the diffusion step [12] targets the 20 ms only (max 1.76×) and gives no positivity guarantee.
- A learned emulator of the whole env [13, 14], or a world model inside the RL agent [15], reduces the number of PhysiCell calls instead. Results then depend on the surrogate's error, which must be measured against PhysiCell with a seed study.

## 2b. Measured profile of one gym step (12 Dec 2026)
Timers in a scratch build, seeds 0–2 at dt 0.025, default LOD, 1 thread, P-core alone (the other P-cores ran a seed study). Mean of 3 episodes, ms per gym step:

| part | ms | share |
|---|---|---|
| diffusion solver (600 calls, ≈28 µs each) | 16.6 | 37% |
| velocity (mechanics, 150 calls) | 10.2 | 23% |
| cell–cell interactions (phagocytosis/attack/fusion draws) | 9.5 | 21% |
| Python + bridge (wall − C++ step) | 2.8 | 6% |
| secretion/uptake (600 calls) | 2.1 | 5% |
| positions, gradients, phenotype, intracellular, probe | 3.1 | 7% |
| total | 45 (wall 44.9) | |

The fitted model (R = 27.0 ms, diffusion 20.4 ms) is close: measured R ≈ 28 ms, diffusion 16.6 ms. At dt 0.01 the profile gives 77.2 ms vs 78.0 ms in the seed study.

**Random draws.** `standard_cell_cell_interactions` makes up to 4 `UniformRandom()` calls per neighbour, even when the rate is 0 (all phagocytosis rates are 0 in this config). One draw cost ≈48 ns in a micro-benchmark with the extension's flags (CPU throttled, so absolute values are high; ratios are what count):

| variant | ns/draw | same bits |
|---|---|---|
| current (`thread_local` generator + `uniform_real_distribution`) | 48 | — |
| direct `double(g()) · 2⁻⁶⁴` (libstdc++ `generate_canonical` reduced) | 39 | yes, 2·10⁸ draws |
| + `static thread_local` (local-dynamic TLS) | 35 | yes |
| global generator, no TLS (not thread-safe, reference only) | 16.5 | yes |

Applied in the repo (default, `core/PhysiCell_utilities.cpp`): direct canonical + `static thread_local`. Verified bit-identical on 2 full episodes (instrumented build) and on 6 full episodes against the earlier seed study (repo build). Episode effect on seed 2: cell–cell interactions 12.6 → 8.4 ms, wall −10%.

Opt-in, same model law but a different random stream (`PHYSICELL_SKIP_ZERO_DRAWS=1`, `core/PhysiCell_standard_models.cpp`): no draw when the probability is ≤ 0. Cell–cell interactions 13.2 → 2.95 ms; with `PHYSICELL_MECH_VOXEL=5` the wall goes 55.9 → 39.2 ms on seed 2 (−30%). Seed study at 300 seeds: equivalent, see the update at the top.

## 3. What is not worth it here
- MPI/distributed BioFVM (BioFVM-X, BioFVM-B multi-node): our domain fits in L1/L2 cache.
- Second-order time schemes for speed alone: CN+ES reaches the dt-0.01 error at Δt 0.060 (measured harness), but the step costs 1.8× a LOD step (estimated). The episode-level gain was only 4% over LOD at 0.025 (measured).
- Recoding in C++23: answered earlier, no gain.

## References
Verification status: **[R]** page or abstract read in this session; **[S]** only search-engine snippet seen.

1. [R] M. Stack, P. Macklin, R. Searles, S. Chandrasekaran. *OpenACC Acceleration of an Agent-Based Biological Simulation Framework.* arXiv:2110.13368, 2021. https://arxiv.org/abs/2110.13368 — code https://github.com/matt-stack/PhysiCell_GPU
2. [R] J.-L. Estragues-Muñoz, C. Alvarez, A. Montagud, D. Jimenez-Gonzalez, A. Valencia. *A novel scalable high performance diffusion solver for multiscale cell simulations.* arXiv:2602.05017, 2026. https://arxiv.org/abs/2602.05017
3. [S] G. Saxena et al. *BioFVM-X: An MPI+OpenMP 3-D Simulator for Biological Systems.* CMSB 2021, LNCS, doi:10.1007/978-3-030-85633-5_18. https://gitlab.bsc.es/gsaxena/biofvm_x
4. [S] M. Clascà et al. *Lessons learned from a performance analysis and optimization of a multiscale cellular simulation.* PASC '23. arXiv:2306.11544. https://arxiv.org/abs/2306.11544
5. [R] asmelko. *paraBioFVM.* https://github.com/asmelko/paraBioFVM (no paper, no license shown)
6. [S] J. Du et al. *Gell: A GPU-powered 3D hybrid simulator for large-scale multicellular system.* PLoS ONE 2023. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10353785/
7. [S] P. Richmond et al. *FLAME GPU 2: A framework for flexible and performant agent based simulation on GPUs.* Softw. Pract. Exp. 53(8):1659–1680, 2023, doi:10.1002/spe.3207.
8. [S] *GPU acceleration of cell-based simulations in Chaste using FLAME GPU 2.* bioRxiv 2026. https://www.biorxiv.org/content/10.64898/2026.01.13.699201
9. [S] L. Breitwieser et al. *BioDynaMo: a modular platform for high-performance agent-based simulation.* Bioinformatics 38(2):453–460, 2022, doi:10.1093/bioinformatics/btab649. Follow-up: arXiv:2301.06984 (PPoPP '23).
10. [S] J. Weng et al. *EnvPool: A Highly Parallel Reinforcement Learning Environment Execution Engine.* NeurIPS 2022 Datasets and Benchmarks. arXiv:2206.10558.
11. [S] R. T. Lange, *gymnax*, https://github.com/RobertTLange/gymnax ; JAX-LOB, arXiv:2308.13289 ; JaxMARL, arXiv:2311.10090.
12. [S] J. Q. Toledo-Marín, G. Fox, J. P. Sluka, J. A. Glazier. *Deep Learning Approaches to Surrogates for Solving the Diffusion Equation for Mechanistic Real-World Simulations.* Front. Physiol. 12:667828, 2021. arXiv:2102.05527.
13. [S] *Surrogate modeling of Cellular-Potts agent-based models as a segmentation task using the U-Net neural network architecture.* arXiv:2505.00316, 2025.
14. [S] LSTM meta-model validated on PhysiBoSS 2.0 (TNF on 3T3 spheroid), Politecnico di Torino. https://iris.polito.it/retrieve/handle/11583/2996625/782197 (authors and title not verified)
15. [S] D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap. *Mastering diverse control tasks through world models.* Nature 640:647–653, 2025, doi:10.1038/s41586-025-08744-2.
16. [—] G. Strang. *On the construction and comparison of difference schemes.* SIAM J. Numer. Anal. 5, 1968 (from memory, as in the dt_solver report).
17. [S] M. Hochbruck, A. Ostermann. *Exponential integrators.* Acta Numerica 19:209–286, 2010, doi:10.1017/S0962492910000048.
18. [S] Mixed-precision GPU ADI (GADI) for reaction–diffusion, 2.6–3.1× over FP64: arXiv:2504.06889, 2025.
19. [S] FDiRW mixed-precision diffusion solver, FP32 1.55× / FP16 1.91× vs FP64: arXiv:2408.11376 ; M. Croci, G. Rosilho de Souza, mixed-precision RK, arXiv:2109.12153.
20. [S] Multirate time stepping for reaction–diffusion (Savcenco-type), LLNL LDRD report. https://ldrd-annual.llnl.gov/archives/ldrd-annual-2016/computing/integrators
21. [S] L. Breitwieser, A. Hesam, F. Rademakers, J. Gómez Luna, O. Mutlu. *High-Performance and Scalable Agent-Based Simulation with BioDynaMo.* PPoPP '23, pp. 174–188, doi:10.1145/3572848.3577480. arXiv:2301.06984.
22. [S] *SoAx: A generic C++ Structure of Arrays for handling Particles in HPC Codes.* arXiv:1710.03462.
23. [S] *PICsar2D: Public Release.* arXiv:1707.01598 (AoSoA layout).
24. [S] *Code modernization strategies for short-range non-bonded molecular dynamics simulations.* arXiv:2109.10876.
25. [S] Intel compact batched layout for small matrices (interleaved in blocks of SIMD width), as summarized by the search engine; paper not identified. **Not verified.**
26. [S] M. Giles et al. Batched tridiagonal solvers on SIMD/SIMT architectures (Oxford), https://people.maths.ox.ac.uk/gilesm/files/toms_16b.pdf (title not verified).
27. [S] BioDynaMo GPU neighbour search, uniform grid instead of kd-tree, CERN openlab, arXiv:2105.00039.
28. [S] PhysiCell pull request #413, `mechanics_voxel_size` moved to the XML config (seen on a mirror, not on github.com/MathCancer/PhysiCell).
29. [S] B. P. Sommeijer, L. F. Shampine, J. G. Verwer. *RKC: An explicit solver for parabolic PDEs.* J. Comput. Appl. Math. 88, 1997. https://ir.cwi.nl/pub/1652/1652D.pdf
30. [S] J. G. Verwer, B. P. Sommeijer. *An implicit-explicit Runge–Kutta–Chebyshev scheme for diffusion–reaction equations.* SIAM J. Sci. Comput., 2004. https://core.ac.uk/download/301659187.pdf ; A. Abdulle, explicit stabilized RK survey, EPFL 2011.
31. [S] U. M. Ascher, S. J. Ruuth, R. J. Spiteri. *Implicit-explicit Runge–Kutta methods for time-dependent partial differential equations.* Appl. Numer. Math. 25:151–167, 1997, doi:10.1016/S0168-9274(97)00056-1.
32. [S] G. Strang, S. MacNamara. *Functions of difference matrices are Toeplitz plus Hankel.* SIAM Review 56, 2014. https://math.mit.edu/~gs/highdegree/TplusH.pdf (eigenvectors of the Neumann Laplacian are discrete cosines).
33. [S] *Non-periodic Fourier propagation algorithms for partial differential equations.* arXiv:2507.21757, 2025 (DCT/DST propagators, machine precision on the 1D heat equation).
