---
name: physicell-model-building
description: Build, validate and improve a PhysiCell model on the vroom fork (PhysiCell_vroom_vroom) - cell types, substrates, rules, layout, speed, calibration. Use whenever a new PhysiCell model or config is created or changed, e.g. the cold-tumor models of idea 2.
---

# Building a PhysiCell model on the vroom fork

Everything runs in the fork (`/home/disc/a.bertin/Documents/Git/PhysiCell_vroom_vroom`) or a git worktree of it
(`../PhysiCell_cold`, branch `cold-model`). Never touch the fork's main, the stations or lot 6.

## Loop

1. **Write the design question and the gates first** (what pattern must appear, what must differ between arms).
2. **Generate the config with a script**, never by hand: ElementTree from `config/PhysiCell_settings.xml` (see
   `exploration/cold_model/make_config.py`). Optional helpers: PhysiCell-Studio (GUI, `python studio/bin/studio.py -c X.xml -e project`,
   for looking at a model, not for batch), `physicell-settings` (`pip install physicell-settings`, python builder of the XML and rules CSV; API read from its README only, verify before use).
3. **Build**: `make -j8 classic` in the fork root; binary `./project SETTINGS.xml`.
4. **Run one short smoke run** (240 min), check the log: "Adding rule for X cells" must appear (rules load silently empty with a wrong path).
5. **Run the gates over seeds**: one single-thread process per run, each in its own cwd (output goes to `output/episode00000000` relative to cwd),
   `PHYSICELL_N_EPISODES=1`. Report mean ± sd, n.
6. **Speed**: measure wall time per run and cells; `exploration/dt_check` decides `dt_diffusion` (admissible dt, Richardson field test, paired seeds).
   Opt-in env vars: `BIOFVM_SOLVER=cn_adi`, `BIOFVM_CELL_STEP=exp_strang`. A speedup counts only if results are the same.
   Full acceleration workflow: skill `accelerate-physicell-model`.
7. **Calibrate or study hyperparameters** with UQ-PhysiCell (`pip install uq-physicell`, Python 3.10+): INI file with executable,
   XPaths of parameters, rules CSV parameters; samplers Sobol/LHS/OAT (Sobol needs N(2D+2) runs); QoIs are lambdas on pcdl DataFrames;
   multi-objective Bayesian optimisation or ABC-SMC for calibration. Constants without a source stay marked "chosen" until fitted.

## Facts measured in this repo (excluded-ring model)

- A ring of immobile fibroblasts does NOT block motile CD8 mechanically: with chemotaxis, Phi reached 1.0 within 360 min. A contact rule
  (`cd8, contact with fibroblast, decreases, migration speed, 0, 0.5, 4, 0`) made a ring that holds (CD8 median radius ~136-140 um).
- `attack_rates` only add `damage` to the target. Death needs a rule: `tumor, damage, increases, apoptosis, ...`.
- Rules CSV (v3): `cell type,signal,direction,behavior,saturation,half_max,hill,applies_to_dead`.
- Cell definitions keep one entry per cell type in many lists (adhesion affinities, attack/fusion/phagocytosis/transformation rates,
  secretion substrates, chemotactic sensitivities, asymmetric division); renaming types means rebuilding all of them.
- pcdl: `pcdl.TimeStep(f, settingxml=None, verbose=False)`; `cell_type` is an object column holding the integer ID; `dead` is bool;
  use `output0*.xml` (not `output*.xml`, which also matches `initial`, `final`).
- Speed measured: 326 cells, 2880 min in 4-9 s on one thread (2D, dx 10, dt_diffusion 0.01).
- The thesis model has 3 um^3 cell volumes. A 500 um domain needs real volumes (tumor 2494, T cell 478 um^3, chosen).

## Pitfalls

- Wrong cwd or rules path: zero rules, treated run equals untreated run. Always read the log line.
- Two runs in one cwd overwrite each other's `output/`.
- Never report a gate as passed from one seed. Never mix numbers across model series.
- Document every constant as sourced or "chosen" in the script's CONSTANTS and in the README.

## Reference models: grammar_samples

Repo: https://github.com/PhysiCell-Models/grammar_samples (sample models of the Cell Hypothesis Rules paper, preprint DOI 10.1101/2023.09.17.557982). Each model is a PhysiCell user project: `make load PROJ=<name> && make && ./project [config]`. Local clone: `/home/disc/a.bertin/Documents/Git/ref_models/grammar_samples/user_projects/<name>/` (outside every repo, read only). Verified 2026-12-13 in `tumor_immune_base` and `epi_caf_invasion`: the rules files, the XML ruleset block, the `cells.csv` header and the cell definitions. The `custom.cpp` files and the other models are not read.

| model | biology | copy it for |
|---|---|---|
| `tumor_immune_base` | macrophage polarization, CD8 cytotoxicity; `PhysiCell_settings.xml`, `cell_rules.csv` (11 lines), `cells.csv`, `custom_modules/custom.cpp` | CD8 plus macrophage rules (closest to the cold model) |
| `tumor_immune_extended` | M0/M1/M2 macrophages, naive T cells becoming CD8, exhausted T cells | T cell states |
| `epi_caf_invasion` | neoplastic cells, cancer-associated fibroblasts, ECM and inflammatory signal | the fibroblast barrier (only fibroblast model) |
| `pdac_therapy` | PD-L1 hi/lo tumor, CD8 subtypes, CD4, macrophages; GVAX, nivolumab, urelumab; `config/ic_cells/` | drug or therapy on immune cells |
| `tam_egf` | tumor and TAMs, EGF acting on growth, motility or both; `systemic_therapy` parameter | drug effect through a signal |
| `hypoxia` | oxygen-dependent growth, pressure feedback | oxygen rules |
| `neuro_dev` | cortical layering, asymmetric division | division and layout |

Rules CSV: no header, eight columns: cell type, signal, direction (increases or decreases), behavior, target value, half-max, Hill power, applies to dead cells (0 or 1). The column order matches the real files and the rules written by `exploration/cold_model/make_config.py`. The XML points to the file with `<cell_rules><rulesets><ruleset protocol="CBHG" version="3.0" format="csv" enabled="true"><filename>cell_rules.csv</filename>`. Initial cells: `<cell_positions type="csv" enabled="true">` with `cells.csv`, header `x,y,z,type,volume,cycle entry,custom:GFP,custom:sample`. `tumor_immune_base` defines tumor, macrophage and CD8 T cell; `epi_caf_invasion` defines six types including fibroblast. Examples:
- `tumor,oxygen,increases,cycle entry,7.2e-03,21.5,4,0`
- `tumor,damage,increases,apoptosis,0.023,45,16,0`
- `CD8 T cell,pro-inflammatory factor,increases,attack tumor,1.0,0.5,8,0`
- `macrophage,oxygen,decreases,anti-inflammatory factor secretion,0,12,16,0`

Signals: oxygen, pressure, damage, dead, debris, contact with dead cell, contact with `<type>`, time, ecm, pro- and anti-inflammatory factor, IFN-gamma, IL-4, IL-10, EGF. Behaviors: cycle entry, necrosis, apoptosis, debris secretion, migration speed, migration persistence time, cell-cell adhesion, attack `<type>`, secretions, phagocytose apoptotic or necrotic cell, transform to `<type>`, asymmetric division to `<type>`.

A T cell that attacks needs a `damage` to `apoptosis` rule on the target, as in `tumor_immune_base`. The same rule was needed in the cold model.

Model of the RL layer: skill `physigym-rl`.
