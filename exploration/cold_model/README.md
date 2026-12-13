# cold_model (idea 2: cold tumor to hot tumor)

Cold-tumor models built on the vroom fork (branch `cold-model`, worktree of PhysiCell_vroom_vroom). Design: phd/idea_research/3_cold_model.md.
Series is NEW: never mix with lot 6.

Step 1, phenotype EXCLUDED: tumor disc (R 100 um), fibroblast ring (110-170 um), 60 CD8 outside.
Fibroblast contact stops CD8 (rule), CD8 damage kills tumor (rule), `ring_drug` kills fibroblasts (rule).

    make -j8 classic                                  # once, in the fork root
    python exploration/cold_model/analyse.py --test   # phi unit test (2/3)
    python exploration/cold_model/run_seeds.py $PWD OUTROOT 5   # 3 arms x 5 seeds, one process per run

Files: make_config.py (XML + rules + layout from config/PhysiCell_settings.xml, constants in CONSTANTS, all "chosen"),
analyse.py (phi, radial median), run_seeds.py (gate 1/2), run_gate.sh (one run, quick look).
dt_diffusion 0.01 is the lot 6 value; dt_check (step 3, 493 cells, T = 15 min, 2D) passes it with the default scheme (error 0.325 %, the threshold by construction). Only cn_adi passes larger dt (0.05, error 0.221 %, speed x7.1 on the field step); default, exp_strang fail from 0.02 and need step 4 (paired seeds).

Ring thickness (measured, n = 5 seeds, T = 2880 min, CD8 inside r < 110 um, of 60):
ring 110-140 um leaked 11.6 +- 4.0; ring 110-170 um leaks 2.0 +- 1.9 (CD8 start at 200 um).
Untreated tumor grows to 264.6 +- 10.2 with phi 0.10; ring_drug clears it by t = 2160 (phi peak 0.78); no_ring clears it by t = 1080.
