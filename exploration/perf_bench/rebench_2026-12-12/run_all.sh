#!/bin/bash
# Waits for the seed study to finish (machine free), then runs the re-benchmark of 12 Dec 2026.
G=$HOME/Documents/Git; H=$(dirname "$(realpath "$0")"); PY=$G/PhysiCell/.venv/bin/python
L=$G/phd/figures/bench_ladder.py
until grep -q ALLDONE $G/PhysiCell_vroom_vroom/exploration/output/accel_2026-12-12/launch.log; do sleep 30; done
sleep 20
cd $H
echo "== 1 ladder: manuscript vroom (A) vs new vroom (B), our model $(date)"
$PY $L --orig $G/vroom_bench_enh --enh $G/vroom_bench_enh2 --levels AB --repeats 3 --out $H/ladder_enh_vs_enh2.json
echo "== 2 ladder: original (A, E) vs new vroom (B, C), 12 envs $(date)"
$PY $L --orig $G/vroom_bench_orig --enh $G/vroom_bench_enh2 --levels ABCE --envs 12 --repeats 3 --out $H/ladder_orig_vs_enh2.json
echo "== 3 ladder: manuscript vroom (A) vs new vroom + opt-ins (B, C) $(date)"
PHYSICELL_SKIP_ZERO_DRAWS=1 PHYSICELL_MECH_VOXEL=5 \
$PY $L --orig $G/vroom_bench_enh --enh $G/vroom_bench_enh2 --levels ABC --envs 12 --repeats 3 --out $H/ladder_enh_vs_enh2_optin.json
echo "== 4 sample projects $(date)"
$PY $H/bench_projects3.py --threads 1 6 12 --repeats 3 --out $H/results_projects.json
echo "BENCHDONE $(date)"
