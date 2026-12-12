#!/bin/bash
# Build the "new vroom" trees for the re-benchmark of 12 Dec 2026 (RNG change, opt-in skip/voxel).
# The original (1.14.2) trees and the old vroom trees of the manuscript are reused unchanged:
#   ~/Documents/Git/vroom_bench_{orig,enh}   (bench_ladder.py, our model)
#   ~/Documents/Git/bench_projects/{orig,enh} (bench_projects.py, 17 sample projects)
# New trees: ~/Documents/Git/vroom_bench_enh2 and ~/Documents/Git/bench_projects2/{orig->../bench_projects/orig, enh}
set -e
G=$HOME/Documents/Git; V=$G/PhysiCell_vroom_vroom; U=$G/bench_projects/orig/_tree; PY=$G/PhysiCell/.venv/bin/python
O=$G/vroom_bench_enh2; mkdir -p "$O"
rsync -a --delete --exclude .git --exclude data --exclude output --exclude exploration --exclude reports \
      --exclude build_ext_lib --exclude '*.o' "$V/" "$O/"
(cd "$O/custom_modules/extending" && rm -rf build && "$PY" setup.py build_ext --build-lib "$O/build_ext_lib" > "$O/build_ext.log" 2>&1)
echo "ok ladder tree -> $O"
mkdir -p $G/bench_projects2; ln -sfn $G/bench_projects/orig $G/bench_projects2/orig
bash $G/phd/figures/bench_projects_build.sh "$U" "$V" $G/bench_projects2
