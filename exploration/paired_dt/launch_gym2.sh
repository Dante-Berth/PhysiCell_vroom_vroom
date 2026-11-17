#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=/home/disc/a.bertin/Documents/Git/PhysiCell/.venv/bin/python
run_one() {
  dt=$1; seed=$2
  d=gruns2/s${seed}_dt${dt}; mkdir -p $d; cd $d
  PHYSIGYM_QUIET=1 OMP_NUM_THREADS=1 $PY ../../gym_driver.py out.npz $dt $seed 7200 > log.txt 2>&1
  rm -rf out config
}
export -f run_one; export PY
# long (dt 0.01) jobs first so they do not trail at the end
for seed in $(seq 101 200); do echo "0.01 $seed"; done > jobs.txt
for seed in $(seq 101 200); do echo "0.025 $seed"; done >> jobs.txt
cat jobs.txt | xargs -P 18 -L 1 bash -c 'run_one $0 $1'
echo ok > gruns2/ALLDONE
