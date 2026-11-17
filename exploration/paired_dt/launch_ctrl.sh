#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=/home/disc/a.bertin/Documents/Git/PhysiCell/.venv/bin/python
run_one() {
  dt=$1; seed=$2; tag=$3
  d=cruns/s${seed}_dt${dt}_${tag}; mkdir -p $d; cd $d
  PHYSIGYM_QUIET=1 OMP_NUM_THREADS=1 $PY ../../gym_driver.py out.npz $dt $seed 1500 > log.txt 2>&1
  rm -rf out config
}
export -f run_one; export PY
for seed in 1 2 3 4 5 6; do echo "0.01 $seed rep"; echo "0.0125 $seed a"; echo "0.02 $seed a"; done | xargs -P 18 -L 1 bash -c 'run_one $0 $1 $2'
echo ok > cruns/ALLDONE
