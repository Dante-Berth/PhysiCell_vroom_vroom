#!/bin/bash
# usage: run_gate.sh WORKTREE OUTROOT name...   builds nothing; runs ./project once per config, copies the episode folder, prints analysis
W=$1; O=$2; shift 2; export PHYSICELL_N_EPISODES=1 OMP_NUM_THREADS=1
for n in "$@"; do
  rm -rf $W/output/episode00000000 $O/$n; ( cd $W && /usr/bin/time -f "$n wall %e s" ./project config/cold/$n.xml >/dev/null ) ; cp -r $W/output/episode00000000 $O/$n
  echo "== $n"; python3 "$(dirname $0)/analyse.py" $O/$n 2>&1 | grep -v Warning | awk 'NR==1||NR%3==2'
done
