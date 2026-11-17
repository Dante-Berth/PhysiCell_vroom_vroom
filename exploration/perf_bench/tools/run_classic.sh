#!/bin/bash
# Run the classic `project` binary on one config in a scratch dir (never touches ./output).
# usage: run_classic.sh BIN CONFIG.xml OUTDIR [omp_threads] [cpu_list]
# Output files land in OUTDIR/episode00000000. Prints the main-loop wall time (s).
set -e
BIN=$(readlink -f "$1"); CFG=$(readlink -f "$2"); OUT=$3; OMP=${4:-1}; CPUS=${5:-2}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
W=$(mktemp -d "${TMPDIR:-/tmp}/perfbench.XXXX"); cd "$W"
ln -s "$REPO/config" config; ln -s "$REPO/data" data
sed "s#<omp_num_threads>[0-9]*</omp_num_threads>#<omp_num_threads>$OMP</omp_num_threads>#" "$CFG" > run.xml
PHYSICELL_N_EPISODES=1 OMP_NUM_THREADS=$OMP taskset -c "$CPUS" "$BIN" run.xml > log.txt 2>&1
grep "total wall time" log.txt | tail -1 | sed 's/.*and \([0-9.]*\) seconds.*/\1/'
mkdir -p "$OUT"; rm -rf "$OUT/episode00000000"; mv output/episode00000000 "$OUT/"; cd /; rm -rf "$W"
