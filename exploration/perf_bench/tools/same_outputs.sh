#!/bin/bash
# Byte-compare every .mat and graph .txt of two run_classic.sh output dirs.
# usage: same_outputs.sh REF_OUTDIR NEW_OUTDIR
n=0; bad=0
for f in "$1"/episode00000000/*.mat "$1"/episode00000000/*graph.txt; do
  b=$(basename "$f"); n=$((n+1))
  cmp -s "$f" "$2/episode00000000/$b" || { bad=$((bad+1)); echo "DIFF $b"; }
done
echo "$((n-bad))/$n files identical"; [ $bad -eq 0 ]
