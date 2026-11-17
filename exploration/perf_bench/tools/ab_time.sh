#!/bin/bash
# Interleaved A/B timing: N rounds over the binaries, saves disabled, pinned.
# usage: OMP=1 CPUS=2 ab_time.sh N CONFIG.xml BIN1 BIN2 ...
N=$1; CFG=$(readlink -f "$2"); shift 2
D=$(dirname "$0"); T=$(mktemp "${TMPDIR:-/tmp}/perfcfg.XXXX.xml")
sed 's#<enable>true</enable>#<enable>false</enable>#' "$CFG" > "$T"
for i in $(seq "$N"); do for b in "$@"; do
  echo "$b $("$D/run_classic.sh" "$b" "$T" "${TMPDIR:-/tmp}/perfbench_out" "${OMP:-1}" "${CPUS:-2}")"
done; done | python3 -c '
import sys,statistics as st,collections
d=collections.OrderedDict()
for l in sys.stdin:
    k,v=l.split(); d.setdefault(k,[]).append(float(v))
base=None
for k,v in d.items():
    m=st.median(v); base=base or m
    print(f"{k:<50} median {m:7.3f} s  min {min(v):7.3f}  n={len(v)}  vs first {base/m:5.3f}x")'
rm -f "$T"
