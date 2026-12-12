#!/bin/bash
# Build dt_check_harness from the current sources of this repository, with the Makefile's flags
# (BioFVM at -O3, PhysiCell core and modules at -O2). Output: $BUILD/dt_check_harness.
# usage: build.sh [BUILD_DIR]   (default exploration/output/dt_check/build)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BUILD="${1:-$REPO/exploration/output/dt_check/build}"
mkdir -p "$BUILD"
FLAGS="-march=native -fomit-frame-pointer -mfpmath=both -fopenmp -m64 -std=c++11"
cd "$BUILD"
pids=()
for f in vector mesh microenvironment solvers matlab utilities basic_agent MultiCellDS agent_container diffusion_spectral diffusion_cn_adi; do
  g++ $FLAGS -O3 -c "$REPO/BioFVM/BioFVM_$f.cpp" -o "BioFVM_$f.o" & pids+=($!)
done
g++ $FLAGS -O3 -x c++ -c "$REPO/BioFVM/BioFVM_diffusion_cuda.cu" -o BioFVM_diffusion_cuda.o & pids+=($!)
g++ $FLAGS -O3 -c "$REPO/BioFVM/pugixml.cpp" -o pugixml.o & pids+=($!)
for f in phenotype cell_container standard_models cell custom utilities constants basic_signaling signal_behavior rules; do
  g++ $FLAGS -O2 -c "$REPO/core/PhysiCell_$f.cpp" -o "PhysiCell_$f.o" & pids+=($!)
done
for f in SVG pathology MultiCellDS various_outputs pugixml settings geometry; do
  g++ $FLAGS -O2 -c "$REPO/modules/PhysiCell_$f.cpp" -o "PhysiCell_$f.o" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
g++ $FLAGS -O2 -o dt_check_harness "$HERE/dt_check_harness.cpp" ./*.o
echo "built $BUILD/dt_check_harness"
