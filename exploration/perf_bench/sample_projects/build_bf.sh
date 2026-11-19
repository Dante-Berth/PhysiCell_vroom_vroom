#!/bin/bash
# usage: build_bf.sh PROJ  -> run/biofvm/PROJ : upstream core+modules, fork BioFVM/, upstream flags (-O3 everywhere)
set -e
cd "$(dirname "$0")"; P=$1; SP=base/sample_projects/$P; T=biofvm
SRC=$T; [ -d run/$T/template ] && [ $P != template ] && SRC=run/$T/template
rm -rf run/$T/$P; mkdir -p run/$T/$P; cp -a $SRC/. run/$T/$P/
rm -f run/$T/$P/custom*.o run/$T/$P/cancer_immune_3D.o run/$T/$P/PROG
cd run/$T/$P
cp "$(ls ../../../$SP/main*.cpp | head -1)" main.cpp
cp ../../../$SP/custom_modules/* custom_modules/ 2>/dev/null || true
cp -r ../../../$SP/config/* config/
cust=$(grep -E '^PhysiCell_custom_module_OBJECTS' ../../../$SP/Makefile | sed 's/.*:= *//')
prog=$(grep -E '^PROGRAM_NAME' ../../../$SP/Makefile | sed 's/.*:= *//' | tr -d ' ')
FL="-march=native -O3 -fomit-frame-pointer -fopenmp -m64 -std=c++11"
MK="-f Makefile"
ALLO=""
if [ $P = cancer_immune ]; then
  printf 'cancer_immune_3D.o: ./custom_modules/cancer_immune_3D.cpp\n\t$(COMPILE_COMMAND) -c ./custom_modules/cancer_immune_3D.cpp\n' > extra.mk; MK="$MK -f extra.mk"
fi
if [ $P = physimess ]; then
  for f in PhysiMeSS PhysiMeSS_agent PhysiMeSS_fibre PhysiMeSS_cell; do printf "$f.o: ./addons/PhysiMeSS/$f.cpp\n\t\$(COMPILE_COMMAND) -c ./addons/PhysiMeSS/$f.cpp\n"; done > extra.mk
  sed 's/^ALL_OBJECTS := \(.*\)$/ALL_OBJECTS := \1 PhysiMeSS.o PhysiMeSS_agent.o PhysiMeSS_fibre.o PhysiMeSS_cell.o/' Makefile > Makefile.pm; MK="-f Makefile.pm -f extra.mk"
fi
make -j8 $MK classic PROGRAM_NAME=$prog "PhysiCell_custom_module_OBJECTS=$cust" "CFLAGS=$FL" "SAFE_COMPILE_COMMAND=g++ $FL" > build.log 2>&1
echo "$prog" > PROG
