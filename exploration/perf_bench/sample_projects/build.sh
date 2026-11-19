#!/bin/bash
# usage: build.sh TREE PROJ   (TREE = base|ours)
set -e
cd "$(dirname "$0")"; T=$1; P=$2; SP=base/sample_projects/$P
mkdir -p run/$T
SRC=$T; [ -d run/$T/template ] && [ $P != template ] && SRC=run/$T/template; rm -rf run/$T/$P; mkdir -p run/$T/$P; cp -a $SRC/. run/$T/$P/; rm -f run/$T/$P/custom*.o run/$T/$P/cancer_immune_3D.o run/$T/$P/PROG
cd run/$T/$P
main=$(ls ../../../$SP/main*.cpp | head -1)
cp "$main" main.cpp
cp ../../../$SP/custom_modules/* custom_modules/ 2>/dev/null || true
cp -r ../../../$SP/config/* config/
cust=$(grep -E '^PhysiCell_custom_module_OBJECTS' ../../../$SP/Makefile | sed 's/.*:= *//')
prog=$(grep -E '^PROGRAM_NAME' ../../../$SP/Makefile | sed 's/.*:= *//' | tr -d ' ')
if [ $T = base ]; then
  cp ../../../$SP/Makefile Makefile
  make -j8 PROGRAM_NAME=$prog > build.log 2>&1
else
  make -j8 classic PROGRAM_NAME=$prog "PhysiCell_custom_module_OBJECTS=$cust" > build.log 2>&1
fi
echo "$prog" > PROG
