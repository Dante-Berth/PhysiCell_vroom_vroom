#####
# title: PhyiCell/Makefile
#
# language: make
# date: 2015-2024
# license: BSD-3-Clause
# author: Paul Macklin
# modification: Elmar Bucher, Alexandre Bertin
# original source code: https://github.com/MathCancer/PhysiCell
# modified source code: https://github.com/elmbeech/physicellembedding
#####


VERSION := $(shell grep . VERSION.txt | cut -f1 -d:)
PROGRAM_NAME := project

CC := g++
ifdef PHYSICELL_CPP
	CC := $(PHYSICELL_CPP)
endif

ifndef STATIC_OPENMP
	STATIC_OPENMP = -fopenmp
endif

ARCH := native

CFLAGS := -march=$(ARCH) -O3 -fomit-frame-pointer -mfpmath=both -fopenmp -m64 -std=c++11

ifeq ($(OS),Windows_NT)
	UNAME_S := Windows_NT
else
	UNAME_S := $(shell uname -s)
	ifeq ($(UNAME_S),Darwin)
		UNAME_P := $(shell uname -p)
		var := $(shell which $(CC) | xargs file)
		ifeq ($(lastword $(var)),arm64)
			CFLAGS := -march=$(ARCH) -O3 -fomit-frame-pointer -fopenmp -m64 -std=c++11
		endif
	endif
endif


# compile the project

all: main.cpp
	pip3 install --force-reinstall custom_modules/extending
	pip3 install --force-reinstall --no-deps --editable custom_modules/physigym

	make python-instruction

python-instruction:
	@echo ''
	@echo 'open a Python shell and try:'
	@echo ''
	@echo 'import gymnasium'
	@echo 'import physigym'
	@echo ''
	@echo 'gymnasium.envs.pprint_registry()'
	@echo ''
	@echo 'env = gymnasium.make("physigym/ModelPhysiCellEnv")'
	@echo ''
	@echo 'help(physigym.envs.ModelPhysiCellEnv)'
	@echo ''
	@echo 'env.reset()'
	@echo 'env.step(action={})'
	@echo 'env.close()'
	@echo ''
	@echo 'exit()'
	@echo ''

install-requirement:
	pip3 install --force-reinstall --editable custom_modules/physigym


### BEGIN make classic related compiler infromation
### ACHTUNG: for physicell embedding python_with_physicell this content was ported to custom_modules/extending/setup.py!

CFLAGS_LINK := $(shell echo $(CFLAGS) | sed -e "s/-fopenmp//g")
COMPILE_COMMAND := $(CC) $(CFLAGS) $(EXTRA_FLAGS)
# PhysiCell core/modules miscompile under -O3 -march=native; use -O2 for them
SAFE_COMPILE_COMMAND := $(CC) $(filter-out -O3,$(CFLAGS)) -O2 $(EXTRA_FLAGS)
# WARNING: no automatic header dependency tracking. If you modify BioFVM_microenvironment.h,
# run "rm -f *.o && make classic" to force full rebuild (stale .o causes struct layout mismatch crash).
LINK_COMMAND := $(CC) $(CFLAGS_LINK) $(EXTRA_FLAGS)

BioFVM_OBJECTS := BioFVM_vector.o BioFVM_mesh.o BioFVM_microenvironment.o \
BioFVM_solvers.o BioFVM_matlab.o BioFVM_utilities.o BioFVM_basic_agent.o \
BioFVM_MultiCellDS.o BioFVM_agent_container.o BioFVM_diffusion_cuda.o BioFVM_diffusion_spectral.o BioFVM_diffusion_cn_adi.o

PhysiCell_core_OBJECTS := PhysiCell_phenotype.o PhysiCell_cell_container.o \
PhysiCell_standard_models.o PhysiCell_cell.o PhysiCell_custom.o \
PhysiCell_utilities.o PhysiCell_constants.o PhysiCell_basic_signaling.o \
PhysiCell_signal_behavior.o PhysiCell_rules.o

PhysiCell_module_OBJECTS := PhysiCell_SVG.o PhysiCell_pathology.o \
PhysiCell_MultiCellDS.o PhysiCell_various_outputs.o PhysiCell_pugixml.o \
PhysiCell_settings.o PhysiCell_geometry.o

PhysiCell_custom_module_OBJECTS := custom.o

pugixml_OBJECTS := pugixml.o

PhysiCell_OBJECTS := $(BioFVM_OBJECTS) $(pugixml_OBJECTS) $(PhysiCell_core_OBJECTS) $(PhysiCell_module_OBJECTS)

ALL_OBJECTS := $(PhysiCell_OBJECTS) $(PhysiCell_custom_module_OBJECTS)

# compile the classic project
classic: main.cpp $(ALL_OBJECTS)
	$(COMPILE_COMMAND) -o $(PROGRAM_NAME) $(ALL_OBJECTS) main.cpp
	make name

static: main.cpp $(ALL_OBJECTS) $(MaBoSS)
	$(LINK_COMMAND) $(INC) -o $(PROGRAM_NAME) $(ALL_OBJECTS) main.cpp $(LIB) -static-libgcc -static-libstdc++ $(STATIC_OPENMP)

# ── CUDA GPU-resident diffusion solver (dual-backend) ───────────────────────
# The solver source BioFVM/BioFVM_diffusion_cuda.cu compiles two ways:
#   make test-cuda      CPU fallback, no GPU/toolkit needed; runs correctness test
#   make test-cuda-gpu  CUDA build via nvcc (requires nvcc on PATH)
# Both run a standalone test that checks the backend against a reference solver.
NVCC ?= nvcc
NVCC_FLAGS ?= -O3 -std=c++14

test-cuda:
	g++ -O3 -fopenmp -std=c++11 -x c++ \
		BioFVM/BioFVM_diffusion_cuda.cu BioFVM/tests/test_diffusion_cuda.cpp \
		-o BioFVM/tests/test_diffusion_cuda
	./BioFVM/tests/test_diffusion_cuda

test-cuda-gpu:
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -x cu -c \
		BioFVM/BioFVM_diffusion_cuda.cu -o BioFVM/BioFVM_diffusion_cuda.o
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA \
		BioFVM/BioFVM_diffusion_cuda.o BioFVM/tests/test_diffusion_cuda.cpp \
		-o BioFVM/tests/test_diffusion_cuda
	./BioFVM/tests/test_diffusion_cuda

# End-to-end integration test: GPU solver vs CPU solver through the live engine.
# Reuses the BioFVM objects built by `make classic`/`make`.
INTEG_BIOFVM_OBJS := BioFVM_vector.o BioFVM_mesh.o BioFVM_microenvironment.o \
	BioFVM_solvers.o BioFVM_matlab.o BioFVM_utilities.o BioFVM_basic_agent.o \
	BioFVM_MultiCellDS.o BioFVM_agent_container.o BioFVM_diffusion_cuda.o BioFVM_diffusion_spectral.o BioFVM_diffusion_cn_adi.o pugixml.o

test-cuda-integration: $(INTEG_BIOFVM_OBJS)
	$(COMPILE_COMMAND) -I. BioFVM/tests/test_diffusion_cuda_integration.cpp \
		$(INTEG_BIOFVM_OBJS) -o BioFVM/tests/test_diffusion_cuda_integration
	./BioFVM/tests/test_diffusion_cuda_integration

# Lazy gradients: values equal the field at compute_all_gradient_vectors(), under 8 threads.
test-gradients: $(INTEG_BIOFVM_OBJS)
	$(COMPILE_COMMAND) -I. BioFVM/tests/test_gradients.cpp \
		$(INTEG_BIOFVM_OBJS) -o BioFVM/tests/test_gradients
	./BioFVM/tests/test_gradients

# Spectral (exact DCT) diffusion step vs BioFVM LOD_2D through the real engine path.
test-spectral: $(INTEG_BIOFVM_OBJS)
	$(COMPILE_COMMAND) -I. BioFVM/tests/test_spectral_vs_lod.cpp \
		$(INTEG_BIOFVM_OBJS) -o BioFVM/tests/test_spectral_vs_lod
	./BioFVM/tests/test_spectral_vs_lod

# Benchmark: CPU two-call vs GPU-resident combined step (CPU fallback today, GPU later).
bench-cuda: $(INTEG_BIOFVM_OBJS)
	$(COMPILE_COMMAND) -I. BioFVM/tests/bench_diffusion_cuda.cpp \
		$(INTEG_BIOFVM_OBJS) -o BioFVM/tests/bench_diffusion_cuda
	./BioFVM/tests/bench_diffusion_cuda

# Real-GPU benchmark: same bench as bench-cuda, but the diffusion solver object is
# rebuilt with nvcc + BioFVM_USE_CUDA so the CUDA kernels actually run on the device.
# Only BioFVM_diffusion_cuda.cu contains CUDA-guarded code; the other BioFVM objects
# are ABI-compatible (nvcc uses the host g++/libstdc++), so we reuse the g++ ones and
# relink with nvcc to pull in the CUDA runtime. The .cu object is rebuilt every time to
# avoid linking a stale CPU-fallback build of it (no header deps in this Makefile).
BENCH_GPU_OBJS := BioFVM_vector.o BioFVM_mesh.o BioFVM_microenvironment.o \
	BioFVM_solvers.o BioFVM_matlab.o BioFVM_utilities.o BioFVM_basic_agent.o \
	BioFVM_MultiCellDS.o BioFVM_agent_container.o BioFVM_diffusion_spectral.o BioFVM_diffusion_cn_adi.o pugixml.o

bench-cuda-gpu: $(BENCH_GPU_OBJS)
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -x cu -c \
		BioFVM/BioFVM_diffusion_cuda.cu -o BioFVM/BioFVM_diffusion_cuda_gpu.o
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -Xcompiler -fopenmp -I. \
		BioFVM/tests/bench_diffusion_cuda.cpp $(BENCH_GPU_OBJS) \
		BioFVM/BioFVM_diffusion_cuda_gpu.o \
		-o BioFVM/tests/bench_diffusion_cuda_gpu
	./BioFVM/tests/bench_diffusion_cuda_gpu

# ── 3-way diffusion-loop micro-benchmark ────────────────────────────────────
# Times JUST the diffusion+secretion loop (no PhysiCell engine, no I/O) on an
# identical problem across three solvers, so the numbers are directly comparable:
#   bench3-ref  : pristine reference tree ("BioFVM copy"/)        [orig_*.o]
#   bench3-cpu  : CPU-optimized tree (BioFVM/, SoA+OpenMP)        [BioFVM_*.o]
#   bench3-gpu  : GPU-resident hybrid (BioFVM/ .cu built w/ nvcc) [+CUDA runtime]
#   bench3      : runs all three back to back
# Source: benchmark_biofvm.cpp (uses only the common BioFVM API). Args forwarded
# via ARGS, e.g.  make bench3 ARGS="160 160 80 20000 100".
ARGS ?=

BENCH3_REF_OBJS := orig_BioFVM_vector.o orig_BioFVM_mesh.o orig_BioFVM_microenvironment.o \
	orig_BioFVM_solvers.o orig_BioFVM_matlab.o orig_BioFVM_utilities.o \
	orig_BioFVM_basic_agent.o orig_BioFVM_MultiCellDS.o orig_BioFVM_agent_container.o \
	orig_pugixml.o

bench3-ref: $(BENCH3_REF_OBJS)
	$(COMPILE_COMMAND) -I'BioFVM copy' -DBENCH_LABEL='"reference (BioFVM copy)"' \
		benchmark_biofvm.cpp $(BENCH3_REF_OBJS) -o bench3_ref
	./bench3_ref $(ARGS)

bench3-cpu: $(INTEG_BIOFVM_OBJS)
	$(COMPILE_COMMAND) -IBioFVM -DBENCH_LABEL='"CPU-opt (BioFVM)"' \
		benchmark_biofvm.cpp $(INTEG_BIOFVM_OBJS) -o bench3_cpu
	./bench3_cpu $(ARGS)

bench3-gpu: $(BENCH_GPU_OBJS)
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -x cu -c \
		BioFVM/BioFVM_diffusion_cuda.cu -o BioFVM/BioFVM_diffusion_cuda_gpu.o
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -D BENCH_HAVE_GPU -Xcompiler -fopenmp -IBioFVM \
		benchmark_biofvm.cpp $(BENCH_GPU_OBJS) BioFVM/BioFVM_diffusion_cuda_gpu.o \
		-o bench3_gpu
	./bench3_gpu $(ARGS)

bench3: bench3-ref bench3-cpu bench3-gpu
	@echo "(see the three [backend] blocks above; same args, same problem)"

# Size-based GPU auto-selection test. CPU build: must NEVER pick GPU. GPU build:
# picks GPU only at/above the voxel threshold.
test-gpu-autoselect: $(INTEG_BIOFVM_OBJS)
	$(COMPILE_COMMAND) -I. BioFVM/tests/test_gpu_autoselect.cpp \
		$(INTEG_BIOFVM_OBJS) -o BioFVM/tests/test_gpu_autoselect
	./BioFVM/tests/test_gpu_autoselect

test-gpu-autoselect-gpu: $(BENCH_GPU_OBJS)
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -x cu -c \
		BioFVM/BioFVM_diffusion_cuda.cu -o BioFVM/BioFVM_diffusion_cuda_gpu.o
	$(NVCC) $(NVCC_FLAGS) -D BioFVM_USE_CUDA -Xcompiler -fopenmp -I. \
		BioFVM/tests/test_gpu_autoselect.cpp $(BENCH_GPU_OBJS) \
		BioFVM/BioFVM_diffusion_cuda_gpu.o -o BioFVM/tests/test_gpu_autoselect
	./BioFVM/tests/test_gpu_autoselect

# ── benchmark targets: compare optimized BioFVM/ vs original "BioFVM copy"/ ──

BIOFVM_ORIG_DIR := BioFVM copy

# Baseline uses current microenvironment (same ABI), but original solvers/agent code
# compiled from BioFVM/*_baseline.cpp (copies of original logic, new header)
# BioFVM_diffusion_cuda.o is required even in the original-solver build because the
# shared (current) BioFVM_microenvironment.o references the GPU-resident hooks; the
# baseline simply never selects the GPU solver at runtime.
BIOFVM_BASELINE_OBJECTS := \
	BioFVM_vector.o BioFVM_mesh.o BioFVM_microenvironment.o \
	BioFVM_solvers_baseline.o BioFVM_matlab.o BioFVM_utilities.o \
	BioFVM_basic_agent_baseline.o BioFVM_MultiCellDS.o \
	BioFVM_agent_container.o BioFVM_diffusion_cuda.o BioFVM_diffusion_spectral.o BioFVM_diffusion_cn_adi.o

BENCH_OBJECTS_OPT  := $(BioFVM_OBJECTS) $(pugixml_OBJECTS) $(PhysiCell_core_OBJECTS) $(PhysiCell_module_OBJECTS) $(PhysiCell_custom_module_OBJECTS)
BENCH_OBJECTS_ORIG := $(BIOFVM_BASELINE_OBJECTS) $(pugixml_OBJECTS) $(PhysiCell_core_OBJECTS) $(PhysiCell_module_OBJECTS) $(PhysiCell_custom_module_OBJECTS)

# original BioFVM objects compiled from "BioFVM copy"/ at -O2 (safe level, for correct comparison)
# Include "BioFVM copy"/ first so orig objects see the original (unmodified) header layout
# Note: path with space passed via shell to avoid make word-splitting
SAFE_ORIG := $(CC) $(filter-out -O3,$(CFLAGS)) -O2 $(EXTRA_FLAGS) -I'BioFVM copy'

orig_BioFVM_vector.o:
	$(SAFE_ORIG) -c 'BioFVM copy/BioFVM_vector.cpp' -o orig_BioFVM_vector.o

orig_BioFVM_mesh.o:
	$(SAFE_ORIG) -c 'BioFVM copy/BioFVM_mesh.cpp' -o orig_BioFVM_mesh.o

orig_BioFVM_microenvironment.o:
	$(SAFE_ORIG) -c 'BioFVM copy/BioFVM_microenvironment.cpp' -o orig_BioFVM_microenvironment.o

orig_BioFVM_solvers.o:
	$(SAFE_ORIG) -c 'BioFVM copy/BioFVM_solvers.cpp' -o orig_BioFVM_solvers.o

orig_BioFVM_matlab.o:
	$(SAFE_ORIG) -c 'BioFVM copy/BioFVM_matlab.cpp' -o orig_BioFVM_matlab.o

orig_BioFVM_utilities.o:
	$(SAFE_ORIG) -c 'BioFVM copy/BioFVM_utilities.cpp' -o orig_BioFVM_utilities.o

orig_BioFVM_basic_agent.o:
	$(SAFE_ORIG) -c 'BioFVM copy/BioFVM_basic_agent.cpp' -o orig_BioFVM_basic_agent.o

orig_BioFVM_MultiCellDS.o:
	$(SAFE_ORIG) -c 'BioFVM copy/BioFVM_MultiCellDS.cpp' -o orig_BioFVM_MultiCellDS.o

orig_BioFVM_agent_container.o:
	$(SAFE_ORIG) -c 'BioFVM copy/BioFVM_agent_container.cpp' -o orig_BioFVM_agent_container.o

orig_pugixml.o:
	$(SAFE_ORIG) -c 'BioFVM copy/pugixml.cpp' -o orig_pugixml.o

# Baseline solver/agent objects: original algorithm, compiled against current header (same ABI)
BioFVM_solvers_baseline.o: ./BioFVM/BioFVM_solvers_baseline.cpp
	$(SAFE_COMPILE_COMMAND) -c ./BioFVM/BioFVM_solvers_baseline.cpp

BioFVM_basic_agent_baseline.o: ./BioFVM/BioFVM_basic_agent_baseline.cpp
	$(SAFE_COMPILE_COMMAND) -c ./BioFVM/BioFVM_basic_agent_baseline.cpp

# build project_opt  (optimized BioFVM)
project_opt: main.cpp $(BENCH_OBJECTS_OPT)
	$(COMPILE_COMMAND) -o project_opt $(BENCH_OBJECTS_OPT) main.cpp
	@echo "Built: project_opt (optimized BioFVM)"

# build project_orig (original BioFVM)
project_orig: main.cpp $(BENCH_OBJECTS_ORIG)
	$(COMPILE_COMMAND) -o project_orig $(BENCH_OBJECTS_ORIG) main.cpp
	@echo "Built: project_orig (original BioFVM)"

# run benchmark: 1 episode (1440 min), compare wall times
# Uses config/PhysiCell_settings_benchmark.xml (max_time=1440)
benchmark: project_opt project_orig
	@echo ""
	@echo "=== BENCHMARK: original BioFVM ==="
	rm -rf ./output && mkdir -p ./output/episode00000000
	./project_orig config/PhysiCell_settings_benchmark.xml 2>&1 | tee /tmp/bench_orig.txt | grep -E "Total simulation|wall time"
	@echo ""
	@echo "=== BENCHMARK: optimized BioFVM ==="
	rm -rf ./output && mkdir -p ./output/episode00000000
	./project_opt  config/PhysiCell_settings_benchmark.xml 2>&1 | tee /tmp/bench_opt.txt  | grep -E "Total simulation|wall time"
	@echo ""
	@echo "=== SUMMARY ==="
	@echo "original :" $$(grep "wall time" /tmp/bench_orig.txt | tail -1)
	@echo "optimized:" $$(grep "wall time" /tmp/bench_opt.txt  | tail -1)
	@echo ""

# CORRECTNESS: run original vs optimized BioFVM on the same short config and
# numerically diff the microenvironment output. A valid acceleration must produce
# the same field (within tolerance). Uses config/PhysiCell_settings_verify.xml.
PYTHON ?= python3
verify: project_opt project_orig
	@echo ""
	@echo "=== VERIFY: original vs optimized BioFVM (correctness) ==="
	@echo "    (pinned to 1 thread: BioFVM's multi-cell-per-voxel secretion is"
	@echo "     #pragma omp parallel and order-dependent, so >1 thread makes the"
	@echo "     REFERENCE itself nondeterministic ~1e-3 run-to-run and the diff"
	@echo "     reports false ~0.99 swaps. Correctness must be checked single-threaded.)"
	rm -rf ./output ./output_orig ./output_opt
	mkdir -p ./output
	OMP_NUM_THREADS=1 ./project_orig config/PhysiCell_settings_verify.xml >/tmp/verify_orig.log 2>&1 || (cat /tmp/verify_orig.log; exit 1)
	cp -r ./output ./output_orig
	rm -rf ./output && mkdir -p ./output
	OMP_NUM_THREADS=1 ./project_opt  config/PhysiCell_settings_verify.xml >/tmp/verify_opt.log  2>&1 || (cat /tmp/verify_opt.log; exit 1)
	cp -r ./output ./output_opt
	$(PYTHON) BioFVM/tests/diff_microenvironment_mat.py ./output_orig ./output_opt --tol 1e-9

# ── PhysiCell mechanics A/B (optimized add_potentials vs frozen baseline) ───
# Both runs use the SAME binary `project`; the env var PHYSICELL_MECH_BASELINE=1
# selects the frozen original force kernel (Cell::add_potentials_baseline). The
# optimized kernel only adds a squared-distance early-out, so the cell trajectories
# must be bit-identical. Pinned to 1 thread (mechanics neighbor order is otherwise
# nondeterministic, like BioFVM secretion). Uses the short verify config.

# CORRECTNESS: diff BOTH cell state and microenvironment, baseline vs optimized.
verify-mech: classic
	@echo ""
	@echo "=== VERIFY-MECH: baseline vs optimized mechanics (correctness, 1 thread) ==="
	rm -rf ./output ./output_mech_base ./output_mech_opt
	mkdir -p ./output
	OMP_NUM_THREADS=1 PHYSICELL_MECH_BASELINE=1 ./project config/PhysiCell_settings_verify.xml >/tmp/verify_mech_base.log 2>&1 || (cat /tmp/verify_mech_base.log; exit 1)
	cp -r ./output ./output_mech_base
	rm -rf ./output && mkdir -p ./output
	OMP_NUM_THREADS=1 ./project config/PhysiCell_settings_verify.xml >/tmp/verify_mech_opt.log 2>&1 || (cat /tmp/verify_mech_opt.log; exit 1)
	cp -r ./output ./output_mech_opt
	@echo "--- cell state diff ---"
	$(PYTHON) BioFVM/tests/diff_cells_mat.py ./output_mech_base ./output_mech_opt --tol 1e-9
	@echo "--- microenvironment diff ---"
	$(PYTHON) BioFVM/tests/diff_microenvironment_mat.py ./output_mech_base ./output_mech_opt --tol 1e-9

# BENCHMARK: wall time baseline vs optimized mechanics on the benchmark config.
# Multi-threaded is fine here (timing only, not correctness).
bench-mech: classic
	@echo ""
	@echo "=== BENCH-MECH: baseline mechanics ==="
	rm -rf ./output && mkdir -p ./output/episode00000000
	PHYSICELL_MECH_BASELINE=1 ./project config/PhysiCell_settings_benchmark.xml 2>&1 | tee /tmp/bench_mech_base.txt | grep -E "Total simulation|wall time"
	@echo ""
	@echo "=== BENCH-MECH: optimized mechanics ==="
	rm -rf ./output && mkdir -p ./output/episode00000000
	./project config/PhysiCell_settings_benchmark.xml 2>&1 | tee /tmp/bench_mech_opt.txt | grep -E "Total simulation|wall time"
	@echo ""
	@echo "=== SUMMARY ==="
	@echo "baseline :" $$(grep "wall time" /tmp/bench_mech_base.txt | tail -1)
	@echo "optimized:" $$(grep "wall time" /tmp/bench_mech_opt.txt | tail -1)
	@echo ""

name:
	@echo ""
	@echo "Executable name is" $(PROGRAM_NAME)
	@echo ""

# PhysiCell core components (compiled at -O2: -O3 -march=native miscompiles these files)
PhysiCell_phenotype.o: ./core/PhysiCell_phenotype.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_phenotype.cpp

PhysiCell_digital_cell_line.o: ./core/PhysiCell_digital_cell_line.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_digital_cell_line.cpp

PhysiCell_cell.o: ./core/PhysiCell_cell.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_cell.cpp

PhysiCell_cell_container.o: ./core/PhysiCell_cell_container.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_cell_container.cpp

PhysiCell_standard_models.o: ./core/PhysiCell_standard_models.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_standard_models.cpp

PhysiCell_utilities.o: ./core/PhysiCell_utilities.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_utilities.cpp

PhysiCell_custom.o: ./core/PhysiCell_custom.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_custom.cpp

PhysiCell_constants.o: ./core/PhysiCell_constants.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_constants.cpp

PhysiCell_signal_behavior.o: ./core/PhysiCell_signal_behavior.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_signal_behavior.cpp

PhysiCell_rules.o: ./core/PhysiCell_rules.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_rules.cpp

# BioFVM core components (needed by PhysiCell)
BioFVM_vector.o: ./BioFVM/BioFVM_vector.cpp
	$(COMPILE_COMMAND) -c ./BioFVM/BioFVM_vector.cpp

BioFVM_agent_container.o: ./BioFVM/BioFVM_agent_container.cpp
	$(COMPILE_COMMAND) -c ./BioFVM/BioFVM_agent_container.cpp

BioFVM_mesh.o: ./BioFVM/BioFVM_mesh.cpp
	$(CC) $(filter-out -O3,$(CFLAGS)) -O2 $(EXTRA_FLAGS) -c ./BioFVM/BioFVM_mesh.cpp

# The LOD Thomas loops are latency-bound and sensitive to code alignment: depending on
# link order the same code ran 2.43 s or 2.68 s (600 sim-min, env0, 1 thread). Aligning
# loops/functions in the two hot objects pins it to the fast case.
HOT_ALIGN := -falign-loops=64 -falign-functions=64

BioFVM_microenvironment.o: ./BioFVM/BioFVM_microenvironment.cpp
	$(COMPILE_COMMAND) $(HOT_ALIGN) -c ./BioFVM/BioFVM_microenvironment.cpp

BioFVM_solvers.o: ./BioFVM/BioFVM_solvers.cpp
	$(COMPILE_COMMAND) $(HOT_ALIGN) -c ./BioFVM/BioFVM_solvers.cpp

# Dual-backend GPU solver. Default (classic) build compiles the .cu as plain C++
# via g++ (-x c++) so no CUDA toolkit is needed. A future `gpu` target compiles
# this same file with nvcc -D BioFVM_USE_CUDA to target a real device.
BioFVM_diffusion_spectral.o: ./BioFVM/BioFVM_diffusion_spectral.cpp ./BioFVM/BioFVM_diffusion_spectral.h
	$(COMPILE_COMMAND) -c ./BioFVM/BioFVM_diffusion_spectral.cpp

BioFVM_diffusion_cn_adi.o: ./BioFVM/BioFVM_diffusion_cn_adi.cpp ./BioFVM/BioFVM_diffusion_cn_adi.h
	$(COMPILE_COMMAND) -c ./BioFVM/BioFVM_diffusion_cn_adi.cpp

BioFVM_diffusion_cuda.o: ./BioFVM/BioFVM_diffusion_cuda.cu ./BioFVM/BioFVM_diffusion_cuda.h
	$(COMPILE_COMMAND) -x c++ -c ./BioFVM/BioFVM_diffusion_cuda.cu -o BioFVM_diffusion_cuda.o

BioFVM_utilities.o: ./BioFVM/BioFVM_utilities.cpp
	$(COMPILE_COMMAND) -c ./BioFVM/BioFVM_utilities.cpp

BioFVM_basic_agent.o: ./BioFVM/BioFVM_basic_agent.cpp
	$(COMPILE_COMMAND) -c ./BioFVM/BioFVM_basic_agent.cpp

BioFVM_matlab.o: ./BioFVM/BioFVM_matlab.cpp
	$(COMPILE_COMMAND) -c ./BioFVM/BioFVM_matlab.cpp

BioFVM_MultiCellDS.o: ./BioFVM/BioFVM_MultiCellDS.cpp
	$(COMPILE_COMMAND) -c ./BioFVM/BioFVM_MultiCellDS.cpp

pugixml.o: ./BioFVM/pugixml.cpp
	$(COMPILE_COMMAND) -c ./BioFVM/pugixml.cpp

# standard PhysiCell modules (compiled at -O2: -O3 -march=native miscompiles these files)
PhysiCell_SVG.o: ./modules/PhysiCell_SVG.cpp
	$(SAFE_COMPILE_COMMAND) -c ./modules/PhysiCell_SVG.cpp

PhysiCell_pathology.o: ./modules/PhysiCell_pathology.cpp
	$(SAFE_COMPILE_COMMAND) -c ./modules/PhysiCell_pathology.cpp

PhysiCell_MultiCellDS.o: ./modules/PhysiCell_MultiCellDS.cpp
	$(SAFE_COMPILE_COMMAND) -c ./modules/PhysiCell_MultiCellDS.cpp

PhysiCell_various_outputs.o: ./modules/PhysiCell_various_outputs.cpp
	$(SAFE_COMPILE_COMMAND) -c ./modules/PhysiCell_various_outputs.cpp

PhysiCell_pugixml.o: ./modules/PhysiCell_pugixml.cpp
	$(SAFE_COMPILE_COMMAND) -c ./modules/PhysiCell_pugixml.cpp

PhysiCell_settings.o: ./modules/PhysiCell_settings.cpp
	$(SAFE_COMPILE_COMMAND) -c ./modules/PhysiCell_settings.cpp

PhysiCell_basic_signaling.o: ./core/PhysiCell_basic_signaling.cpp
	$(SAFE_COMPILE_COMMAND) -c ./core/PhysiCell_basic_signaling.cpp

PhysiCell_geometry.o: ./modules/PhysiCell_geometry.cpp
	$(SAFE_COMPILE_COMMAND) -c ./modules/PhysiCell_geometry.cpp

# user-defined PhysiCell modules
custom.o: ./custom_modules/custom.cpp
	$(SAFE_COMPILE_COMMAND) -c ./custom_modules/custom.cpp

### ACHTUNG: for physicell embedding python_with_physicell this content was ported to custom_modules/extending/setup.py!
### END: make classic related compiler infromation



# sample projects

list-sample-projects:
	@echo "sample projects::"
	@cd ./sample_projects && ls -dt1 * | grep . | sed 's!Makefile-default!!'

list-sample-projects-intracellular:
	@echo "sample projects intracellular::"
	@cd ./sample_projects_intracellular && ls -dt1 * | grep . | sed 's!empty.txt!!'


# cleanup

reset:
	make clean
	rm -f *.cpp
	cp ./sample_projects/Makefile-default Makefile
	rm -fr ./custom_modules/*
	touch ./custom_modules/empty.txt
	touch ALL_CITATIONS.txt
	rm ALL_CITATIONS.txt
	rm -fr ./config/*
	cp ./sample_projects/template/config/PhysiCell_settings.xml ./config/PhysiCell_settings.xml

clean:
	pip3 uninstall -y extending
	pip3 uninstall -y physigym
	pip3 uninstall -y UNKNOWN
	rm -fr ./custom_modules/extending/build
	rm -fr ./custom_modules/extending/custom_modules
	rm -fr ./custom_modules/extending/extending.egg-info
	rm -fr ./custom_modules/extending/UNKNOWN.egg-info
	rm -f *.o
	rm -f $(PROGRAM_NAME)*

data-cleanup:
	rm -rf ./output
	mkdir ./output
	touch ./output/empty.txt


# archival

checkpoint:
	zip -r $$(date +%b_%d_%Y_%H%M).zip Makefile *.cpp *.h config/* custom_modules/*

zip:
	zip -r latest.zip Makefile* *.cpp *.h BioFVM/* config/* core/* custom_modules/* matlab/* modules/* sample_projects/*
	cp latest.zip $$(date +%b_%d_%Y_%H%M).zip
	cp latest.zip VERSION_$(VERSION).zip
	mv *.zip archives/

tar:
	tar --ignore-failed-read -czf latest.tar Makefile* *.cpp *.h BioFVM/* config/* core/* custom_modules/* matlab/* modules/* sample_projects/*
	cp latest.tar $$(date +%b_%d_%Y_%H%M).tar
	cp latest.tar VERSION_$(VERSION).tar
	mv *.tar archives/

unzip:
	cp ./archives/latest.zip .
	unzip latest.zip

untar:
	cp ./archives/latest.tar .
	tar -xzf latest.tar


# easier animation

FRAMERATE := 24
OUTPUT := output/episode00000000

jpeg:
	@magick identify -format "%h" $(OUTPUT)/initial.svg > __H.txt
	@magick identify -format "%w" $(OUTPUT)/initial.svg > __W.txt
	@expr 2 \* \( $$(grep . __H.txt) / 2 \) > __H1.txt
	@expr 2 \* \( $$(grep . __W.txt) / 2 \) > __W1.txt
	@echo "$$(grep . __W1.txt)!x$$(grep . __H1.txt)!" > __resize.txt
	@magick mogrify -format jpg -resize $$(grep . __resize.txt) $(OUTPUT)/s*.svg
	rm -f __H*.txt __W*.txt __resize.txt

gif:
	magick convert $(OUTPUT)/s*.svg $(OUTPUT)/out.gif

movie:
	ffmpeg -r $(FRAMERATE) -f image2 -i $(OUTPUT)/snapshot%08d.jpg -vcodec libx264 -pix_fmt yuv420p -strict -2 -tune animation -crf 15 -acodec none $(OUTPUT)/out.mp4


# upgrade rules

SOURCE := PhysiCell_upgrade.zip
get-upgrade:
	@echo $$(curl https://raw.githubusercontent.com/MathCancer/PhysiCell/master/VERSION.txt) > VER.txt
	@echo https://github.com/MathCancer/PhysiCell/releases/download/$$(grep . VER.txt)/PhysiCell_V.$$(grep . VER.txt).zip > DL_FILE.txt
	rm -f VER.txt
	$$(curl -L $$(grep . DL_FILE.txt) --output PhysiCell_upgrade.zip)
	rm -f DL_FILE.txt

PhysiCell_upgrade.zip:
	make get-upgrade

upgrade: $(SOURCE)
	unzip $(SOURCE) PhysiCell/VERSION.txt
	mv -f PhysiCell/VERSION.txt .
	unzip $(SOURCE) PhysiCell/core/*
	cp -r PhysiCell/core/* core
	unzip $(SOURCE) PhysiCell/modules/*
	cp -r PhysiCell/modules/* modules
	unzip $(SOURCE) PhysiCell/sample_projects/*
	cp -r PhysiCell/sample_projects/* sample_projects
	unzip $(SOURCE) PhysiCell/BioFVM/*
	cp -r PhysiCell/BioFVM/* BioFVM
	unzip $(SOURCE) PhysiCell/documentation/User_Guide.pdf
	mv -f PhysiCell/documentation/User_Guide.pdf documentation
	rm -f -r PhysiCell
	rm -f $(SOURCE)


# user projects

# use: make command PROJ=your_project_name
# bue 20240625: don't change default to keep up with PhysiCell standard.
PROJ := my_project

save:
	echo "Saving project as $(PROJ) ... "
	mkdir -p ./user_projects
	mkdir -p ./user_projects/$(PROJ)
	mkdir -p ./user_projects/$(PROJ)/custom_modules
	mkdir -p ./user_projects/$(PROJ)/config
	cp main.cpp ./user_projects/$(PROJ)
	cp Makefile ./user_projects/$(PROJ)
	cp VERSION.txt ./user_projects/$(PROJ)
	cp -r ./config/* ./user_projects/$(PROJ)/config
	rm -fr ./custom_modules/extending/build
	rm -fr ./custom_modules/extending/custom_modules
	rm -fr ./custom_modules/extending/extending.egg-info
	rm -fr ./custom_modules/extending/UNKNOWN.egg-info
	rm -fr ./custom_modules/physigym/physigym/__pycache__
	rm -fr ./custom_modules/physigym/physigym/envs/__pycache__
	cp -r ./custom_modules/* ./user_projects/$(PROJ)/custom_modules

load:
	echo "Loading project from $(PROJ) ... "
	cp ./user_projects/$(PROJ)/main.cpp .
	cp ./user_projects/$(PROJ)/Makefile .
	cp -r ./user_projects/$(PROJ)/config/* ./config/
	cp -r ./user_projects/$(PROJ)/custom_modules/* ./custom_modules/

pack:
	@echo " "
	@echo "Preparing project $(PROJ) for sharing ... "
	@echo " "
	cd ./user_projects && zip -r $(PROJ).zip $(PROJ)
	@echo " "
	@echo "Share ./user_projects/$(PROJ).zip ... "
	@echo "Other users can unzip $(PROJ).zip in their ./user_projects, compile, and run."
	@echo " "

unpack:
	@echo " "
	@echo "Preparing shared project $(PROJ).zip for use ... "
	@echo " "
	cd ./user_projects && unzip $(PROJ).zip
	@echo " "
	@echo "Load this project via make load PROJ=$(PROJ) ... "
	@echo " "

list-user-projects:
	@echo "user projects::"
	@cd ./user_projects && ls -dt1 * | grep . | sed 's!empty.txt!!'
