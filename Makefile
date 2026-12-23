CC = gcc
# -MMD -MP makes the compiler emit a .d file per .o listing every header
# that .o depends on. The `-include $(DEP)` line at the bottom feeds those
# back to make, so editing a header automatically rebuilds everything that
# includes it. Without this, changing a struct in a header (e.g. adding a
# field to SimParams) leaves stale .o files linked against the OLD layout,
# which produces garbage values at runtime rather than a compile error.
CFLAGS = -Wall -Wextra -Wno-unknown-pragmas -O2 -Iinclude -MMD -MP
LDFLAGS = -lm

HEADERS = $(wildcard include/*.h)

TARGET = md_sim
VEL_DIST_TARGET = vel_dist
SRC = src/main.c src/mpi_layer.c src/particle.c src/init.c src/mode.c src/force_cpu.c src/integrate.c src/moments.c src/energy.c src/io_input.c src/io_output.c src/dump.c src/rundir.c src/hmoments.c src/ewald.c src/fmm_cpu.c src/fmm_lattice.c src/diag.c src/bfield.c src/posopt.c src/thermo.c src/entropy.c src/species_power.c src/kmodes.c
OBJ = $(SRC:.c=.o)
DEP = $(OBJ:.o=.d)

TEST_TARGET = tests/test_force_2particle
TEST_SRC = tests/test_force_2particle.c src/force_cpu.c src/particle.c

GAMMA_MODE_TEST_TARGET = tests/test_gamma_mode
GAMMA_MODE_TEST_SRC = tests/test_gamma_mode.c src/mode.c

FORTRAN_RT_TARGET = tests/test_fortran_roundtrip
FORTRAN_RT_SRC = tests/test_fortran_roundtrip.c src/dump.c src/io_output.c src/moments.c src/particle.c

RMAX_TEST_TARGET = tests/test_rmax_cutoff
RMAX_TEST_SRC = tests/test_rmax_cutoff.c src/force_cpu.c src/particle.c

MULTISPECIES_TEST_TARGET = tests/test_multispecies_init
# init.c can load Fortran dumps, so anything linking it also needs dump.c and
# what dump.c uses (io_output.c -> moments.c)
INIT_DEPS = src/init.c src/dump.c src/io_output.c src/moments.c

MULTISPECIES_TEST_SRC = tests/test_multispecies_init.c $(INIT_DEPS) src/particle.c

SCENARIO_SRC_COMMON = src/force_cpu.c src/particle.c src/integrate.c src/energy.c
RUTHERFORD_TARGET = tests/scenario_rutherford
ORBIT_TARGET       = tests/scenario_binary_orbit
RELAX_TARGET       = tests/scenario_two_species_relaxation

# ---- CUDA (optional) -------------------------------------------------
# The GPU targets are separate from `make all` so that the CPU build
# works unchanged on a machine without CUDA. Build them with `make gpu`.
NVCC = nvcc
# ARCH selects the GPU architecture, e.g. `make gpu ARCH=sm_89` (RTX 4090)
# or ARCH=sm_90 (H100 / GH200). Empty = nvcc's default (PTX, JIT-compiled
# by the driver on first launch).
ARCH ?=
# CUB (part of every CUDA toolkit; CUDA 13 keeps it in include/cccl, which nvcc
# adds itself). CCCL_INC only for an incomplete toolkit without it.
CCCL_INC ?=
NVCCFLAGS = -O3 -Iinclude -lineinfo $(if $(ARCH),-arch=$(ARCH)) $(if $(CCCL_INC),-I$(CCCL_INC))
GPU_TEST_TARGET = tests/compare_cpu_gpu
GPU_TRAJ_TARGET = tests/gpu_trajectory_test
GPU_SCALE_TARGET = tests/gpu_scaling
RELAX_CMP_TARGET = tests/relaxation_compare
GPU_SRC = src/gpu_ctx.cu src/gpu_multi.cu src/force_kernel.cu src/integrate_kernel.cu src/ewald_gpu.cu src/fmm_gpu.cu src/fmm_gpu_tables.c src/mpi_layer.c
GPU_EWALD_TEST_TARGET = tests/compare_ewald_gpu
GPU_TEST_DEPS = src/force_cpu.c src/particle.c src/fmm_lattice.c $(INIT_DEPS)
GPU_TRAJ_DEPS = $(GPU_TEST_DEPS) src/integrate.c src/energy.c

# The production GPU binary: the same C sources as md_sim plus the CUDA
# files, compiled in one nvcc invocation with MD_HAVE_CUDA defined so that
# main.c includes the GPU backend. One invocation also means it cannot
# suffer the stale-object struct mismatch the -MMD machinery guards against.
GPU_MAIN_TARGET = md_sim_gpu
GPU_MAIN_SRC = $(filter-out src/mpi_layer.c,$(SRC)) $(GPU_SRC)

# ---- MPI (md-sim-64, docs/MULTI_GPU.txt stage C) ----------------------
# md_sim_mpi:     the CPU binary with -DMD_HAVE_MPI (every rank computes all forces; tests of the layer)
# md_sim_gpu_mpi: the GPU binary with -DMD_HAVE_MPI; nvcc uses the MPI C++ wrapper as host compiler,
#                 or MPI_INC / MPI_LIB (e.g. make md_sim_gpu_mpi MPI_INC=$$MPICH_DIR/include MPI_LIB=$$MPICH_DIR/lib,
#                 Cray MPICH on a GH200 cluster); MPI_INC also builds md_sim_mpi with gcc
MPICC ?= mpicc
MPICXX ?= mpicxx
MPI_INC ?=
MPI_LIB ?=
MPI_TARGET = md_sim_mpi
GPU_MPI_TARGET = md_sim_gpu_mpi
MPI_CFLAGS = -Wall -Wextra -Wno-unknown-pragmas -O2 -Iinclude
GPU_MPI_HOST = $(if $(MPI_INC),-I$(MPI_INC),-ccbin $(MPICXX))
# MPI_GTL (md-sim-65): extra GPU-side MPI libraries for the CUDA-aware exchange, e.g. Cray MPICH
#   MPI_GTL="-L/opt/cray/pe/mpich/9.1.0/gtl/lib -Xlinker -rpath -Xlinker /opt/cray/pe/mpich/9.1.0/gtl/lib -lmpi_gtl_cuda"
MPI_GTL ?=
GPU_MPI_LINK = $(if $(MPI_INC),$(if $(MPI_LIB),-L$(MPI_LIB) -Xlinker -rpath -Xlinker $(MPI_LIB)) -lmpi)
CPU_MPI_LINK = $(GPU_MPI_LINK)

.PHONY: gpu-species-power-test gpu-rmin-attract-test gpu-entropy-test gpu-thermostat-test gpu-posopt-test gpu-yukawa-test mpi-test gpu-mpi-test gpu-multi-test gpu-multi-bench gpu-fmm-phases gpu-main-test-large gpu-scaling-fmm gpu-fmm-chain-test gpu-fmm-test fmm-test fmm-accuracy gpu-chain-test bench-precision emulate-mixed all clean test check-inputs compare-force-methods force-power-diag gpu-ewald-test scenario-rutherford scenario-orbit scenario-relaxation scenarios gpu gpu-test gpu-trajectory gpu-scaling relaxation-compare gpu-main-test

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# The test/scenario binaries compile all their sources in one command, so
# they can't suffer an internal struct mismatch -- but they still need to
# be rebuilt when a header changes, hence the $(HEADERS) prerequisite.
IMAGES_TEST_TARGET = tests/test_images
IMAGES_TEST_SRC = tests/test_images.c src/force_cpu.c src/energy.c src/ewald.c src/particle.c

EWALD_TEST_TARGET = tests/test_ewald
EWALD_TEST_SRC = tests/test_ewald.c src/ewald.c src/particle.c

HERMITE_TEST_TARGET = tests/test_hermite
HERMITE_TEST_SRC = tests/test_hermite.c src/hmoments.c src/particle.c

test: $(TARGET) $(TEST_TARGET) $(GAMMA_MODE_TEST_TARGET) $(RMAX_TEST_TARGET) $(MULTISPECIES_TEST_TARGET) $(FORTRAN_RT_TARGET) $(HERMITE_TEST_TARGET) $(VEL_DIST_TARGET) $(EWALD_TEST_TARGET) $(IMAGES_TEST_TARGET)
	$(MAKE) --no-print-directory tests/test_yukawa && ./tests/test_yukawa
	$(CC) $(CFLAGS) -o tests/test_rmin_attract tests/test_rmin_attract.c $(LDFLAGS) && ./tests/test_rmin_attract
	sh tests/test_rmin_attract_run.sh ./$(TARGET)
	sh tests/test_species_power_run.sh ./$(TARGET)
	$(CC) $(CFLAGS) -fopenmp -o tests/test_box_aspect tests/test_box_aspect.c src/fmm_cpu.c src/fmm_lattice.c src/ewald.c src/particle.c src/force_cpu.c src/energy.c $(LDFLAGS) && ./tests/test_box_aspect 10 2 3 8
	$(CC) $(CFLAGS) -o tests/test_kmodes tests/test_kmodes.c src/kmodes.c src/particle.c $(LDFLAGS) && d=$$(mktemp -d) && ./tests/test_kmodes $$d && rm -rf $$d
	sh tests/test_box_aspect_run.sh ./$(TARGET)
	python3 tests/test_tile_state.py
	python3 tests/test_perturb_state.py
	python3 tests/test_md_check_dt.py
	sh tests/test_energy_health_sign.sh ./$(TARGET)
	sh tests/test_yukawa_run.sh ./$(TARGET)
	sh tests/test_posopt.sh ./$(TARGET)
	sh tests/test_thermostat.sh ./$(TARGET)
	sh tests/test_modes_check.sh ./$(TARGET)
	$(MAKE) --no-print-directory tests/nhc_ness && ./tests/nhc_ness
	./$(TEST_TARGET)
	./$(EWALD_TEST_TARGET)
	./$(IMAGES_TEST_TARGET)
	./$(HERMITE_TEST_TARGET)
	$(MAKE) --no-print-directory tests/test_entropy && ./tests/test_entropy
	python3 tools/entropy/entropy_ti.py --selftest
	sh tests/test_entropy_run.sh ./$(TARGET)
	sh tests/test_vel_dist.sh
	./$(GAMMA_MODE_TEST_TARGET)
	./$(RMAX_TEST_TARGET)
	./$(MULTISPECIES_TEST_TARGET)
	@mkdir -p output
	./$(FORTRAN_RT_TARGET)
	sh tests/test_restart.sh
	sh tests/test_chain.sh
	OI=7 MI=11 STOP_OFFGRID=1 WL=0.3 sh tests/test_chain.sh
	sh tests/test_node_fail.sh
	sh tests/test_species_energy.sh
	sh tests/test_vacf.sh
	sh tests/test_units.sh
	bash tests/test_run_tools.sh
	bash tests/test_stress.sh
	sh tests/test_bfield.sh
	@mkdir -p output
	$(CC) $(CFLAGS) -o tests/test_input_strict tests/test_input_strict.c src/io_input.c src/mode.c $(LDFLAGS)
	./tests/test_input_strict $$(ls input/*.in input/flow_relax/*.in input/precision_check/*.in input/seeds/*.in 2>/dev/null | grep -v particles_example)
	$(CC) $(CFLAGS) -o tests/test_fmm_expansions tests/test_fmm_expansions.c $(LDFLAGS)
	./tests/test_fmm_expansions
	$(CC) $(CFLAGS) -fopenmp -o tests/test_fmm tests/test_fmm.c $(FMM_SRC) src/ewald.c src/particle.c $(LDFLAGS)
	./tests/test_fmm
	$(CC) $(CFLAGS) -o tests/emulate_fmm_gpu tests/emulate_fmm_gpu.c src/fmm_gpu_tables.c $(FMM_SRC) src/particle.c $(LDFLAGS)
	./tests/emulate_fmm_gpu
	sh tests/test_fmm_md.sh
	sh tests/test_energy_interval.sh ./$(TARGET) input/params_backend_check.in

$(IMAGES_TEST_TARGET): $(IMAGES_TEST_SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(IMAGES_TEST_SRC) $(LDFLAGS)

$(EWALD_TEST_TARGET): $(EWALD_TEST_SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(EWALD_TEST_SRC) $(LDFLAGS)

$(HERMITE_TEST_TARGET): $(HERMITE_TEST_SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(HERMITE_TEST_SRC) $(LDFLAGS)

$(FORTRAN_RT_TARGET): $(FORTRAN_RT_SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(FORTRAN_RT_SRC) $(LDFLAGS)

$(TEST_TARGET): $(TEST_SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(TEST_SRC) $(LDFLAGS)

$(GAMMA_MODE_TEST_TARGET): $(GAMMA_MODE_TEST_SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(GAMMA_MODE_TEST_SRC) $(LDFLAGS)

$(RMAX_TEST_TARGET): $(RMAX_TEST_SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(RMAX_TEST_SRC) $(LDFLAGS)

$(MULTISPECIES_TEST_TARGET): $(MULTISPECIES_TEST_SRC) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(MULTISPECIES_TEST_SRC) $(LDFLAGS)

scenario-rutherford: $(RUTHERFORD_TARGET)
	./$(RUTHERFORD_TARGET)

$(RUTHERFORD_TARGET): tests/scenario_rutherford.c $(SCENARIO_SRC_COMMON) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/scenario_rutherford.c $(SCENARIO_SRC_COMMON) $(LDFLAGS)

scenario-orbit: $(ORBIT_TARGET)
	./$(ORBIT_TARGET)

$(ORBIT_TARGET): tests/scenario_binary_orbit.c $(SCENARIO_SRC_COMMON) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/scenario_binary_orbit.c $(SCENARIO_SRC_COMMON) $(LDFLAGS)

scenario-relaxation: $(RELAX_TARGET)
	./$(RELAX_TARGET)

$(RELAX_TARGET): tests/scenario_two_species_relaxation.c $(SCENARIO_SRC_COMMON) $(INIT_DEPS) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/scenario_two_species_relaxation.c $(SCENARIO_SRC_COMMON) $(INIT_DEPS) $(LDFLAGS)

scenarios: scenario-rutherford scenario-orbit scenario-relaxation

gpu: $(GPU_MAIN_TARGET) tests/compare_fmm_gpu tests/compare_fmm_gpu_box tests/bench_scaling tests/bench_level $(GPU_TEST_TARGET) $(GPU_TRAJ_TARGET) $(GPU_SCALE_TARGET) $(RELAX_CMP_TARGET) $(GPU_EWALD_TEST_TARGET)

$(MPI_TARGET): $(SRC) $(HEADERS)
	$(if $(MPI_INC),$(CC) -I$(MPI_INC),$(MPICC)) $(MPI_CFLAGS) -DMD_HAVE_MPI -o $@ $(SRC) $(CPU_MPI_LINK) -lm

$(GPU_MPI_TARGET): $(GPU_MAIN_SRC) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $(GPU_MPI_HOST) -DMD_HAVE_CUDA -DMD_HAVE_MPI -o $@ $(GPU_MAIN_SRC) $(GPU_MPI_LINK) $(MPI_GTL) -lm

tests/bench_mpi_bw: tests/bench_mpi_bw.cu
	$(NVCC) $(NVCCFLAGS) $(GPU_MPI_HOST) -o $@ tests/bench_mpi_bw.cu $(GPU_MPI_LINK) $(MPI_GTL)

tests/test_yukawa: tests/test_yukawa.c src/ewald.c src/particle.c src/force_cpu.c src/energy.c $(HEADERS)
	$(CC) -Wall -Wextra -O2 -Iinclude -o $@ tests/test_yukawa.c src/ewald.c src/particle.c src/force_cpu.c src/energy.c $(LDFLAGS)

tests/test_mpi_exchange: tests/test_mpi_exchange.c src/mpi_layer.c include/mpi_layer.h
	$(if $(MPI_INC),$(CC) -I$(MPI_INC),$(MPICC)) $(MPI_CFLAGS) -DMD_HAVE_MPI -o $@ tests/test_mpi_exchange.c src/mpi_layer.c $(CPU_MPI_LINK)

mpi-test: $(TARGET) $(MPI_TARGET) tests/test_mpi_exchange
	sh tests/test_mpi.sh ./$(TARGET) ./$(MPI_TARGET)

gpu-mpi-test: $(GPU_MAIN_TARGET) $(GPU_MPI_TARGET)
	$(if $(G),G=$(G)) $(if $(NP),NP=$(NP)) sh tests/test_mpi_gpu.sh ./$(GPU_MAIN_TARGET) ./$(GPU_MPI_TARGET)

$(GPU_MAIN_TARGET): $(GPU_MAIN_SRC) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -DMD_HAVE_CUDA -o $@ $(GPU_MAIN_SRC) -lm

# Runs the same input through md_sim (cpu) and md_sim_gpu (gpu) and compares
# the two CSVs column by column. See tests/compare_backends.sh.
gpu-main-test: $(TARGET) $(GPU_MAIN_TARGET)
	sh tests/compare_backends.sh
	sh tests/compare_backends.sh input/params_backend_check_ewald.in
	sh tests/compare_backends.sh input/params_backend_check_fmm.in
	sh tests/compare_backends.sh input/params_backend_check_diag.in
	sh tests/test_units.sh ./$(GPU_MAIN_TARGET)

# chained GPU run (wall_limit -> restart.in -> continue_run) == straight GPU run
gpu-chain-test: $(GPU_MAIN_TARGET) $(TARGET)
	STOP_EVERY=37 sh tests/test_chain.sh ./$(GPU_MAIN_TARGET)
	OI=7 MI=11 STOP_OFFGRID=1 STOP_EVERY=37 sh tests/test_chain.sh ./$(GPU_MAIN_TARGET)
	NSTEPS=4000 CKPT=0.2 KILL_AFTER=0.6 sh tests/test_node_fail.sh ./$(GPU_MAIN_TARGET)
	sh tests/test_species_energy.sh ./$(GPU_MAIN_TARGET) input/params_backend_check_ewald.in
	sh tests/test_species_energy.sh ./$(GPU_MAIN_TARGET) input/params_backend_check_fmm_mixed.in
	STOP_EVERY=41 CKPT=0.2 KILL_AFTER=0.4 sh tests/test_vacf.sh ./$(GPU_MAIN_TARGET)
	BACKEND=gpu bash tests/test_stress.sh ./$(GPU_MAIN_TARGET)
	sh tests/test_bfield.sh ./$(GPU_MAIN_TARGET)

gpu-test: $(GPU_TEST_TARGET)
	./$(GPU_TEST_TARGET)

gpu-trajectory: $(GPU_TRAJ_TARGET)
	./$(GPU_TRAJ_TARGET)

$(GPU_TRAJ_TARGET): tests/gpu_trajectory_test.cu $(GPU_SRC) $(GPU_TRAJ_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/gpu_trajectory_test.cu $(GPU_SRC) $(GPU_TRAJ_DEPS) -lm

# md-sim-55: one run over several GPUs (stage A, replicated all-pairs; docs/MULTI_GPU.txt). Needs 2+ GPUs.
#   make gpu-multi-test ARCH=sm_89 [G=2]                 gpu_count=G == gpu_count=1 exactly (md_sim_gpu runs)
#   make gpu-multi-bench ARCH=sm_89 [M="2 16384 1048576"] force-call time on 1..G GPUs, bit-identical forces
tests/bench_multi_gpu: tests/bench_multi_gpu.cu $(GPU_SRC) $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/bench_multi_gpu.cu $(GPU_SRC) $(GPU_TEST_DEPS) -lm

gpu-multi-test: $(GPU_MAIN_TARGET)
	$(if $(G),G=$(G)) sh tests/test_multi_gpu.sh ./$(GPU_MAIN_TARGET)

gpu-multi-bench: tests/bench_multi_gpu
	./tests/bench_multi_gpu $(M)

# md-sim-56: one GPU FMM at large N (stages, memory) and the 2-GPU copy cost -> stage B design
#   make gpu-fmm-phases ARCH=sm_89 [P="262144 1048576 4194304"] [FMM_PREC=mixed|fp64|both]
tests/bench_fmm_phases: tests/bench_fmm_phases.cu $(GPU_SRC) $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/bench_fmm_phases.cu $(GPU_SRC) $(GPU_TEST_DEPS) -lm

gpu-fmm-phases: tests/bench_fmm_phases
	./tests/bench_fmm_phases $(P)

gpu-scaling: $(GPU_SCALE_TARGET)
	./$(GPU_SCALE_TARGET)

relaxation-compare: $(RELAX_CMP_TARGET)
	./$(RELAX_CMP_TARGET)

$(RELAX_CMP_TARGET): tests/relaxation_compare.cu $(GPU_SRC) $(GPU_TRAJ_DEPS) src/io_input.c src/mode.c $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/relaxation_compare.cu $(GPU_SRC) $(GPU_TRAJ_DEPS) src/io_input.c src/mode.c -lm

$(GPU_SCALE_TARGET): tests/gpu_scaling.cu $(GPU_SRC) $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/gpu_scaling.cu $(GPU_SRC) $(GPU_TEST_DEPS) -lm

# GPU Ewald vs CPU Ewald (same parameters), accuracy, momentum, timing
gpu-ewald-test: $(GPU_EWALD_TEST_TARGET)
	./$(GPU_EWALD_TEST_TARGET) 4096 1 1.0 1e-6
	./$(GPU_EWALD_TEST_TARGET) 1024 2 0.1 1e-5

$(GPU_EWALD_TEST_TARGET): tests/compare_ewald_gpu.cu $(GPU_SRC) src/ewald.c $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/compare_ewald_gpu.cu $(GPU_SRC) src/ewald.c $(GPU_TEST_DEPS) -lm

$(GPU_TEST_TARGET): tests/compare_cpu_gpu.cu $(GPU_SRC) $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/compare_cpu_gpu.cu $(GPU_SRC) $(GPU_TEST_DEPS) -lm

# ---- pair_precision (fp64 vs mixed): speed and accuracy -------------------
#   make bench-precision ARCH=sm_89 [B="state.in 5 1"]   (GPU)
#   make emulate-mixed S=state.in                        (CPU, no GPU needed)
BENCH_PREC_TARGET = tests/bench_precision
bench-precision: $(BENCH_PREC_TARGET)
	./$(BENCH_PREC_TARGET) $(if $(B),$(B),40960 5 1)

$(BENCH_PREC_TARGET): tests/bench_precision.cu $(GPU_SRC) src/ewald.c $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/bench_precision.cu $(GPU_SRC) src/ewald.c $(GPU_TEST_DEPS) -lm

EMULATE_MIXED_TARGET = tests/emulate_mixed
emulate-mixed: $(EMULATE_MIXED_TARGET)
	@test -n "$(S)" || { echo 'usage: make emulate-mixed S=<native state.in> [NS=4096]'; exit 2; }
	./$(EMULATE_MIXED_TARGET) $(S) 0.05 0.01 256 $(if $(NS),$(NS),0)

$(EMULATE_MIXED_TARGET): tests/emulate_mixed.c include/force_core.h include/force_mixed.h
	$(CC) -O2 -fopenmp -Wall -Wextra -Iinclude -o $@ tests/emulate_mixed.c -lm

# ---- pre-flight check of a run script or input files --------------------
#   make check-inputs F=run_all.sh        (or F="a.in b.in")
check-inputs:
	@test -n "$(F)" || { echo 'usage: make check-inputs F=<script.sh | input.in ...>'; exit 2; }
	python3 tools/check_inputs/md_check.py $(F)

clean:
	rm -f $(BENCH_PREC_TARGET) $(EMULATE_MIXED_TARGET) tests/test_input_strict tests/nhc_ness tests/test_fmm_expansions tests/test_fmm tests/fmm_accuracy tests/test_box_aspect tests/test_kmodes tests/emulate_fmm_gpu tests/compare_fmm_gpu tests/compare_fmm_gpu_box tests/bench_scaling tests/bench_level
	rm -f tests/bench_multi_gpu tests/bench_fmm_phases vel_dist tests/test_hermite tests/test_ewald tests/test_images tests/compare_force_methods tests/force_power_diag $(GPU_EWALD_TEST_TARGET)
	rm -f $(MPI_TARGET) $(GPU_MPI_TARGET) tests/test_entropy
	rm -f $(GPU_MAIN_TARGET) $(GPU_TEST_TARGET) $(GPU_TRAJ_TARGET) $(GPU_SCALE_TARGET) $(RELAX_CMP_TARGET)
	rm -f $(OBJ) $(DEP) $(TARGET) $(TEST_TARGET) $(GAMMA_MODE_TEST_TARGET) $(RMAX_TEST_TARGET) $(MULTISPECIES_TEST_TARGET) $(FORTRAN_RT_TARGET) $(RUTHERFORD_TARGET) $(ORBIT_TARGET) $(RELAX_TARGET)
	rm -f tests/*.d tests/test_yukawa tests/test_rmin_attract tests/test_mpi_exchange tests/bench_mpi_bw
	rm -rf output/_fortran_roundtrip output/_restart_test output/_chain_test

# Pull in the auto-generated header dependencies (silently ignored on a
# fresh tree where no .d files exist yet).
-include $(DEP)

# ---- force-method comparison tool -----------------------------------
compare-force-methods: tests/compare_force_methods
tests/compare_force_methods: tests/compare_force_methods.c src/ewald.c src/force_cpu.c src/energy.c src/particle.c $(INIT_DEPS) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/compare_force_methods.c src/ewald.c src/force_cpu.c src/energy.c src/particle.c $(INIT_DEPS) $(LDFLAGS)

force-power-diag: tests/force_power_diag
tests/force_power_diag: tests/force_power_diag.c src/ewald.c src/force_cpu.c src/energy.c src/particle.c $(INIT_DEPS) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/force_power_diag.c src/ewald.c src/force_cpu.c src/energy.c src/particle.c $(INIT_DEPS) $(LDFLAGS)

# ---- stand-alone velocity sampler (tools/vel_dist) ------------------
$(VEL_DIST_TARGET): tools/vel_dist/vel_dist.c include/hermite.h
	$(CC) -Wall -Wextra -O2 -Iinclude -o $@ tools/vel_dist/vel_dist.c -lm

# FMM milestone M1: expansion operator unit tests (V0), verbose table + operator cost
fmm-test:
	$(CC) $(CFLAGS) -o tests/test_fmm_expansions tests/test_fmm_expansions.c $(LDFLAGS)
	./tests/test_fmm_expansions -v

# FMM milestone M2: CPU reference FMM vs direct sum (free) / Ewald (pbc), error vs p
#   make fmm-accuracy                       (quick: N=4096, ws=1 and 2)
#   ./tests/fmm_accuracy pbc state.in 1 4 16 2   (any native state file)
FMM_SRC = src/fmm_cpu.c src/fmm_lattice.c src/diag.c
# md-sim-78: NHC in a two-temperature steady state (docs/THERMOSTAT.txt 9)
tests/nhc_ness: tests/nhc_ness.c src/thermo.c src/moments.c src/particle.c $(HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/nhc_ness.c src/moments.c src/particle.c $(LDFLAGS)

tests/fmm_accuracy: tests/fmm_accuracy.c $(FMM_SRC) src/ewald.c src/particle.c $(HEADERS)
	$(CC) $(CFLAGS) -fopenmp -o $@ tests/fmm_accuracy.c $(FMM_SRC) src/ewald.c src/particle.c $(LDFLAGS)
fmm-accuracy: tests/fmm_accuracy
	./tests/fmm_accuracy free 4096 1 4 16 4
	./tests/fmm_accuracy pbc 4096 1 4 16 4
	./tests/fmm_accuracy pbc 4096 2 4 12 4

# GPU FMM (milestone M3): GPU == CPU reference FMM, accuracy vs GPU Ewald,
# speed vs Ewald fp64/mixed.  make gpu-fmm-test ARCH=sm_89 [F="state.in 8 2 -1 5 1"]
tests/compare_fmm_gpu: tests/compare_fmm_gpu.cu tests/pair_scale.h $(GPU_SRC) src/ewald.c src/fmm_cpu.c $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp -o $@ tests/compare_fmm_gpu.cu $(GPU_SRC) src/ewald.c src/fmm_cpu.c $(GPU_TEST_DEPS) -lm -lgomp
tests/compare_fmm_gpu_box: tests/compare_fmm_gpu_box.cu $(GPU_SRC) src/ewald.c src/fmm_cpu.c $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp -o $@ tests/compare_fmm_gpu_box.cu $(GPU_SRC) src/ewald.c src/fmm_cpu.c $(GPU_TEST_DEPS) -lm -lgomp
# md-sim-85: GPU FMM with box_aspect (K roots along z) against the CPU reference and Ewald
gpu-fmm-box-test: tests/compare_fmm_gpu_box
	./tests/compare_fmm_gpu_box $(if $(F),$(F),2048 8 2 8 32 128)
gpu-fmm-test: tests/compare_fmm_gpu
	./tests/compare_fmm_gpu $(if $(F),$(F),40960 8 2 -1 5 0)
# chained GPU FMM run == straight run (deterministic GPU FMM)
gpu-yukawa-test: $(TARGET) $(GPU_MAIN_TARGET)
	sh tests/test_yukawa_run.sh ./$(TARGET) ./$(GPU_MAIN_TARGET)

# md-sim-82: rmin2_attract on the GPU (allpairs/ewald fp64+mixed, fmm mixed; docs/RMIN_ATTRACT.txt)
gpu-rmin-attract-test: $(TARGET) $(GPU_MAIN_TARGET)
	sh tests/test_rmin_attract_run.sh ./$(TARGET) ./$(GPU_MAIN_TARGET)

# md-sim-83: species_power.csv on the GPU (docs/SPECIES_POWER.txt)
gpu-species-power-test: $(GPU_MAIN_TARGET)
	sh tests/test_species_power_run.sh ./$(GPU_MAIN_TARGET) gpu

# md-sim-84: box_aspect (L x L x K L) with the GPU Ewald, fp64 and mixed (docs/BOX_ASPECT.txt)
gpu-box-aspect-test: $(TARGET) $(GPU_MAIN_TARGET)
	sh tests/test_box_aspect_run.sh ./$(GPU_MAIN_TARGET) gpu ./$(TARGET)

# md-sim-79: species_energy in one pass on the GPU == masked calls == CPU; output cost of both
gpu-species-pe-test: $(TARGET) $(GPU_MAIN_TARGET)
	sh tests/test_species_pe_gpu.sh ./$(TARGET) ./$(GPU_MAIN_TARGET)

gpu-posopt-test: $(GPU_MAIN_TARGET)
	sh tests/test_posopt.sh ./$(GPU_MAIN_TARGET)

# md-sim-76: Andersen, Langevin, NHC on the GPU backend against the CPU run
gpu-thermostat-test: $(TARGET) $(GPU_MAIN_TARGET)
	sh tests/test_thermostat.sh ./$(TARGET) ./$(GPU_MAIN_TARGET)

gpu-fmm-chain-test: $(GPU_MAIN_TARGET)
	sh tests/test_fmm_force_state.sh ./$(GPU_MAIN_TARGET)
	sh tests/test_energy_interval.sh ./$(GPU_MAIN_TARGET) input/params_backend_check_fmm_mixed.in
	BASE_IN=input/params_backend_check_fmm.in STOP_EVERY=$(if $(STOP_EVERY),$(STOP_EVERY),53) sh tests/test_chain.sh ./$(GPU_MAIN_TARGET)
	BASE_IN=input/params_backend_check_fmm_mixed.in STOP_EVERY=$(if $(STOP_EVERY),$(STOP_EVERY),53) sh tests/test_chain.sh ./$(GPU_MAIN_TARGET)
	FMM_TUNE=1 BASE_IN=input/params_backend_check_fmm.in STOP_EVERY=$(if $(STOP_EVERY),$(STOP_EVERY),53) sh tests/test_chain.sh ./$(GPU_MAIN_TARGET)
	@mkdir -p output && sed '/^fmm_level=/d' input/params_backend_check_fmm_mixed.in > output/_fmm_mixed_tune.in
	FMM_TUNE=1 BASE_IN=output/_fmm_mixed_tune.in STOP_EVERY=$(if $(STOP_EVERY),$(STOP_EVERY),53) sh tests/test_chain.sh ./$(GPU_MAIN_TARGET)

# md-sim-39: FMM leaf level / small-N P2P check (split P2P, small-box mixed, tuned level)
#   make gpu-bench-level ARCH=sm_89 [B="1024 262144 5"]
tests/bench_level: tests/bench_level.cu $(GPU_SRC) src/ewald.c $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/bench_level.cu $(GPU_SRC) src/ewald.c $(GPU_TEST_DEPS) -lm
gpu-bench-level: tests/bench_level
	@mkdir -p output
	./tests/bench_level $(if $(B),$(B),1024 262144 5) output/bench_level.csv | tee output/bench_level.txt

# N-scaling of allpairs / Ewald / FMM on one GPU, crossover FMM vs Ewald
#   make gpu-scaling-fmm ARCH=sm_89 [S="4096 2097152 3 20 65536"]
tests/bench_scaling: tests/bench_scaling.cu $(GPU_SRC) src/ewald.c $(GPU_TEST_DEPS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/bench_scaling.cu $(GPU_SRC) src/ewald.c $(GPU_TEST_DEPS) -lm
gpu-scaling-fmm: tests/bench_scaling
	@mkdir -p output
	./tests/bench_scaling $(if $(S),$(S),4096 2097152 3 20 65536 output/scaling.csv) 2>&1 | tee output/scaling.txt
# CPU vs GPU FMM backends at N = 32768 (the N = 1024 checks fill only a few GPU blocks)
gpu-main-test-large: $(TARGET) $(GPU_MAIN_TARGET)
	sh tests/compare_backends.sh input/params_backend_check_fmm_large.in

# md-sim-80: entropy diagnostics (docs/ENTROPY.txt)
tests/test_entropy: tests/test_entropy.c src/entropy.c src/hmoments.c src/diag.c src/particle.c $(HEADERS)
	$(CC) $(CFLAGS) -o $@ tests/test_entropy.c src/entropy.c src/hmoments.c src/diag.c src/particle.c $(LDFLAGS)
gpu-entropy-test: $(GPU_MAIN_TARGET) $(TARGET)
	BACKEND=gpu sh tests/test_entropy_run.sh ./$(GPU_MAIN_TARGET) ./$(TARGET)
