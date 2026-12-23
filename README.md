<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/ccmd_logo_dark.svg">
    <img src="docs/logo/ccmd_logo_light.svg" alt="CCMD" width="200">
  </picture>
</p>

# CCMD — Coulomb-Collision Molecular Dynamics

[![DOI](https://zenodo.org/badge/github/1474520643.svg)](https://doi.org/10.5281/zenodo.24591545)

CCMD is a GPU molecular dynamics code for Coulomb and screened-Coulomb (Yukawa)
plasmas. It resolves the Coulomb collisions between charged particles directly
(a soft core only below r_min = 0.01 r0) and sums the long-range force over all
periodic images (Ewald or a periodic fast multipole method), so that the
collisional relaxation of temperatures, flows and higher velocity moments
(Coulomb-collision moment dynamics, M^lk in the Ji-Held moment notation) can be
measured as a reference for kinetic theory.

- Language: C and CUDA C. CPU reference backend; one or several NVIDIA GPUs
  (RTX 4090, GH200), optionally over MPI.
- Version: 88 (the development series is numbered md-sim-NN; "CCMD version 88"
  is md-sim-88). Changes since versions 78 and 81: `CHANGES.md`.
- Lineage: CCMD is a successor of the CUDA Fortran MD code used in
  J. Jo *et al.*, Phys. Plasmas **32**, 053902 (2025); it keeps that code's
  units (gamma mode), initialization and moment definitions, rewritten in CUDA C.
- Authors: see `AUTHORS` and "Contributors" below. License: GNU General Public License v3.0 or later
  (`LICENSE`, `NOTICE`).
- Citation: see `CITATION.cff`. All versions: doi:10.5281/zenodo.24591545;
  version 81: doi:10.5281/zenodo.25190725; version 78: doi:10.5281/zenodo.24591546
  (each later release has its own version DOI on Zenodo).
- Documentation: `docs/*.txt` (mostly in Korean).

## Contributors

- **Jawon Jo** -- design and development of CCMD and of its predecessor.
- **Jeong-Young Ji** (supervisor) -- the basic MD structure and the ideas behind
  the initial position optimization.
- **Min Uk Lee** -- know-how on particle simulation from particle-in-cell codes.

The rest of this file is the developer README of the md-sim series.

---

# md-sim (development notes)

GPU-accelerated molecular dynamics simulation, rebuilt from scratch.
Physics: soft-core Coulomb interactions, periodic boundary conditions (PBC),
velocity Verlet integration.

**Current state (md-sim-50, 2026-11-13).** CPU reference and single-GPU code
(RTX 4090, GH200), several species, three periodic force methods (Ewald, FMM,
explicit images) plus the minimum-image all-pairs of the old Fortran code,
FP64 or mixed precision, chained/checkpointed runs for batch systems, a uniform magnetic field along z (md-sim-50, docs/BFIELD.txt), and in-run
diagnostics (moments, species energy, g(r), VACF, stress tensor, gyrotropic moments, entropy (md-sim-80)). Research
runs with N >= 3e4 use FMM ws=2 p=8 mixed (M4 validation against Ewald). Multi-GPU (one run over several GPUs of a node, `gpu_count`,
docs/MULTI_GPU.txt): replicated all-pairs (md-sim-55) and FMM (md-sim-58), byte-identical to one GPU.
Open items: "Next steps" at the end of this file.

## Folder structure

```
md-sim/
├── src/            production source (.c CPU, .cu GPU)
├── include/        headers, one per module
├── tests/          validation code, treated as first-class (make test, make gpu-*-test)
├── input/          input parameter files (input/README.txt says which is for what)
├── docs/           topic notes (FMM, UNITS, CHAIN_RUNS, RUN_TOOLS, STRESS, BFIELD, ...)
├── tools/          check_inputs, runs (extend/rebalance), seeds,
│                   vel_dist, precision_check
├── output/         generated simulation output (CSV) -- contents gitignored
├── Makefile
└── README.md
```

### Module breakdown

| File | Responsibility |
|---|---|
| `types.h` | Shared `Vec3` type |
| `constants.h` | Shared physical constants (`KB`) |
| `particle.h` / `particle.c` | `ParticleSystem`: pos/vel/mass/charge arrays, alloc/free |
| `params.h` / `io_input.c` | Reads simulation + species parameters from an input file |
| `mode.h` / `mode.c` | Gamma-mode parameter translation (Gamma/Z/ratios -> box_length/gamma/temperature) |
| `init.h` / `init.c` | Particle initialization: random+Maxwellian, or from file |
| `force_core.h` | The pairwise force/potential math itself, shared verbatim by the CPU and CUDA paths |
| `force.h` / `force_cpu.c` | Soft-core pairwise force + PBC (CPU reference) |
| `gpu_ctx.h` / `gpu_ctx.cu` | Persistent device memory (SoA), host<->device transfers |
| `force_kernel.cu` | Tiled all-pairs CUDA force kernel |
| `gpu_integrate.h` / `integrate_kernel.cu` | CUDA velocity-Verlet stepping (kick-drift-kick) |
| `energy.h` / `energy.c` | Kinetic + potential energy (soft-core consistent), used for conservation checks |
| `integrate.h` / `integrate.c` | Velocity Verlet integrator (per-particle mass) |
| `moments.h` / `moments.c` | Fluid moments: temperature, mean velocity (mass-weighted), global and per-species |
| `io.h` / `io_output.c` | Writes moments to CSV over time; dumps/reloads full particle state |
| `dump.h` / `dump.c` | Checkpoints, Fortran DumpWrite import/export |
| `main.c` | Driver: read params -> init -> timestep loop -> write output |

## Build & run

```bash
make            # builds ./md_sim            (CPU only, no CUDA needed)
make md_sim_gpu # builds ./md_sim_gpu        (CPU + GPU backends, needs nvcc)
make md_sim_gpu_mpi  # ./md_sim_gpu_mpi: one GPU FMM run over several nodes (MPI; md-sim-64, docs/MULTI_GPU.txt stage C)

./md_sim_gpu input/run_gpu.in           # fresh start, paper setup defaults
./md_sim_gpu input/run_gpu_fortran.in   # start from a Fortran dump (edit paths first)
```

`input/README.txt` says which input file is for what. The two `run_gpu*.in`
files are the templates for real runs; copy one and edit the copy. Input
files accept `# comments` at the end of a line and on their own lines.

The backend is chosen in the input file:

```
backend=gpu          # cpu (default) or gpu
gpu_block_size=256   # optional, threads per block
gpu_count=1          # GPUs for this ONE run (fmm, allpairs, images; md-sim-55/58); docs/MULTI_GPU.txt
```

`md_sim` rejects `backend=gpu` with a message pointing at `md_sim_gpu`
rather than silently running on the CPU. Both backends write the same CSV
columns, so their outputs can be diffed directly:

```
step,time,temperature,flux_x,flux_y,flux_z,T_species0,...,energy,energy_health
```

`energy` is kinetic plus the shifted potential, and `energy_health` is
`r = sqrt((E0-U)/K)` -- reported, never applied (see "Energy health" below);
it should stay at 1 to roundoff. **Below 1 the total energy has
increased, above 1 it has decreased**: `E - E0 = K (1 - r^2)`. On the GPU backend positions and
velocities stay on the device and are copied out only at output steps, and
the potential for the energy column is computed on the device too, so
writing diagnostics does not add an O(N^2) CPU pass.

`make gpu-main-test` runs `input/params_backend_check.in` through both
binaries and compares every column. The comparison window is kept short
(200 steps) on purpose: per-particle trajectories of the two backends
separate exponentially from roundoff alone, so over a long run only
statistical quantities can be expected to agree.

The build tracks header dependencies automatically (`-MMD -MP` generates
a `.d` file per object, pulled back in via `-include`), so editing a
header rebuilds everything that includes it. This matters because a
stale object file linked against an *older* struct layout doesn't fail
to compile -- it silently reads garbage at runtime. (This actually bit
us once: adding fields to `SimParams` while an old `io_input.o` lingered
produced a bogus `num_species` and the confusing error
`num_species must be >= 1`.) `make clean` should not be necessary, but
it's harmless if in doubt.

Output CSV columns: `step,time,temperature,flux_x,flux_y,flux_z`

## Tests

```bash
make test
```

CPU only, about 4 minutes, 25 checks (md-sim-50). Unit tests (force, Gamma
mode, r_max, species init, Fortran round trip, Hermite moments, Ewald, images,
FMM expansions and the CPU emulation of the GPU FMM kernels, strict input
parsing) and run tests (backends, chained and node-failure continuation,
species energy, VACF, units, run tools, stress, magnetic field). Each prints PASS or
FAIL. GPU checks: `make gpu-main-test`, `make gpu-chain-test`,
`make gpu-fmm-test`, `make gpu-fmm-chain-test`, `make gpu-entropy-test` (md-sim-80), `make gpu-rmin-attract-test` (md-sim-82), `make gpu-species-power-test` (md-sim-83),
`make gpu-box-aspect-test`, `make gpu-fmm-box-test` (md-sim-84, 85). MPI checks
(md-sim-64): `make mpi-test` (CPU, needs mpirun), `make gpu-mpi-test NP=2 G=1`.

## Validation scenarios

Two physical scenarios that check the force law against known analytic
results, beyond the single hand-calculated test above:

```bash
make scenario-rutherford   # same-charge scattering vs Rutherford formula
make scenario-orbit        # opposite-charge circular "binary" orbit
make scenario-relaxation   # two-species temperature relaxation
make scenarios             # all three
```

**`scenario-rutherford`** (`tests/scenario_rutherford.c`): two same-charge
particles approach from far away at several impact parameters `b`, and
the measured deflection angle is compared to the analytic Rutherford
formula `tan(theta/2) = coeff/(mu*v_rel^2*b)`. Currently matches to
within ~0.04% for all tested `b`.

Important gotcha found while building this: `box_length` must be much
larger than any separation that actually occurs during the run. The
minimum-image PBC convention silently wraps far-apart particles back
into range if they exceed `box_length`, corrupting the long-range
force -- effectively "open boundary conditions" require a box far
bigger than the physical scale of the scenario. Also, because the
Coulomb 1/r^2 tail bends the trajectory very slowly even at large
separation, the particles need to travel much farther than the naive
interaction range before the outgoing velocity direction is truly
asymptotic -- this scenario uses D=3000 with impact parameters up to
80 to keep that residual bending under ~0.1%. Both scenarios set
`rmax2` to a huge sentinel (no cutoff) for the same reason -- a real
interaction cutoff would truncate the very long-range tail these tests
depend on.

**`scenario-orbit`** (`tests/scenario_binary_orbit.c`): two
oppositely-charged particles (attractive Coulomb force, analogous to a
gravitational binary) are set on a circular orbit computed from
`v_rel = sqrt(|coeff|/(mu*r0))`, then evolved for several periods.
Checks: orbit radius stays constant (circular, not spiraling), measured
period matches the Coulomb analog of Kepler's third law
(`T = 2*pi*sqrt(mu*r0^3/|coeff|)`), and energy is conserved. Currently:
period matches to 0.025%, orbit radius varies by 0.0001%, energy drift
~1e-14 over 5 periods. Also writes the full trajectory to
`output/binary_orbit_trajectory.csv` (both particles' positions over
time) for plotting.

**`scenario-relaxation`** (`tests/scenario_two_species_relaxation.c`):
the end-to-end multi-species check. Two like-charged species differing in
both mass and initial temperature (m=1 at T=2.0, m=4 at T=0.5) are
evolved until they equilibrate. It checks four things a single-species
run cannot:

- **Momentum conservation.** Newton's third law is applied as
  equal-and-opposite *force*, so equal-and-opposite *momentum* only
  follows if the integrator uses each particle's own mass. Measured drift
  is ~3e-13, i.e. roundoff. A single global mass would break this at once.
- **Energy conservation** for a mixed system (~3e-6 here).
- **Relaxation** through the cross-species force path: the gap between the
  two temperatures falls to ~4% of its starting value.
- **Equipartition**, the quantitative prediction: at equilibrium the
  species share a *temperature*, not a speed, so the heavy species must
  end with thermal speed smaller by exactly sqrt(m_0/m_1) = 0.5.
  Measured: 0.507.

The final common temperature is deliberately *not* compared against the
count-weighted mean of the two initial temperatures. Random uniform
initialization is not an equilibrium configuration, so some potential
energy converts to kinetic early on and the mixture settles hotter than
that mean (~1.83 rather than 1.25). That is physics, not a bug -- see
"Known limitations".

`input/params_two_species.in` runs the same setup through the main
binary; the `T_species0`/`T_species1` columns in its output CSV show the
convergence directly.

All three scenarios also double as an implicit test of `energy.c`'s
potential energy formula (see below) -- energy conservation would break
if force and potential were inconsistent.

### Measured cost of the r_max cutoff

While building the relaxation scenario, the hard cutoff turned out to
dominate energy conservation. With a cutoff at L/2 the energy drift sits
at ~4e-3 **and does not shrink when dt is reduced** (tested across
dt = 4e-3 down to 5e-4), because the drift is not integration error at
all -- it is the potential jumping discontinuously as pairs cross r_max.
Turning the cutoff off drops the drift to ~1e-6, a factor of ~4000. So
any test that uses energy conservation as a pass criterion must run
without a cutoff; conversely, a production run that needs the cutoff for
speed should not expect tight energy conservation.

## Run folders

Each run writes into its own folder (`run_dir=on`, the default):

```
<run_root>/<name>/<name>Data/   timeseries.csv, setup.in (copy of the input), run_info.txt
<run_root>/<name>/dump/         checkpoints
```

`<name>` is `run_name` if given, otherwise `D=YYYYMMDD+T=HHMMSS` (local
time; year first so folders from different years sort correctly). An
existing folder is never reused: `_2`, `_3`, ... is appended. In this mode
`output_file` and `dump_dir` are ignored with a note; `run_dir=off` restores
them. `run_root` defaults to `output`.

```
run_root=output
run_name=flow_u2.0_G0.1   # optional
```

## Species flow (drift)

`species<k>_drift=ux,uy,uz` adds a constant velocity to every particle of
species k after initialization (random, file or fortran_dump alike). The
run prints each species' resulting flow velocity and the total momentum.
The output columns `U<k>_x, U<k>_y, U<k>_z` are each species' mean velocity,
so flow relaxation is read straight from `timeseries.csv`. Ready-made
inputs for +-2, +-1, +-0.5, +-0.1 are in `input/flow_relax/`.

## Force method: all-pairs, Ewald or explicit images

```
force_method=allpairs     # default: every pair once, nearest image (minimum image)
force_method=ewald        # periodic Coulomb + uniform neutralizing background, tinfoil
ewald_tol=1e-6            # accuracy target, erfc(s) ~ exp(-s^2) = tol
# ewald_alpha / ewald_rc / ewald_nmax override the automatic choice when > 0
force_method=images       # explicit image sum inside a sphere (previous Fortran scheme)
rmax_box=1.5              # cutoff radius in units of L (required for images)
yukawa_kappa=1.0          # md-sim-71: screened pair exp(-kappa r)/r, kappa r0 (0 = Coulomb); allpairs or ewald
```

With `yukawa_kappa > 0` (in units of 1/r0, r0 = L/N^{1/3}) the pair becomes
gamma q_i q_j exp(-kappa r)/r with the same soft core. `ewald` uses the
Salin-Caillol split (k = 0 term included); `allpairs` is minimum image and
warns when exp(-kappa L/2) > 1e-6. The energy always includes the uniform
neutralizing background -2 pi gamma Q^2/(kappa^2 V) (no force).
Not with fmm, images or stress=on. Details: docs/YUKAWA.txt.

`images` sums every periodic image within a sphere of radius rmax around
each particle (shifted potential, no background term needed: a uniform
background inside a sphere centred on the particle exerts no force). The
number of image shells is ceil(rmax/L + 0.5) per axis. For rmax <= L/2 it is
identical to all-pairs (checked: zero difference at 0.4 L); as rmax grows it
converges to Ewald, but only like 1/rmax in RMS force (surface shot noise)
at a cost ~ rmax^3: measured RMS|F_img - F_ewald| = 0.215, 0.080, 0.051,
0.029 for rmax = 0.4, 1, 1.5, 2.5 L (N=1024, Gamma=1). It runs on the CPU
and on the GPU kernel (`gpu_set_image_shells`). `rmax_box` also works with
allpairs (an rmax2 cutoff given in box units). `tests/test_images.c` checks
the 0.4 L identity, momentum and F = -dU/dx at 1.5 L.

The two methods solve different problems. Minimum image is the Coulomb
interaction truncated to each particle's own cube (no background, no
images); Ewald is the full periodic interaction with a uniform background
(the k=0 Fourier term removed) and conducting (tinfoil) boundary. They agree
for short-range physics (collisions) and differ for fields with wavelengths
comparable to the box. Potential energies are not comparable between the
two (all-pairs has no background); compare energy differences only.

Ewald runs on both backends. The CPU solver (`src/ewald.c`) picks its
real-space cutoff by a cost model and uses a cell list. The GPU solver
(`src/ewald_gpu.cu`, backend=gpu) always uses rc = L/2 unless `ewald_rc` is
given: its real-space kernel is the tiled all-pairs kernel with
erfc(alpha r)/r, so the largest cutoff costs nothing extra and gives the
smallest alpha and the fewest k vectors. With rc = L/2 the number of k vectors
does not grow with N (about 1.4e3 at tol 1e-6), so k space is ~N*nk work and
the GPU Ewald step should cost roughly 1.5-2x the all-pairs step (erfc and exp
per pair). The real-space pair term is `md_ewald_real_factor` /
`md_ewald_real_potential` in `force_core.h`, shared by both solvers, so the CPU
and GPU sums differ only in summation order. Checks on a GPU machine:

```
make gpu
make gpu-ewald-test    # GPU vs CPU Ewald, same parameters: forces/energy to ~1e-12,
                       # accuracy vs tol 1e-12, momentum, timing vs all-pairs
make gpu-main-test     # full runs cpu vs gpu: all-pairs, then Ewald
                       # (input/params_backend_check_ewald.in)
```

`tests/test_ewald.c` checks Madelung energies (sc/bcc/fcc),
alpha independence to 1e-14, F = -dU/dx including the soft core, and
momentum conservation. `tests/compare_force_methods random N seed Gamma`
compares the three methods on one configuration (`RMAX_BOX` env var sets
the images cutoff, default 1.5; `DUMP_FORCES=file` writes per-particle forces).

## Progress line

At output steps (at most once per `progress_seconds`, default 10 s; 0 = every
output step, -1 = off) the run prints step/total, t/t_total, the temperatures,
energy, energy_health, ms/step, elapsed time and ETA. The CSV files are
flushed every row, so they can be plotted while the run is going.

## Higher-order moments M^lk

`moments=M02 M03 M04 M11 M12 M13 M20 M21 M22 M30 M31 M32` (the default, the
Fortran code's set; any `M<l><k>` with l <= 3, k <= 9; `none` turns it off)
writes `M<l><k>.csv` next to `timeseries.csv`, every `moment_interval` steps
(default: `output_interval`). M^lk = <P^l(s) L_k^(l+1/2)(s^2)>, s = w/v_T,
v_T = sqrt(2<w^2>/3), with w = v - V_group (`moment_frame=random`, default) or
w = v (`total`, the Fortran convention). Groups: each species, plus `all` when
all masses are equal. Definitions, component order and the relation to the
Fortran output: `include/hermite.h`, `docs/MOMENTS_AND_VEL_DIST.txt`.

## Entropy (md-sim-80)

`entropy=on` writes `entropy.csv` (per particle, units of k_B) every `entropy_interval` steps (0 =
`output_interval`): the kinetic (one-particle) entropy of each species, s_M + ds, with the Maxwell part
s_M = -ln n + 3/2 ln(pi vT^2) + 3/2 and the non-Maxwell part ds from the Grad expansion over
`entropy_moments` (default `M02 M03 M04 M11 M20`), corrected for the sampling bias; and, with
`entropy_pair=on` (default), the two-body entropy s2 from the pair histogram g_st(r) (`gr_rmax`, `gr_bins`),
corrected for counting noise. `s_total = s_kin + s2`. The trajectory is unchanged. Equilibrium excess entropy
s_ex(Gamma) by thermodynamic integration over runs at several Gamma: `tools/entropy/entropy_ti.py`.
Formulas, noise, cost (pair part about 2 s per row at N 1e5 on one CPU core) and an OCP check: docs/ENTROPY.txt.

## Soft core for attractive pairs (md-sim-82)

`rmin2_attract=X` (default 0 = off) gives every pair with q_i q_j < 0 its own soft
core r_min^2 = X; same-sign pairs keep `rmin2`. It applies to every force path
(allpairs, images, Ewald, FMM, Yukawa; fp64 and mixed; CPU and GPU) and to the
potential. With all charges of one sign, or with `rmin2_attract = rmin2`, the run
is byte-identical to the run without the key. Time step for attractive pairs:
dt <= tau_core/16, tau_core = sqrt(r_min^3 mu / (4 gamma_code |q_i q_j|))
(`md_check.py` warns). Details and tests: `docs/RMIN_ATTRACT.txt`,
`make test` (`tests/test_rmin_attract*`), `make gpu-rmin-attract-test`.

## Time step for close collisions (md-sim-88)

For like charges a safe choice is dt <= b0/(20 v_T), b0 = coupling_gamma/2 r0 (one species). `md_check.py` estimates the
heating by unresolved pair collisions over the whole run from dt, rmin2 and the run length, and warns above 0.1 % of
the kinetic energy. Table, scaling to several species and checks: `docs/TIME_STEP.txt`.

## Power between species (md-sim-83)

`species_power=on` with `species_power_interval=<steps>` writes `species_power.csv`: for each pair in
`species_power_pairs` (default `0-1`, up to 4 pairs, e.g. `0-1,0-2`) the power P_ab = sum_{i in a} v_i . F^(b)_i of
species b on species a and P_ba, the self terms P_aa = -dU_aa/dt, and K_s at the same full step (totals,
reported units). The forces are recomputed with charge masks {a}, {b}, {a,b} by the stepping's force method and
precision; the trajectory is byte-identical to the run without the key. GPU: gpu_count=1. Definitions, columns, cost:
`docs/SPECIES_POWER.txt`; tests: `make test` (`tests/test_species_power_run.sh`), `make gpu-species-power-test`.

## Long boxes and Fourier modes along z (md-sim-84)

`box_aspect=K` (integer, default 1) makes the periodic box L x L x K L; in gamma mode L = (N/K)^(1/3). CPU: all force
methods (FMM with K cubic roots and per-pair lattice tensors); GPU: Ewald and (md-sim-85) FMM, one GPU. Start a long box
from equilibrium, not from `init_mode=random`: (md-sim-86) an equilibrated cube tiled with `tools/tile_state.py` (v2:
positions wrapped, every copy's velocities redrawn), then a Langevin stage of at least ln(K) thermostat_tau t_p, then NVE.
Use GPU FMM mixed for long boxes and a long `energy_interval` (each energy row runs FP64 FMM potentials).
(md-sim-87) `tools/perturb_state.py` adds flow or temperature modes sin(2 pi m z / L_z) to a state at the start of
the NVE part, also as a +-eps pair from the same state.
`kmodes=on` with `kmodes_interval=<steps>` and `kmodes_m=<M>` writes `kmodes.csv`: for each species and
k = 2 pi m / L_z the cos/sin amplitudes of density, flow, T_par, T_perp, pi_xz, pi_yz, heat flux and the next vector
moment. K = 1 runs are byte-identical to md-sim-83. Details, limits and tests: `docs/BOX_ASPECT.txt`,
`docs/KMODES.txt`; `make test` (`tests/test_box_aspect*`, `tests/test_kmodes.c`), `make gpu-box-aspect-test`.

## Strict input parsing (md-sim-31)

`md_sim` refuses to start when the input file has any error: an unknown key
(also `dt = 0.001`, whose key is `dt `), an invalid enum value
(`force_method=ewlad`, `continue_run=yes`), a number that does not parse
completely (`num_steps=1e5`, `rmin2=abc`), a malformed drift, or a line
without `=`. Every error is printed, then it exits with status 1. Up to
md-sim-30 these were warnings and the run went on with the default -- for an
unattended batch job that meant hours of the wrong calculation (a typo in
`force_method` silently ran all-pairs, a typo in `continue_run` started a new
`_2` folder). `MD_LAX_INPUT=1 ./md_sim run.in` restores the old behaviour
(defaults for the bad lines). `make test` checks that every shipped input
parses and that each kind of error is rejected (`tests/test_input_strict.c`).

## Pre-flight check of run scripts (tools/check_inputs)

`python3 tools/check_inputs/md_check.py run_all.sh` (or `make check-inputs F=run_all.sh`)
checks every run in a script BEFORE anything runs: input syntax exactly as
`read_params` reads it (spaces around `=`, unknown keys, invalid enum values,
non-integer values for integer keys such as `1e5`, ...),
parameter consistency, init files and Fortran dumps (count, ids, NaN, box),
whether each restart checkpoint is really produced by an earlier run of the
script (folder `_2` renames, missing dumps, background jobs without `wait`),
stale binaries and disk space. Put `python3 tools/check_inputs/md_check.py "$0" || exit 1`
at the top of a script to make it check itself. Details (Korean):
`docs/CHECK_INPUTS.txt`; template: `tools/check_inputs/run_template.sh`.

## tools/vel_dist

`make vel_dist && ./vel_dist tools/vel_dist/vel_dist_example.in` draws
velocities from a Grad expansion with prescribed M^lk (any l <= 3, k, component,
per species) by rejection from a Maxwellian, optionally fixes flow/T/M20
exactly, corrects the bias from clipping the negative part, and reports every
moment against its target in noise units. Output is the Fortran velocity dump
format, loadable with `init_mode=fortran_dump`.

## Checkpoints, restart, and the Fortran dump format

```
dump_interval=10000      # 0 = off
dump_format=native       # native | fortran | both
```

**native** writes `state_step<step>.in` (`%.17g`, mass/charge/species per
particle). Restart with `init_mode=file`, `init_file=<that file>`,
`start_step=<step>`; the run prints these keys at each dump. A 200-step run
and a 100-step run plus a 100-step restart agree in every output column for
steps 100..200 (`tests/test_restart.sh`, part of `make test`). Only
`energy_health` differs, by design: a restart measures drift from its own
starting energy. With `dump_interval>0` the first state of a fresh run is
dumped too. The last state of every finished run is always dumped, also with
`dump_interval=0` (since md-sim-39; up to md-sim-38 a run with `dump_interval=0`
left no final state). For node failures see `checkpoint_seconds` in
docs/CHAIN_RUNS.txt.

Diagnostics for the temperature-relaxation checks (md-sim-41, all off by default):
`species_energy=on` (per-species kinetic and pair potential energy by charge masking;
md-sim-79: on one GPU with allpairs/ewald and 2-4 species in one FP64 pass over the pairs, otherwise one
masked evaluation fewer for two species; the output potential is FP64 and on an RTX 4090 costs far more than
a mixed step -- see "cost" in docs/SPECIES_ENERGY.txt and `energy_interval`),
`gr_steps=` (g_st(r)), `thermostat_steps=` (per-species thermostat before NVE: `thermostat_type=`
rescale (default), andersen, langevin or nhc since md-sim-76, docs/THERMOSTAT.txt),
(md-sim-77: an OCP random start keeps a long-wavelength plasma oscillation under rescale/nhc --
prepare equilibrium runs with langevin or andersen; docs/PLASMA_OSCILLATION.txt, tools/analysis/modes_check.py),
`legacy_rescale=` (emulation of the old Fortran code's per-step rescale; not physics).
See docs/SPECIES_ENERGY.txt.
Units and the reported temperature in `run_mode=gamma` (reported T = 2 m<w_c^2>,
`e^2 = coupling_gamma/2` in code units, energy column in code units): docs/UNITS.txt.
`vacf_interval=` (md-sim-42) accumulates the equilibrium velocity autocorrelation in the
code (`vacf.csv`, resumed across restarts; `vacf_lags`, `vacf_start`, `vacf_frame`).

**fortran** writes the previous Fortran code's `DumpWrite` pair,
`t=%8.4f_pos.csv` / `t=%8.4f_vel.csv`, with positions wrapped into
`[0, L)`. Reading a Fortran dump and writing it back reproduces the original
files byte for byte (`tests/test_fortran_roundtrip.c`).

To START from a Fortran dump:

```
init_mode=fortran_dump
fortran_pos_file=input/fortran_example/t=  0.0010_pos.csv
fortran_vel_file=input/fortran_example/t=  0.0010_vel.csv
```

with species counts/masses/charges in the Fortran order (first Na, then Nb)
and `coupling_gamma` = the Fortran `alpha`; see
`input/params_fortran_import.in`. Velocities are used as-is (both codes
integrate the same normalized equation of motion), but **the temperature
convention differs** -- read `docs/FORTRAN_INTEROP.txt` first. In short:
Fortran's input `Ta0` and its printed temperatures are both half the
normalized temperature, and Fortran does not subtract the drift velocity.
On load, md-sim prints each species' temperature in both conventions so it
can be checked against the Fortran run's own `Temperature.csv`; for the
included example that reproduces Fortran's 1.9786732 / 0.5121158 to single
precision.

In gamma mode the box is now always set from the number of particles
actually loaded. Previously a restart with no species counts in the input
would have silently used the default count's box (L = 1.26 instead of
10.08 in the test).

## Position optimization (md-sim-72)

```
posopt=two_temp     # or one_temp; off (default)
```

Before step 0 the run optimizes the initial positions (Jo, Lee, Ji, Phys. Plasmas 32, 053902
(2025)): stage 1 holds every species at its temperature by velocity scaling until the potential
energy stops falling (least-squares slope within posopt_z standard errors of zero); stage 2 repeats
velocity reassignment (whitened Maxwellians) every posopt_cycle plasma periods until the temperature
change per cycle averages to zero; then the species are released at their temperatures
(dump/posopt_release.in), the drifts are added, and the run starts. two_temp holds each species at
its own T (the paper; two-temperature correlations), one_temp at one common T. posopt.csv records
both stages. Details and keys: docs/POSOPT.txt.

## Particle initialization

Two modes, selected by `init_mode` in the input file:

**`init_mode=random`** -- uniform random positions in `[-L/2, L/2)` per
axis, plus a Maxwellian velocity distribution per species (mean 0, std
dev `sqrt(kB*T/mass)` per component). Not run through a thermostat, so
treat it as a starting condition to relax from, not an equilibrium
snapshot. Species are configured with `species<N>_count/mass/charge/temperature`
keys (see `input/params.in`); `num_species` says how many blocks to read.

**`init_mode=file`** -- reads `init_file`, format:
```
N
x1 y1 z1  vx1 vy1 vz1  mass1 charge1
x2 y2 z2  vx2 vy2 vz2  mass2 charge2
...
```
First line is the particle count, then one line per particle
(whitespace-separated). See `input/particles_example.in`.

The species id is an **optional 9th column**: 8 fields means everything
is species 0, 9 fields means the last one is the species id (0 to
MAX_SPECIES-1). Files written before species support existed therefore
still load unchanged.

## Species design

`ParticleSystem` stores mass and charge **per particle**, not as single
global values. This is deliberate: a second species is just more
particles with a different mass/charge assigned during init -- no
structural change needed to `force.c`, `integrate.c`, or `moments.c`
when species are added. The pairwise force coefficient is
`gamma * charge_i * charge_j`, so different species naturally get
different coupling strengths once `charge` varies across particles.

Multi-species is live and validated -- see `scenario-relaxation` above
and `input/params_two_species.in`. Adding a species is just another
`species<N>_*` block in the input file plus bumping `num_species`
(up to `MAX_SPECIES`).

`ParticleSystem` also carries a `species_id` per particle. Forces and
integration never read it -- they only need mass and charge -- but the
per-species diagnostics (`compute_species_temperature`,
`compute_species_mean_velocity`) do, because a mixture out of
equilibrium has no single meaningful temperature and the global average
would hide exactly the relaxation one wants to watch.

## Run modes: conventional vs. Gamma

Selected by `run_mode` in the input file (`conventional` is the
default). Both modes end up setting the exact same underlying fields
(`box_length`, `gamma`, `species[i].temperature`) -- the mode only
changes how you *specify* them. See `mode.h`/`mode.c` for the
translation and the derivation.

**`run_mode=conventional`** (default, `input/params.in`): give
`box_length`, `gamma`, and each species' absolute `mass`/`temperature`
directly, like most general-purpose MD codes.

**`run_mode=gamma`** (`input/params_gamma_mode.in`): give the coupling
parameter `coupling_gamma` (this is the parameter actually swept in
plasma-collision studies) plus per-species `mass`/`temperature` as RATIOS
relative to a reference species (m_0=1, T_0=1 implicitly), following
the normalization in `CutoffCoulombForce.pdf`:

```
r_0 (inter-particle spacing) = L_box * N^(-1/3)   -- fixed to 1 here
v_T = sqrt(2*T_0/m_0)                              -- "most probable speed" convention
t_0 = r_0 / v_T
```

`resolve_gamma_mode()` (called automatically at the end of
`read_params()`) then derives:

```
box_length = N_total^(1/3)                 (so r_0 = 1 exactly)
gamma      = coupling_gamma / 2            (coeff = gamma*Z_i*Z_j = Gamma*Z_i*Z_j/2)
species[i].temperature /= 2                (converts their v_T-with-factor-2
                                             convention to this codebase's
                                             sigma = sqrt(T/m) sampling)
```

`species[i].mass` and `species[i].charge` need no conversion -- they're
already the mass ratio and charge number Z as given.

### Why the two factors of 2 are a package

The `gamma = Gamma/2` and the `temperature /= 2` above arise through
*different* routes but from the *same* root -- the factor 2 inside
`v_T = sqrt(2*T_0/m_0)`:

- **Force**: nondimensionalizing `m_a dv/dt = Z_a Z_b e^2/r^2` gives a
  coefficient `Z_a Z_b e^2 / (m_a v_T^2 r_0)`, and `m_a v_T^2 = 2*mhat*T_0`,
  so the 2 lands in the denominator -> `Gamma*Z_a*Z_b/(2*mhat)`.
- **Temperature**: the physical Maxwellian `exp(-m v^2 / 2T)` becomes
  `exp(-mhat*vhat^2 / That)` in normalized units (the 2 cancels -- this is
  exactly why the sqrt(2) convention is chosen). But this codebase's
  sampler is written in the physical form `sigma = sqrt(T/m)`, so matching
  it requires `sigma_hat^2 = That/(2*mhat)`.

They cannot be separated: keeping the slide's `Gamma/(2*r^2)` force pins
`v_T = sqrt(2*T_0/m_0)`, which in turn pins the velocity unit and hence
the sampler's width. Dropping only one of the two would mix two different
velocity units into one nondimensionalization and make the run wrong by
sqrt(2). Sanity check: normalized kinetic energy per particle comes out
to `(3/4)*That` (= physical `(3/2)*T_a` divided by the energy unit
`m_0*v_T^2 = 2*T_0`), which the code reproduces to within sampling noise.

### Reported temperature

Because the sampler stores the halved value, `compute_temperature()`
internally returns `That/2`. The output file multiplies by
`temperature_report_scale` (1.0 conventional, 2.0 gamma; set in
`mode.c`, applied in `main.c`) so the written temperature reads back in
the same convention that was typed in -- input `species0_temperature=1.0`
now reports ~1.0 rather than ~0.5. This affects the diagnostic column
only: sampled velocities, forces, and integration all still use the
halved value. `test_gamma_mode.c`
checks this translation against the hand-derived formulas, and running
`input/params_gamma_mode.in` end-to-end confirms it in practice: with
`coupling_gamma=1.0`, `species0_count=1000`, the resulting `box_length`
is exactly `1000^(1/3) = 10` (inter-particle spacing exactly 1) and the
measured initial temperature is ~0.5 (= `species0_temperature`/2), both
as predicted.

## Physics notes

- **Soft-core force formula** (must stay identical across all force/energy
  kernels, CPU and GPU):
  ```
  r2_eff = max(r2, rmin2)
  r      = sqrt(r2)
  coeff  = gamma * charge_i * charge_j
  f      = coeff / (r2_eff * r)
  F      = f * rij
  ```
  (`gamma` was renamed from `gamma_zij`; the old name bundled in a
  charge product that is now explicit per-particle.)
- **Interaction cutoff (`rmax2`)**: pairs with separation beyond
  `sqrt(rmax2)` contribute zero force/energy (see
  `CutoffCoulombForce.pdf`). Default is a large sentinel (no cutoff);
  set `rmax2` explicitly to bound the number of neighbors considered
  per particle.
- **The potential is SHIFTED at the cutoff** (`V -> V - V(rmax)`), so V is
  continuous and zero there and `F = -grad V` holds everywhere. Without the
  shift the pair energy jumps by `coeff/rmax` each time a pair crosses rmax,
  and the resulting drift does not shrink with dt: measured at rmax=0.5L,
  unshifted `|dE/E| ~ 4e-3` flat across dt = 4e-3 down to 5e-4, shifted
  `1.3e-5`. With no cutoff the shift is a constant offset no pair ever
  crosses, so it changes nothing. This also matches the previous Fortran
  code's convention (`Fcalc2.cuf` computes `1/r - 1/rmax`), which matters
  because absolute potential energies are otherwise not comparable between
  the two codes at all: at N=2048, Gamma=1, rmax=0.4L, shifting changes the
  total by 67% and removing the cutoff by 137%, while a difference worth
  chasing can be 1%.
- **Temperature** and **flux (mean velocity)** are mass-weighted second
  and first moments of the (peculiar) velocity distribution -- see
  `moments.h` for the exact formulas. Mass-weighting matters once
  species have different masses.
- `KB = 1.0`, defined once in `constants.h` and shared by `moments.c`
  and `init.c`'s Maxwellian sampling so they can't drift out of sync.
  This is not a rescaled physical Boltzmann constant -- it reflects the
  plasma-physics convention of reporting temperature directly in energy
  units (kB*T, e.g. eV) rather than converting to Kelvin. `compute_temperature()`
  therefore returns kB*T, not T in Kelvin.

## Known limitations

- `init_mode=random` places particles independently at random, so a dense or
  strongly coupled start has close pairs and must be equilibrated first
  (posopt, thermostat_steps, or an equilibrium run whose dump is the start state;
  tools/seeds/make_eq_state.py makes fresh independent states from one).
- Per-particle trajectories are only in the dumps (`dump_interval`); the CSVs
  hold moments and diagnostics.
- The interaction part of the pressure tensor (`stress=on`, md-sim-47) comes
  from an Ewald virial, also in FMM runs (an extra O(N^2) pass per output step
  there; docs/STRESS.txt).
- One run uses one GPU. Seed ensembles use one GPU per run.
- The CPU code (`force_cpu.c`, `fmm_cpu.c`, `ewald.c`) stays as the correctness
  reference for the GPU paths.

## GPU build (CUDA)

The GPU path is kept out of `make all` so the CPU build works unchanged
on a machine without CUDA:

```bash
make gpu-test        # single force evaluation: GPU vs CPU reference
make gpu-trajectory  # full stepping loop: trajectory + conservation + throughput
make gpu-scaling     # sweep N to find where the GPU saturates
make relaxation-compare   # CPU vs GPU relaxation from one fixed initial state
make gpu             # build all four without running
```

`ARCH` selects the GPU architecture: `make gpu ARCH=sm_89` (RTX 4090),
`ARCH=sm_90` (H100 / GH200). Without it nvcc's default is used.

### Pair precision (fp64 / mixed)

```
pair_precision=fp64       # default: everything FP64 (reference)
pair_precision=mixed      # exact fixed-point displacement, FP32 pair math,
                          # FP64 accumulation per tile (GPU backend only)
```

GeForce GPUs run FP64 at 1/64 of FP32, and the all-pairs kernel is
FP64-bound. `mixed` keeps positions and integration in FP64, maps positions
to 64-bit fixed point before each force call (so the minimum-image
displacement is exact), and does only the pair arithmetic in FP32. Applies to
the all-pairs kernel and the Ewald real-space kernel; energy diagnostics stay
FP64. See docs/PAIR_PRECISION.txt for the error analysis and the validation
procedure (`make emulate-mixed`, `make bench-precision`,
`input/precision_check/`, `tools/precision_check/compare_runs.py`).

`compare_cpu_gpu.cu` is the acceptance test for the port: it runs the
same configuration through `compute_forces_cpu` and through the kernel
at several particle counts, with and without an rmax cutoff, and reports
both the maximum relative force difference and the speedup.

### Chained runs and batch systems (wall_limit, restart.in)

`wall_limit=` (or `MD_WALL_LIMIT`, or SIGUSR1/SIGTERM) stops a run cleanly with a
checkpoint, `<data dir>/restart.in` and `<data dir>/status`; running `restart.in`
continues into the same folder (`continue_run=on`) and the chained CSVs equal a straight
run exactly (`tests/test_chain.sh`, `make gpu-chain-test`). docs/CHAIN_RUNS.txt.
`checkpoint_seconds=` (or `MD_CHECKPOINT_SECONDS`; md-sim-39) also writes the checkpoint,
`restart.in` and `status` periodically while the run goes on, so a run killed without
warning (node failure) continues from its last periodic checkpoint; the continuation
drops the CSV rows written after it (`tests/test_node_fail.sh`).
`tools/runs/` (md-sim-46): `extend_runs.py` continues FINISHED runs to a later end
time (same trajectory as a longer run; FMM keeps its tuned level),
`make_long_inputs.py` (pre-md-sim-39 runs without a final dump), `rebalance_list.py`
(equal remaining work per GPU in a pack list). docs/RUN_TOOLS.txt.

### Seed ensembles (tools/seeds)

`tools/seeds/` builds independent starting states (equilibrium runs
`input/seeds/eq_T1.in`, `eq_T2.in`), one flow-relaxation input per state at a
fixed initial x0 = dU/sqrt(4T), and analyses the ensemble (lnLambda per seed,
empirical error, temperature exponent q). Step by step: docs/SEEDS.txt.

### How the two paths are kept consistent

The force math lives in `force_core.h` and is `#include`d by *both*
`force_cpu.c` and `force_kernel.cu`. `MD_HD` expands to
`__host__ __device__` under nvcc and to nothing for a plain C compiler,
so the same source compiles for both. This is a direct response to the
~3.6% CPU/GPU discrepancy in the previous codebase, where the two force
routines were written separately and silently drifted apart: with one
copy of the formula, that failure mode is structurally impossible.

### Why the kernel does not use Newton's third law

`compute_forces_cpu` visits each unordered pair once and applies equal
and opposite forces. The kernel instead computes every ordered pair,
doubling the arithmetic. That is deliberate: the third-law shortcut
requires the thread owning particle i to write into particle j's
accumulator, which across thousands of concurrent threads means atomics
or a scatter-reduce. The extra flops are cheaper than the contention,
and each thread writing only its own output makes the kernel race-free
by construction.

A consequence: GPU and CPU results agree to roundoff, not bitwise, since
the pair sums are accumulated in a different order and floating-point
addition is not associative. `compare_cpu_gpu` therefore checks a
relative tolerance against the largest force in the system.

### Device-resident stepping

`gpu_verlet_step` keeps positions, velocities and forces on the device;
nothing is copied per step. A run therefore looks like:

```c
gpu_ctx_init(&ctx, &ps, 256);
gpu_compute_forces(&ctx, L, rmin2, rmax2, gamma);   /* ONCE, before the loop */
for (step = 0; step < n_steps; step++) {
    gpu_verlet_step(&ctx, dt, L, rmin2, rmax2, gamma);
    if (step % output_interval == 0) {
        gpu_download_state(&ctx, &ps);               /* only when writing output */
        /* ... diagnostics on the host ... */
    }
}
```

The one-time `gpu_compute_forces` before the loop is required: each step
opens with a kick that uses the force left over from the previous step,
and ends by leaving the force at the new positions ready for the next
one. Skipping it makes the first kick read uninitialized device memory.

The stepping uses kick-drift-kick rather than the position-Verlet form in
`integrate.c`, because KDK needs only ONE force buffer where the host
version needs two plus a pointer swap. The two are the same integrator:
checked on CPU over 2000 steps at N=1000 with two species, positions
agree to ~1e-10 in a box of side 10 and the energy drift matches to four
significant figures (4.712e-08 both ways).

### Verification status

The algorithm has been checked on CPU: replaying the kernel's exact
inner loop (ordered pairs, same shared header, same cutoff branch)
against `compute_forces_cpu` gives a maximum relative difference of
**0.0** for both the no-cutoff and rmax=0.5L cases at N=2000 with two
species. What that check does *not* cover is the CUDA-specific
machinery -- shared-memory tiling, block/tile indexing, and the
host/device transfers -- which needs a real GPU. Run `make gpu-test`
first on any new machine.

Measured on the project's GPU (`make gpu-test`): maximum relative force
error 1e-16 -- machine epsilon for double, i.e. pure roundoff -- across
N = 1024 to 65536, with and without a cutoff. Speedup rises with N
(2.6x at 1024, 36x at 16384, 77x at 65536) as the kernel launch overhead
stops dominating.

One observation worth following up: at N=16384 the rmax=0.5L cutoff makes
the CPU *slower* (2.11 s to 2.68 s) while leaving the GPU unchanged
(0.0585 s to 0.0584 s). The added branch appears to cost more than the
skipped pairs save on CPU, and the GPU kernel looks memory-bound enough
that skipping arithmetic does not help. Since with minimum-image
convention rmax is a performance option rather than a physical necessity
(the separation is already bounded by sqrt(3)L/2), this is worth
profiling before investing in cutoff-related work.

### Scaling sweep

`gpu_scaling.cu` pushes N until the kernel leaves the underutilized
regime. The earlier benchmarks showed the force kernel scaling
*linearly* with N up to about 16384 -- 4x the particles cost 4x the
time, not 16x -- which means the device still had spare parallelism and
none of those points show the steady-state cost of the algorithm. The
sweep reports the local exponent p in t ~ N^p between consecutive sizes;
p near 1 means underutilized, p near 2 means saturated.

```bash
./tests/gpu_scaling            # up to N = 262144 (about a minute)
./tests/gpu_scaling 1048576    # push further; memory is only ~92 MB at 1M
```

Correctness at these sizes cannot use the CPU reference -- one CPU force
evaluation at N = 262144 would take roughly ten minutes. Instead the
sweep uses a self-check with no reference: the kernel computes every
*ordered* pair, and both the minimum-image displacement and the force
factor are exactly antisymmetric under swapping i and j, so f_ij and
f_ji are exact negatives and the total force over all particles must
cancel. Checked on CPU at N=4000 with mixed charges (+1 and -2):
|sum F| / max|F_i| came out at 2e-15 with no cutoff and 7e-15 with
rmax = 0.5L. An indexing, tiling or boundary bug in the kernel would
almost certainly destroy that cancellation.

### Energy health, and why velocity rescaling is reported but not applied

`compute_energy_health` returns the factor the previous Fortran code
multiplied every velocity by, each step, to force the total energy back to
its initial value:

```
r = sqrt((E0 - U) / K)
```

Here it is **reported, not applied**. Applying it cannot improve the
physics: it forces `K = E0 - U` by construction, which makes the
temperature a derived function of U rather than an independent
measurement -- so it can no longer reveal an error in U, it hides one. The
whole energy error also lands on the kinetic term alone, amplified by the
leverage `E/K` (about 8 for a non-neutral run at Gamma=1).

This is not hypothetical. Comparing against the previous code, its reported
mean temperature rose 2.3x more than this code's over the same run, while
the species temperature *gap* relaxed at the same rate. The cause was that
the old run had this rescaling switched on: a common multiplicative factor
preserves `Ta/Tb` (hence the matching relaxation rate) but slaves the mean
temperature to U (hence the different heating). Running the same scheme on
this code is a no-op -- `r` stays at `1.000000` -- because the shifted
potential above already makes the free dynamics conserve energy. The old
code's `r` was not 1, and the difference was being injected as heat every
step.

Read `r` as a diagnostic: it should sit at 1 to roundoff (measured
`1 +/- 4e-5` with a cutoff at 0.5L, `1 +/- 1e-5` without). The sign
is easy to misread, because `r` is the factor that would *restore* E0, not
the ratio E/E0:

```
E - E0 = K (1 - r^2)     r < 1: energy was gained (numerical heating)
                         r > 1: energy was lost
```

(`r = 0.9996` is a gain of 0.08 % of K.) A steady slope and a single step
mean different things: a slope is an accumulated integration or force error;
a step of order T/K_total between two rows, flat before and after, is one
close pair collision that dt did not resolve (docs/TIME_STEP.txt). The fix is
a smaller dt or a consistent cutoff, not rescaling.

### Cross-code comparison

`relaxation_compare.cu` exists to compare this code against an external
one (e.g. the previous MD code) without the comparison being meaningless.
Running two codes and diffing relaxation times mixes at least three
independent differences, so a discrepancy could not be attributed:

**1. Periodic images.** The previous code summed explicit image shells;
this one uses minimum image. Those are not the same calculation in
general -- but they are *identical* when `rmax <= L/2`, because every
image beyond the nearest is then at least L/2 away and falls outside the
cutoff. Verified on CPU at N=600: maximum relative force difference is
exactly **0** at rmax = 0.3L, 0.4L and 0.5L, and 1.1e-2 at 0.8L. So
running the external code at rmax = 0.4L removes this difference
entirely rather than merely shrinking it.

**2. Initial conditions.** Different placement schemes and RNGs give
different starting states, and the 2025 paper reports a 25% change in
measured flow-velocity relaxation time between unoptimized and optimized
positions. So the harness writes ONE state to
`<prefix>_initial_state.in` with `write_particles_file` (`%.17g`, which
round-trips a double exactly -- checked bit-identical on reload) and
every path reads it.

**3. The implementation.** Only with 1 and 2 pinned does a remaining
difference mean anything.

Defaults match the two-temperature setup of the 2025 paper (Fig. 7/12):
`Ta = 4`, `Tb = 1`, `ma = mb = 1`, `Za = Zb = 1`, `Na = Nb`, `Gamma = 1`,
`rmin = 0.01`, `dt = 0.001`. The single deliberate deviation is `rmax`,
0.4L here instead of the paper's 1.5L, for the reason in point 1 -- which
means **previously published numbers taken at rmax = 1.5L are not
directly comparable**; the external code has to be re-run at 0.4L.

```bash
make relaxation-compare                                  # paper defaults, N=2048
./tests/relaxation_compare 4096 20000 output/run2
./tests/relaxation_compare 2048 10000 output/m4 4 1 1 4  # [N] [steps] [prefix] Ta Tb ma mb
```

A CPU dry-run of the paper setup at N=1024 reproduces the expected
behaviour: Ta falls 4.09 -> 3.01 and Tb rises 1.01 -> 3.01, converged by
omega_p*t ~ 30, with the total temperature climbing 2.55 -> 3.02 along
the way. That ~18% rise is the Fig. 7(a) artifact of unoptimized initial
positions -- the thing position optimization (roadmap P1) exists to
remove -- so seeing it here is the code behaving correctly for this
initial condition, not a bug.

then feed `<prefix>_initial_state.in` to the external code with
`rmax = 0.4L` and the same `dt`, and overlay the three `T_species`
curves.

Two things to expect in the output. First, temperature *rises* during
the first time unit before relaxation takes over -- random initial
positions are not an equilibrium configuration, so potential energy
converts to kinetic early on. That is real physics for this initial
state and should appear identically in every code reading the same file,
which makes it a useful signature rather than a nuisance; removing it is
what position optimization is for. Second, CPU and GPU per-particle
states *will* diverge over a long run, because an N-body system is
chaotic and roundoff alone separates trajectories exponentially. What
must agree is the relaxation curve, which is a statistical quantity over
all particles -- compare the `T_species` columns, not individual
particles.

### Threshold calibration

For `gpu_trajectory_test` the thresholds were calibrated on CPU using the
KDK path as a stand-in: 20 steps gave max|dpos|/L = 8.8e-17 and
max|dvel|/vmax = 9.8e-16 (threshold 1e-10), and 2000 steps gave
|dE/E| = 4.7e-08 (threshold 1e-5) and |dp| = 2.3e-13 (threshold 1e-8).

## FMM

Status (md-sim-45): GPU FMM, ws=2 p=8, fp64 or mixed, leaf level tuned at
start-up (`fmm_level_select=tune`, GPU default) and recorded in restart.in and
(md-sim-46) run_info.txt. Accuracy vs Ewald 1e-12: 2.9e-7 (fp64), 3.6e-7
(mixed) relative RMS force at N = 40960; mixed vs fp64 is judged by the error
over the pair-force scale (`tests/pair_scale.h`), which does not grow with the
coupling. Speed at N = 40960: 9.3 ms (GH200) / 10.9 ms (4090) per force, 0.65 x / 0.53 x
Ewald mixed. Dynamics: same flow-relaxation rate as Ewald within 1-1.6 %
(M4 on GH200, 48 paired runs). Use FMM for N >= 3e4; below that Ewald mixed is as
fast. docs/FMM.txt has the history and numbers.

Milestones M1 and M2 of `fmm_dev_plan_v2` are in. `src/fmm_core.h` has the
expansion operators (P2M, M2M, M2L, L2L, L2P, M2P) in complex solid harmonics,
host/device inline for the later GPU code. `src/fmm_cpu.c` is the CPU
reference FMM (uniform octree, ws = 1 or 2, soft-core P2P through
`force_core.h`), free space or periodic; periodic uses the lattice operator of
`src/fmm_lattice.c` and reproduces the Ewald solver's forces and energy
(same background/tinfoil convention) to the expansion accuracy: relative RMS
force error 1e-6 needs p = 8 with ws = 2 or p = 14 with ws = 1 on a real
N = 40960 dump. Tests: `tests/test_fmm_expansions.c`, `tests/test_fmm.c` (both
in `make test`); `make fmm-test`, `make fmm-accuracy` print tables.

M3 (first version): `force_method=fmm` (`fmm_p`, default 8; `fmm_ws`, default
2; `fmm_level`/`fmm_leaf`) runs the CPU reference with `backend=cpu` and the
GPU FMM (`src/fmm_gpu.cu`, fp64, deterministic) with `backend=gpu`. The GPU
kernels' per-thread work lives in `src/fmm_gpu_core.h` and is also run on the
CPU by `tests/emulate_fmm_gpu.c` (in `make test`). GPU checks:
`make gpu-fmm-test`, `make gpu-fmm-chain-test`, `make gpu-main-test`.
Details: `docs/FMM.txt`.

## Next steps

Open items, each with the condition that brings it back:

1. Done in md-sim-69: `energy_interval=<steps>` (a multiple of output_interval; 0 = every row, the
   default). The potential energy (and species_energy) only every that many steps; the timeseries
   rows between keep everything else and write `nan` in energy and energy_health. The trajectory
   does not change (tests/test_energy_interval.sh).
2. Multi-GPU: one node (md-sim-55 all-pairs, md-sim-58 FMM, `gpu_count`) and several nodes (MPI,
   md-sim-64..68, docs/MULTI_GPU.txt stage C) done.
3. Cell-list GPU Ewald: when FMM needs an independent check or cannot be used.
4. FMM p=10 for strongly coupled runs: if force accuracy itself matters there
   (to be decided by a dedicated accuracy test).
5. Position optimization (md-sim-72): done (docs/POSOPT.txt).
6. Yukawa (md-sim-71): all-pairs and Ewald done (docs/YUKAWA.txt). Open: Yukawa FMM (Helmholtz-type
   expansion in i_l, k_l), Yukawa virial for stress=on -- when a run needs them.
Done since the roadmap: GPU all-pairs, Ewald, mixed precision, FMM, species
and g(r) diagnostics, VACF, chained/periodic checkpoints, run tools, stress
tensor with the Ewald virial (md-sim-47).
