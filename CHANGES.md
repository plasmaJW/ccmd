# CCMD changes

## Version 88 (md-sim-88)

Runs that do not use the new keys give the same output as version 81: the CPU
output is byte-identical version by version (all-pairs, images, Ewald, FMM,
Yukawa, stress, thermostats, magnetic field). The integrator, the force
methods in a cubic box, the soft core of like charges and all existing output
definitions are unchanged.

- **Version 82: separate soft core for attractive pairs** (`rmin2_attract`,
  default off). Pairs with q_i q_j < 0 use their own r_min in every force path.
  `docs/RMIN_ATTRACT.txt`.
- **Version 83: power between species** (`species_power=on`). Writes
  `species_power.csv`: the power of the direct force of species b on species a
  for up to four species pairs, without changing the trajectory. One GPU.
  `docs/SPECIES_POWER.txt`.
- **Version 84: long boxes and Fourier modes.** `box_aspect=K` makes the
  periodic box L x L x K L (CPU: all force methods; GPU: Ewald). `kmodes=on`
  writes `kmodes.csv`, the amplitudes of density, flow, temperature, stress and
  heat flux at k = 2 pi m / L_z. `docs/BOX_ASPECT.txt`, `docs/KMODES.txt`.
- **Version 85: GPU FMM for long boxes** (fp64 and mixed, one GPU).
- **Versions 85-87: tools for long-box runs.** `tools/tile_state.py` builds the
  start state from an equilibrated cube; `tools/perturb_state.py` adds
  sinusoidal flow or temperature modes, also as a +-eps pair.
- **Version 88: time step and energy check.** The description of
  `energy_health` was wrong and is corrected (the computed value is unchanged):
  E - E0 = K (1 - r^2), so r < 1 means that energy was **gained**.
  `tools/check_inputs/md_check.py` estimates the heating by unresolved close
  collisions and warns when dt is too large. `docs/TIME_STEP.txt`.
- New tests in `make test`: `test_rmin_attract*`, `test_species_power_run`,
  `test_box_aspect*`, `test_kmodes`, `test_tile_state`, `test_perturb_state`,
  `test_md_check_dt`, `test_energy_health_sign`. On a GPU:
  `make gpu-rmin-attract-test`, `gpu-species-power-test`,
  `gpu-box-aspect-test`, `gpu-fmm-box-test`.

## Version 81 (md-sim-81)

No change to the integrator, the force methods (Ewald, FMM, all-pairs, images),
the soft core, the moment definitions or the input parsing of existing keys.
Runs that do not use the new keys give the same trajectories as version 78.

- **Version 79: cheaper species energy.** With 2-4 species, `species_energy=on`
  previously computed the potential four times per output line. A single GPU
  kernel now gives all species pairs at once (all-pairs and Ewald, one GPU).
  Columns and definitions are unchanged; values agree with version 78 to
  round-off (1e-9). Test: `tests/test_species_pe_gpu.sh`.
- **Version 80: entropy diagnostic** (`entropy=on`, default off). Writes
  `entropy.csv`: the kinetic entropy per species (Maxwell part plus the
  non-Maxwell part from a Grad expansion over `entropy_moments`, with the
  sampling bias removed), and the two-body configurational entropy s2 from
  g(r) (`entropy_pair=on`). `tools/entropy/entropy_ti.py` gives the equilibrium
  excess entropy by thermodynamic integration over Gamma. The g(r) histogram is
  faster; g(r) files are byte-identical. Trajectories with entropy on and off
  are byte-identical. Documentation: `docs/ENTROPY.txt`. Tests:
  `tests/test_entropy.c`, `tests/test_entropy_run.sh`, `make gpu-entropy-test`.
- **Version 81:** one GPU test input corrected (no code change).
- `tools/vel_dist/` (source of the stand-alone velocity sampler) is now in the
  repository; in version 78 a `.gitignore` rule left it out, so `make vel_dist`
  and its test failed in a fresh clone.
- Documentation and comments: remaining references to a specific computing
  facility and to internal job numbers were replaced by generic descriptions.

## Version 78 (md-sim-78)

First public release.
