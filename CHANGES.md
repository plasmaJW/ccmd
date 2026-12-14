# CCMD changes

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
