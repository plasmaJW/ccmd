#ifndef CONSTANTS_H
#define CONSTANTS_H

/* KB = 1.0 here not because a physical Boltzmann constant is being
 * rescaled into some unit system, but because this codebase follows
 * the plasma-physics convention of reporting temperature directly in
 * energy units (kB*T, e.g. eV) rather than converting to Kelvin.
 * Keeping the KB symbol in the T = <E>/(3kB/2)-style formulas (instead
 * of just deleting it) keeps the derivation traceable and makes the
 * convention explicit, rather than silently baking it in.
 *
 * Shared between moments.c (temperature diagnostic) and init.c
 * (Maxwellian velocity sampling) so the two can never drift out of
 * sync.
 */
#define KB 1.0

#endif /* CONSTANTS_H */
