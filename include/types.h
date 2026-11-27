#ifndef TYPES_H
#define TYPES_H

/* 3D vector used for position, velocity, and force throughout the code.
 * Kept as a simple struct (not separate x/y/z arrays) for this CPU-only
 * stage 1. When we port to GPU later, this will very likely change to
 * SoA layout (separate flat arrays) for coalesced memory access -- see
 * decisions-and-learnings.md for why AoS is a problem on GPU.
 */
typedef struct {
    double x, y, z;
} Vec3;

#endif /* TYPES_H */
