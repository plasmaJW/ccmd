#include <stdlib.h>
#include "particle.h"

int particle_system_alloc(ParticleSystem *ps, int n)
{
    ps->n      = n;
    ps->pos    = malloc((size_t)n * sizeof(Vec3));
    ps->vel    = malloc((size_t)n * sizeof(Vec3));
    ps->mass   = malloc((size_t)n * sizeof(double));
    ps->charge = malloc((size_t)n * sizeof(double));
    ps->species_id = malloc((size_t)n * sizeof(int));

    if (!ps->pos || !ps->vel || !ps->mass || !ps->charge || !ps->species_id) {
        particle_system_free(ps);
        return -1;
    }
    return 0;
}

void particle_system_free(ParticleSystem *ps)
{
    free(ps->pos);    ps->pos = NULL;
    free(ps->vel);    ps->vel = NULL;
    free(ps->mass);   ps->mass = NULL;
    free(ps->charge); ps->charge = NULL;
    free(ps->species_id); ps->species_id = NULL;
    ps->n = 0;
}
