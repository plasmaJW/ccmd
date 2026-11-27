#include "moments.h"
#include "constants.h"

Vec3 compute_mean_velocity(ParticleSystem *ps)
{
    Vec3 sum = { 0.0, 0.0, 0.0 };
    double mass_sum = 0.0;

    for (int i = 0; i < ps->n; i++) {
        sum.x += ps->mass[i] * ps->vel[i].x;
        sum.y += ps->mass[i] * ps->vel[i].y;
        sum.z += ps->mass[i] * ps->vel[i].z;
        mass_sum += ps->mass[i];
    }

    Vec3 mean;
    mean.x = sum.x / mass_sum;
    mean.y = sum.y / mass_sum;
    mean.z = sum.z / mass_sum;
    return mean;
}

double compute_temperature(ParticleSystem *ps)
{
    Vec3 mean = compute_mean_velocity(ps);

    double weighted_v2_sum = 0.0;
    for (int i = 0; i < ps->n; i++) {
        double dvx = ps->vel[i].x - mean.x;
        double dvy = ps->vel[i].y - mean.y;
        double dvz = ps->vel[i].z - mean.z;
        weighted_v2_sum += ps->mass[i] * (dvx * dvx + dvy * dvy + dvz * dvz);
    }

    return weighted_v2_sum / (3.0 * ps->n * KB);
}

Vec3 compute_species_mean_velocity(ParticleSystem *ps, int species_id)
{
    Vec3 sum = { 0.0, 0.0, 0.0 };
    double mass_sum = 0.0;

    for (int i = 0; i < ps->n; i++) {
        if (ps->species_id[i] != species_id) {
            continue;
        }
        sum.x += ps->mass[i] * ps->vel[i].x;
        sum.y += ps->mass[i] * ps->vel[i].y;
        sum.z += ps->mass[i] * ps->vel[i].z;
        mass_sum += ps->mass[i];
    }

    Vec3 mean = { 0.0, 0.0, 0.0 };
    if (mass_sum > 0.0) {
        mean.x = sum.x / mass_sum;
        mean.y = sum.y / mass_sum;
        mean.z = sum.z / mass_sum;
    }
    return mean;
}

double compute_species_temperature(ParticleSystem *ps, int species_id)
{
    Vec3 mean = compute_species_mean_velocity(ps, species_id);

    double weighted_v2_sum = 0.0;
    int count = 0;
    for (int i = 0; i < ps->n; i++) {
        if (ps->species_id[i] != species_id) {
            continue;
        }
        double dvx = ps->vel[i].x - mean.x;
        double dvy = ps->vel[i].y - mean.y;
        double dvz = ps->vel[i].z - mean.z;
        weighted_v2_sum += ps->mass[i] * (dvx * dvx + dvy * dvy + dvz * dvz);
        count++;
    }

    if (count == 0) {
        return 0.0;
    }
    return weighted_v2_sum / (3.0 * count * KB);
}
