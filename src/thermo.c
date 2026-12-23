/* md-sim-76: per-species Andersen, Langevin and Nose-Hoover chain thermostats (docs/THERMOSTAT.txt). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "thermo.h"
#include "moments.h"
#include "force_core.h"   /* md-sim-84: md_box_volume */

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define NHC_MAX 8

static int    g_on = 0;
static double g_tp = 0.0, g_tau = 0.0;           /* code time units */
static FILE  *g_f = NULL;
/* NHC: thermostat positions xi, velocities v (= p_xi / Q), masses Q, degrees of freedom */
static double g_xi[MAX_SPECIES][NHC_MAX], g_v[MAX_SPECIES][NHC_MAX], g_Q[MAX_SPECIES][NHC_MAX];
static double g_dof[MAX_SPECIES];

/* ---- counter-based random numbers: splitmix64 finalizer of (seed, step, particle, draw) ---- */
static inline uint64_t mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double u01(uint64_t key, uint64_t c)   /* (0,1) */
{
    return ((mix64(key + c * 0xD1B54A32D192ED03ULL) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static inline double gauss(uint64_t key, uint64_t c)
{
    return sqrt(-2.0 * log(u01(key, c))) * cos(2.0 * M_PI * u01(key, c + 1));
}
static inline uint64_t step_key(const SimParams *p, long g)
{
    return mix64(mix64((uint64_t)p->random_seed ^ 0x7468726D6F737461ULL) ^ (uint64_t)g);
}
static inline uint64_t part_key(uint64_t sk, int i) { return mix64(sk ^ ((uint64_t)i * 0xA24BAED4963EE407ULL)); }

static const char *type_name(int t)
{
    return t == 1 ? "andersen" : t == 2 ? "langevin" : t == 3 ? "nhc" : "rescale";
}

/* mass-weighted mean velocity and total mass of species s */
static void species_mean(const ParticleSystem *ps, int s, double u[3], double *mtot, int *cnt)
{
    double px = 0, py = 0, pz = 0, m = 0;
    int c = 0;
    for (int i = 0; i < ps->n; i++) {
        if (ps->species_id[i] != s) continue;
        px += ps->mass[i] * ps->vel[i].x; py += ps->mass[i] * ps->vel[i].y; pz += ps->mass[i] * ps->vel[i].z;
        m += ps->mass[i];
        c++;
    }
    u[0] = m > 0 ? px / m : 0; u[1] = m > 0 ? py / m : 0; u[2] = m > 0 ? pz / m : 0;
    if (mtot) *mtot = m;
    if (cnt) *cnt = c;
}

/* species frame: shift species s so that its mean velocity is u again (exact momentum conservation) */
static void restore_mean(ParticleSystem *ps, int s, const double u[3])
{
    double now[3];
    species_mean(ps, s, now, NULL, NULL);
    const double d0 = now[0] - u[0], d1 = now[1] - u[1], d2 = now[2] - u[2];
    for (int i = 0; i < ps->n; i++) {
        if (ps->species_id[i] != s) continue;
        ps->vel[i].x -= d0; ps->vel[i].y -= d1; ps->vel[i].z -= d2;
    }
}

static double nhc_energy(const SimParams *p)
{
    if (p->thermostat_type != 3) return 0.0;
    const int M = p->thermostat_nhc_chain;
    double e = 0.0;
    for (int s = 0; s < p->num_species; s++) {
        const double T = p->species[s].temperature;
        if (T <= 0.0 || g_dof[s] <= 0.0) continue;
        for (int k = 0; k < M; k++) e += 0.5 * g_Q[s][k] * g_v[s][k] * g_v[s][k];
        e += g_dof[s] * T * g_xi[s][0];
        for (int k = 1; k < M; k++) e += T * g_xi[s][k];
    }
    return e;
}

int thermo_init(const SimParams *p, const ParticleSystem *ps, const char *data_dir, int append)
{
    g_on = 0;
    if (p->thermostat_type == 0 || p->thermostat_steps <= 0) return 0;
    if (p->start_step >= p->thermostat_steps) return 0;     /* a continuation after the thermostat */
    const int n = ps->n, ns = p->num_species, M = p->thermostat_nhc_chain;
    /* plasma period of species 0 (code units), as posopt: omega_p^2 = 4 pi n gamma Z0^2 / m0 */
    double z0 = p->species[0].charge, m0 = p->species[0].mass;
    for (int i = 0; i < n; i++) if (ps->species_id[i] == 0) { z0 = ps->charge[i]; m0 = ps->mass[i]; break; }
    const double nd = n / md_box_volume(p->box_length);   /* md-sim-84 */
    g_tp = 2.0 * M_PI / sqrt(4.0 * M_PI * nd * p->gamma * z0 * z0 / m0);
    g_tau = p->thermostat_tau * g_tp;
    const double sc = p->temperature_report_scale > 0.0 ? p->temperature_report_scale : 1.0;

    memset(g_xi, 0, sizeof(g_xi)); memset(g_v, 0, sizeof(g_v)); memset(g_Q, 0, sizeof(g_Q));
    for (int s = 0; s < ns; s++) {
        double u[3]; int c;
        species_mean(ps, s, u, NULL, &c);
        g_dof[s] = p->thermostat_frame == 0 ? 3.0 * (c - 1) : 3.0 * c;
        const double T = p->species[s].temperature, w = g_tau / (2.0 * M_PI);
        for (int k = 0; k < M; k++) g_Q[s][k] = (k == 0 ? g_dof[s] : 1.0) * T * w * w;
    }
    if (p->thermostat_type == 3 && p->thermostat_nhc_nstate > 0) {
        if (p->thermostat_nhc_nstate != 2 * ns * M) {
            fprintf(stderr, "Error: thermostat_nhc_state has %d values, expected %d (2 x %d species x chain %d)\n",
                    p->thermostat_nhc_nstate, 2 * ns * M, ns, M);
            return -1;
        }
        for (int s = 0; s < ns; s++)
            for (int k = 0; k < M; k++) {
                g_xi[s][k] = p->thermostat_nhc_state[(s * M + k) * 2];
                g_v[s][k]  = p->thermostat_nhc_state[(s * M + k) * 2 + 1];
            }
    }
    g_on = 1;

    printf("Thermostat: %s per species, frame=%s, tau = %.4g t_p = %.6g (t_p = %.6g), GLOBAL steps <= %d; T =",
           type_name(p->thermostat_type), p->thermostat_frame ? "lab" : "species", p->thermostat_tau, g_tau, g_tp,
           p->thermostat_steps);
    for (int s = 0; s < ns; s++) printf(" %g", sc * p->species[s].temperature);
    if (p->thermostat_type == 1) printf("; redraw probability per step %.4g", -expm1(-p->dt / g_tau));
    if (p->thermostat_type == 2) printf("; c = exp(-dt/tau) = %.8g", exp(-p->dt / g_tau));
    if (p->thermostat_type == 3) printf("; chain %d%s", M, p->thermostat_nhc_nstate ? " (state from restart.in)" : "");
    printf("\n");
    /* md-sim-78: a chain (M >= 2) cannot hold a two-temperature steady state (docs/THERMOSTAT.txt 9) */
    if (p->thermostat_type == 3 && M >= 2) {
        double tmin = 0.0, tmax = 0.0;
        int first = 1;
        for (int s = 0; s < ns; s++) {
            const double T = p->species[s].temperature;
            if (T <= 0.0) continue;
            if (first) { tmin = tmax = T; first = 0; }
            if (T < tmin) tmin = T;
            if (T > tmax) tmax = T;
        }
        if (!first && tmax > tmin * (1.0 + 1e-12))
            printf("Warning: thermostat_nhc_chain=%d with different species temperatures. In a two-temperature steady state the\n"
                   "         first thermostat velocity stays nonzero (it carries the heat flow), the chain variables behind it grow\n"
                   "         without bound, the species temperatures drift toward each other and, at large N, the extended energy is\n"
                   "         no longer conserved. Use thermostat_nhc_chain=1 for a two-temperature preparation. docs/THERMOSTAT.txt 9\n", M);
    }

    char path[1200];
    snprintf(path, sizeof(path), "%s/thermostat.csv", data_dir);
    g_f = fopen(path, append ? "a" : "w");
    if (!g_f) { fprintf(stderr, "Error: cannot open %s\n", path); return -1; }
    if (!append) {
        fprintf(g_f, "step,time");
        for (int s = 0; s < ns; s++) fprintf(g_f, ",T_species%d", s);
        fprintf(g_f, ",E_thermostat\n");
    }
    return 0;
}

/* Nose-Hoover chain for one species over time h (Martyna, Tuckerman, Klein 1996; Suzuki-Yoshida order 4,
 * one sub-step); k2 = sum m w^2 of the species; returns the velocity scale factor */
static double nhc_propagate(int s, int M, double T, double k2, double h)
{
    static const double w1 = 1.3512071919596578;    /* 1 / (2 - 2^(1/3)) */
    const double wsy[3] = { w1, 1.0 - 2.0 * w1, w1 };
    double *v = g_v[s], *xi = g_xi[s], *Q = g_Q[s], g = g_dof[s], scale = 1.0;
    for (int a = 0; a < 3; a++) {
        const double d = wsy[a] * h;
        double G;
        /* thermostat velocities, from the end of the chain */
        G = (M == 1) ? (k2 - g * T) / Q[0] : (Q[M - 2] * v[M - 2] * v[M - 2] - T) / Q[M - 1];
        v[M - 1] += 0.5 * d * G;
        for (int k = M - 2; k >= 0; k--) {
            const double e = exp(-0.25 * d * v[k + 1]);
            G = (k == 0) ? (k2 - g * T) / Q[0] : (Q[k - 1] * v[k - 1] * v[k - 1] - T) / Q[k];
            v[k] = (v[k] * e + 0.5 * d * G) * e;
        }
        /* particle velocities and thermostat positions */
        const double f = exp(-d * v[0]);
        scale *= f;
        k2 *= f * f;
        for (int k = 0; k < M; k++) xi[k] += d * v[k];
        /* thermostat velocities, from the start of the chain */
        for (int k = 0; k < M - 1; k++) {
            const double e = exp(-0.25 * d * v[k + 1]);
            G = (k == 0) ? (k2 - g * T) / Q[0] : (Q[k - 1] * v[k - 1] * v[k - 1] - T) / Q[k];
            v[k] = (v[k] * e + 0.5 * d * G) * e;
        }
        G = (M == 1) ? (k2 - g * T) / Q[0] : (Q[M - 2] * v[M - 2] * v[M - 2] - T) / Q[M - 1];
        v[M - 1] += 0.5 * d * G;
    }
    return scale;
}

void thermo_apply(const SimParams *p, ParticleSystem *ps, long g)
{
    if (!g_on || g > p->thermostat_steps) return;
    const int ns = p->num_species, n = ps->n, lab = p->thermostat_frame == 1;
    const uint64_t sk = step_key(p, g);
    const double pa = -expm1(-p->dt / g_tau), c = exp(-p->dt / g_tau), c2 = sqrt(-expm1(-2.0 * p->dt / g_tau));
    for (int s = 0; s < ns; s++) {
        const double T = p->species[s].temperature;
        if (T <= 0.0) continue;
        double u[3] = { 0, 0, 0 };
        int ncnt = 0;
        if (!lab) species_mean(ps, s, u, NULL, &ncnt);
        /* Andersen in the species frame: the recentring after k redraws removes on average
         * k (N_s - k) / (N_s^2 (N_s - 1)) of a particle's share; drawing with variance
         * T/m (1 + (N_s - k) / (N_s (N_s - 1))) keeps <sum m w^2> = 3 (N_s - 1) T exactly
         * (without it the species temperature settles 1/N_s low; docs/THERMOSTAT.txt) */
        double afac = 1.0;
        if (p->thermostat_type == 1 && !lab && ncnt > 1) {
            int kr = 0;
            for (int i = 0; i < n; i++)
                if (ps->species_id[i] == s && u01(part_key(sk, i), 0) < pa) kr++;
            afac = sqrt(1.0 + (double)(ncnt - kr) / ((double)ncnt * (ncnt - 1)));
        }
        if (p->thermostat_type == 1 || p->thermostat_type == 2) {
            for (int i = 0; i < n; i++) {
                if (ps->species_id[i] != s) continue;
                const uint64_t k = part_key(sk, i);
                const double sd = sqrt(T / ps->mass[i]) * (p->thermostat_type == 1 ? afac : 1.0);
                Vec3 *v = &ps->vel[i];
                if (p->thermostat_type == 1) {          /* Andersen: redraw with probability 1 - exp(-dt/tau) */
                    if (u01(k, 0) >= pa) continue;
                    v->x = u[0] + sd * gauss(k, 1); v->y = u[1] + sd * gauss(k, 3); v->z = u[2] + sd * gauss(k, 5);
                } else {                                 /* Langevin O step: w <- c w + sqrt(1 - c^2) sd xi */
                    v->x = u[0] + c * (v->x - u[0]) + c2 * sd * gauss(k, 1);
                    v->y = u[1] + c * (v->y - u[1]) + c2 * sd * gauss(k, 3);
                    v->z = u[2] + c * (v->z - u[2]) + c2 * sd * gauss(k, 5);
                }
            }
            if (!lab) restore_mean(ps, s, u);
        } else if (p->thermostat_type == 3) {
            double k2 = 0.0;
            for (int i = 0; i < n; i++) {
                if (ps->species_id[i] != s) continue;
                const double wx = ps->vel[i].x - u[0], wy = ps->vel[i].y - u[1], wz = ps->vel[i].z - u[2];
                k2 += ps->mass[i] * (wx * wx + wy * wy + wz * wz);
            }
            if (g_dof[s] <= 0.0 || k2 <= 0.0) continue;
            const double f = nhc_propagate(s, p->thermostat_nhc_chain, T, k2, p->dt);
            for (int i = 0; i < n; i++) {
                if (ps->species_id[i] != s) continue;
                ps->vel[i].x = u[0] + f * (ps->vel[i].x - u[0]);
                ps->vel[i].y = u[1] + f * (ps->vel[i].y - u[1]);
                ps->vel[i].z = u[2] + f * (ps->vel[i].z - u[2]);
            }
        }
    }
    if (g_f && p->output_interval > 0 && (g % p->output_interval == 0 || g == p->thermostat_steps)) {
        const double sc = p->temperature_report_scale > 0.0 ? p->temperature_report_scale : 1.0;
        fprintf(g_f, "%ld,%.6f", g, g * p->dt);
        for (int s = 0; s < ns; s++) fprintf(g_f, ",%.10e", sc * compute_species_temperature(ps, s));
        fprintf(g_f, ",%.17g\n", nhc_energy(p));
        fflush(g_f);
    }
}

void thermo_restart_lines(const SimParams *p, FILE *f, long g)
{
    if (!g_on || p->thermostat_type != 3 || g >= p->thermostat_steps) return;
    const int M = p->thermostat_nhc_chain;
    fprintf(f, "thermostat_nhc_state=");
    for (int s = 0; s < p->num_species; s++)
        for (int k = 0; k < M; k++)
            fprintf(f, "%s%.17g,%.17g", (s == 0 && k == 0) ? "" : ",", g_xi[s][k], g_v[s][k]);
    fprintf(f, "\n");
}

void thermo_sync(void)
{
    if (g_f) { fflush(g_f); fsync(fileno(g_f)); }
}

void thermo_close(void)
{
    if (g_f) fclose(g_f);
    g_f = NULL;
    /* g_on and the NHC state stay: the stop path writes restart.in after the files are closed */
}
