/* md-sim-72: initial position optimization (include/posopt.h, docs/POSOPT.txt). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "posopt.h"
#include "moments.h"
#include "energy.h"
#include "init.h"
#include "io.h"
#include "rundir.h"
#include "dump.h"
#include "hmoments.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---- deterministic random numbers (splitmix64; the same on every platform and every MPI rank) ---- */
static unsigned long long g_rs = 0;
static unsigned long long sm64(void)
{
    unsigned long long z = (g_rs += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double unif(void) { return ((sm64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }   /* (0,1) */
static double gauss(void) { return sqrt(-2.0 * log(unif())) * cos(2.0 * M_PI * unif()); }

/* ---- per-species helpers ---- */
static double species_kinetic(const ParticleSystem *ps, int s)
{
    double k = 0.0;
    for (int i = 0; i < ps->n; i++)
        if (ps->species_id[i] == s)
            k += 0.5 * ps->mass[i] * (ps->vel[i].x * ps->vel[i].x + ps->vel[i].y * ps->vel[i].y + ps->vel[i].z * ps->vel[i].z);
    return k;
}

/* scale the random velocities of every species (about its own mean) to the hold temperature; returns the
 * change of the total kinetic energy (= the energy taken out of / put into the system) */
static double scale_to(ParticleSystem *ps, int ns, const double *T)
{
    double dk = 0.0;
    for (int s = 0; s < ns; s++) {
        double now = compute_species_temperature(ps, s);
        if (T[s] <= 0.0 || now <= 0.0) continue;
        double k0 = species_kinetic(ps, s);
        Vec3 u = compute_species_mean_velocity(ps, s);
        double lam = sqrt(T[s] / now);
        for (int i = 0; i < ps->n; i++) {
            if (ps->species_id[i] != s) continue;
            ps->vel[i].x = u.x + lam * (ps->vel[i].x - u.x);
            ps->vel[i].y = u.y + lam * (ps->vel[i].y - u.y);
            ps->vel[i].z = u.z + lam * (ps->vel[i].z - u.z);
        }
        dk += species_kinetic(ps, s) - k0;
    }
    return dk;
}

/* fresh Maxwellian velocities of every species at temperature T[s], species mean velocity exactly 0: Gaussian draws, whitened (sample mean 0 and sample covariance exactly I per species), then
 * w = sqrt(T/m) xi, the mass-weighted mean removed and the temperature set exactly */
static int reassign(ParticleSystem *ps, int ns, const double *T)
{
    for (int s = 0; s < ns; s++) {
        int ms = 0;
        for (int i = 0; i < ps->n; i++) ms += ps->species_id[i] == s;
        if (ms == 0) continue;
        const Vec3 u = { 0.0, 0.0, 0.0 };   /* no species flow during the optimization; drifts come at the release */
        double *xi = malloc(sizeof(double) * 3 * ms);
        if (!xi) return -1;
        for (int k = 0; k < 3 * ms; k++) xi[k] = gauss();
        if (ms >= 10) {
            double m[3] = {0, 0, 0}, c[3][3] = {{0}};
            for (int k = 0; k < ms; k++) for (int a = 0; a < 3; a++) m[a] += xi[3 * k + a] / ms;
            for (int k = 0; k < ms; k++) {
                for (int a = 0; a < 3; a++) xi[3 * k + a] -= m[a];
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) c[a][b] += xi[3 * k + a] * xi[3 * k + b] / ms;
            }
            /* Cholesky c = L L^T, then xi <- L^{-1} xi (forward substitution) */
            double L[3][3] = {{0}};
            for (int a = 0; a < 3; a++)
                for (int b = 0; b <= a; b++) {
                    double v = c[a][b];
                    for (int k = 0; k < b; k++) v -= L[a][k] * L[b][k];
                    L[a][b] = (a == b) ? sqrt(v) : v / L[b][b];
                }
            for (int k = 0; k < ms; k++) {
                double *x = xi + 3 * k;
                x[0] = x[0] / L[0][0];
                x[1] = (x[1] - L[1][0] * x[0]) / L[1][1];
                x[2] = (x[2] - L[2][0] * x[0] - L[2][1] * x[1]) / L[2][2];
            }
        }
        int k = 0;
        for (int i = 0; i < ps->n; i++) {
            if (ps->species_id[i] != s) continue;
            double sg = sqrt(T[s] / ps->mass[i]);
            ps->vel[i].x = u.x + sg * xi[3 * k];
            ps->vel[i].y = u.y + sg * xi[3 * k + 1];
            ps->vel[i].z = u.z + sg * xi[3 * k + 2];
            k++;
        }
        free(xi);
        /* exact mean (mass-weighted; unequal masses inside a species) and exact temperature */
        Vec3 u2 = compute_species_mean_velocity(ps, s);
        for (int i = 0; i < ps->n; i++)
            if (ps->species_id[i] == s) {
                ps->vel[i].x += u.x - u2.x; ps->vel[i].y += u.y - u2.y; ps->vel[i].z += u.z - u2.z;
            }
        double now = compute_species_temperature(ps, s), lam = sqrt(T[s] / now);
        for (int i = 0; i < ps->n; i++)
            if (ps->species_id[i] == s) {
                ps->vel[i].x = u.x + lam * (ps->vel[i].x - u.x);
                ps->vel[i].y = u.y + lam * (ps->vel[i].y - u.y);
                ps->vel[i].z = u.z + lam * (ps->vel[i].z - u.z);
            }
    }
    return 0;
}

/* least-squares slope b of y(t) and its standard error (residual scatter; the samples are correlated,
 * so the true error is larger and the test below is the stricter for it) */
static void fit_slope(const double *t, const double *y, int n, double *b, double *se)
{
    double tm = 0.0, ym = 0.0;
    for (int i = 0; i < n; i++) { tm += t[i] / n; ym += y[i] / n; }
    double stt = 0.0, sty = 0.0;
    for (int i = 0; i < n; i++) { stt += (t[i] - tm) * (t[i] - tm); sty += (t[i] - tm) * (y[i] - ym); }
    *b = sty / stt;
    double r2 = 0.0;
    for (int i = 0; i < n; i++) { double r = y[i] - ym - *b * (t[i] - tm); r2 += r * r; }
    *se = sqrt(r2 / (n - 2) / stt);
}

/* md-sim-73: species moments m^{02}, m^{03}, m^{04} (random frame, docs/MOMENTS_AND_VEL_DIST.txt)
 * at the end of a posopt.csv row -- the velocity scaling of stage 1 makes the hot species non-Maxwellian */
static void moments_cols(FILE *f, const ParticleSystem *ps, int ns, double L, double *kfrac_max)
{
    for (int s = 0; s < ns; s++)
        for (int k = 2; k <= 4; k++) {
            double m = NAN;
            if (hm_compute(ps, s, 0, 0, k, &m, NULL, NULL) <= 0) m = NAN;
            fprintf(f, ",%.6e", m);
        }
    /* md-sim-74:
     *  Kmax_ratio_s: largest single-particle random kinetic energy / the species' random kinetic energy, divided
     *                by its Maxwell value (ln N_s + 1) / (1.5 N_s) (the largest of N_s Maxwell energies is about
     *                (ln N_s + 1) T); ~1 for a Maxwellian, ~1e3 when one particle holds half the species' energy
     *                (the "flying ice cube" of long velocity scaling; N_s = 40960)
     *  Skmin_s     : species structure factor |sum_{i in s} exp(i k.r_i)|^2 / N_s at the three smallest k
     *                (2 pi / L along x, y, z), averaged; a two-species equilibrium mixture of equal charges
     *                gives ~ 1 - c_s; much larger = the species separate on the box scale */
    double kf_max = 0.0;
    for (int s = 0; s < ns; s++) {
        Vec3 u = compute_species_mean_velocity((ParticleSystem *)ps, s);
        double kt = 0.0, km = 0.0, sk = 0.0;
        double re[3] = {0, 0, 0}, im[3] = {0, 0, 0};
        int cnt = 0;
        const double q = 2.0 * M_PI / L;
        for (int i = 0; i < ps->n; i++) {
            if (ps->species_id[i] != s) continue;
            double wx = ps->vel[i].x - u.x, wy = ps->vel[i].y - u.y, wz = ps->vel[i].z - u.z;
            double e = 0.5 * ps->mass[i] * (wx * wx + wy * wy + wz * wz);
            kt += e; if (e > km) km = e;
            const double r[3] = { ps->pos[i].x, ps->pos[i].y, ps->pos[i].z };
            for (int a = 0; a < 3; a++) { re[a] += cos(q * r[a]); im[a] += sin(q * r[a]); }
            cnt++;
        }
        for (int a = 0; a < 3; a++) sk += (re[a] * re[a] + im[a] * im[a]) / (3.0 * (cnt > 0 ? cnt : 1));
        const double kf = (kt > 0.0 && cnt > 1) ? km / kt * 1.5 * cnt / (log((double)cnt) + 1.0) : NAN;
        if (kf > kf_max) kf_max = kf;
        fprintf(f, ",%.6e,%.6e", kf, cnt > 0 ? sk : NAN);
    }
    if (kfrac_max) *kfrac_max = kf_max;
    fprintf(f, "\n");
}

static int get(const PosoptOps *o, ParticleSystem *ps) { return o->get ? o->get(o->ctx, ps) : 0; }
static int put(const PosoptOps *o, ParticleSystem *ps) { return o->put ? o->put(o->ctx, ps) : 0; }

int posopt_run(SimParams *p, ParticleSystem *ps, const PosoptOps *o, const char *data_dir)
{
    const int ns = p->num_species, n = ps->n;
    const double sc = p->temperature_report_scale;
    double Thold[8] = {0}, Tfin[8] = {0};
    int cnt[8] = {0};
    for (int i = 0; i < n; i++) if (ps->species_id[i] >= 0 && ps->species_id[i] < ns) cnt[ps->species_id[i]]++;
    double tbar = 0.0;
    for (int s = 0; s < ns; s++) {
        if (cnt[s] > 0 && p->species[s].temperature <= 0.0) {
            fprintf(stderr, "Error: posopt needs species%d_temperature > 0 (the temperature it holds and releases at)\n", s);
            return -1;
        }
        Tfin[s] = p->species[s].temperature;
        tbar += cnt[s] * Tfin[s] / n;
    }
    for (int s = 0; s < ns; s++)
        Thold[s] = p->posopt == 1 ? Tfin[s] : (p->posopt_temperature > 0.0 ? p->posopt_temperature / sc : tbar);

    /* plasma period of species 0 (code units): omega_p^2 = 4 pi n gamma Z0^2 / m0 */
    double z0 = p->species[0].charge, m0 = p->species[0].mass;
    for (int i = 0; i < n; i++) if (ps->species_id[i] == 0) { z0 = ps->charge[i]; m0 = ps->mass[i]; break; }
    const double nd = n / (p->box_length * p->box_length * p->box_length);
    const double wp = sqrt(4.0 * M_PI * nd * p->gamma * z0 * z0 / m0), tp = 2.0 * M_PI / wp;
    const int st_tp = (int)ceil(tp / p->dt);                         /* steps per plasma period */
    int sample = (int)ceil(p->posopt_sample * tp / p->dt); if (sample < 1) sample = 1;
    const int nwin = (int)ceil(p->posopt_window * tp / p->dt / sample) + 1;
    const long max1 = (long)ceil(p->posopt_scale_max * tp / p->dt);
    const long min1 = (long)ceil(p->posopt_scale_min * tp / p->dt);
    int cyc = (int)ceil(p->posopt_cycle * tp / p->dt); if (cyc < 1) cyc = 1;

    printf("Position optimization (posopt=%s, Jo et al. PoP 32, 053902 (2025); docs/POSOPT.txt)\n",
           p->posopt == 1 ? "two_temp" : "one_temp");
    printf("  plasma period t_p = %.6g (%d steps); hold T =", tp, st_tp);
    for (int s = 0; s < ns; s++) printf(" %.6g", sc * Thold[s]);
    printf(" ; release T =");
    for (int s = 0; s < ns; s++) printf(" %.6g", sc * Tfin[s]);
    printf("\n  stage 1: scaling every step, U sampled every %d steps, slope over %.3g t_p, |slope| < %.3g s.e., %.3g to %.3g t_p,"
           " ends if the fastest particle exceeds %.3g x its Maxwell share\n",
           sample, p->posopt_window, p->posopt_z, p->posopt_scale_min, p->posopt_scale_max, p->posopt_kmax_ratio);
    printf("  stage 2: reassignment every %d steps (%.3g t_p), %d to %d cycles, |mean dT/T| < %.3g s.e. over the last %d\n",
           cyc, p->posopt_cycle, p->posopt_cycles_min, p->posopt_cycles_max, p->posopt_z, p->posopt_cycles_min);

    char path[1200];
    snprintf(path, sizeof(path), "%s/posopt.csv", data_dir);
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "Error: cannot write %s\n", path); return -1; }
    fprintf(f, "stage,t,t_over_tp,U_per_particle,T_total");
    for (int s = 0; s < ns; s++) fprintf(f, ",T_species%d", s);
    fprintf(f, ",slope_U_per_tp,slope_se,dT_over_T");
    for (int s = 0; s < ns; s++) fprintf(f, ",M02_s%d,M03_s%d,M04_s%d", s, s, s);
    for (int s = 0; s < ns; s++) fprintf(f, ",Kmax_ratio_s%d,Skmin_s%d", s, s);
    fprintf(f, "\n");
    g_rs = 0x5851F42D4C957F2DULL ^ ((unsigned long long)p->random_seed * 0x9E3779B97F4A7C15ULL);

    /* ---- stage 1 ---- */
    if (get(o, ps)) goto fail;
    scale_to(ps, ns, Thold);
    if (put(o, ps)) goto fail;
    double U = 0.0;
    if (o->potential(o->ctx, ps, &U)) goto fail;
    double E = compute_kinetic_energy(ps) + U;
    const double U0 = U;
    const int cap = (int)(max1 / sample) + 2;
    double *ts = malloc(sizeof(double) * cap), *us = malloc(sizeof(double) * cap);
    if (!ts || !us) { free(ts); free(us); goto fail; }
    int ns1 = 0;
    ts[ns1] = 0.0; us[ns1++] = U;
    long k = 0;
    int done1 = 0;
    double b = NAN, se = NAN;
    while (!done1) {
        if (o->step(o->ctx)) { free(ts); free(us); goto fail; }
        k++;
        if (get(o, ps)) { free(ts); free(us); goto fail; }
        E += scale_to(ps, ns, Thold);
        if (put(o, ps)) { free(ts); free(us); goto fail; }
        if (k % sample == 0) {
            const double t = k * p->dt;
            U = E - compute_kinetic_energy(ps);     /* E changes only by the scaling (plus integration error) */
            ts[ns1] = t; us[ns1++] = U;
            b = se = NAN;
            if (ns1 >= nwin && nwin >= 3) {
                fit_slope(ts + ns1 - nwin, us + ns1 - nwin, nwin, &b, &se);
                if (k >= min1 && fabs(b) < p->posopt_z * se) done1 = 1;
            }
            fprintf(f, "1,%.6f,%.4f,%.10e,%.10e", t, t / tp, sc * U / n, sc * compute_temperature(ps));
            for (int s = 0; s < ns; s++) fprintf(f, ",%.10e", sc * compute_species_temperature(ps, s));
            fprintf(f, ",%.6e,%.6e,nan", sc * b * tp / n, sc * se * tp / n);
            double kfm = 0.0;
            moments_cols(f, ps, ns, p->box_length, &kfm);
            /* not before one window: the random start itself throws a few fast particles out of close pairs */
            if (!done1 && ns1 >= nwin && p->posopt_kmax_ratio > 0.0 && kfm > p->posopt_kmax_ratio) {
                printf("  stage 1: the fastest particle has %.3g times the Maxwell share of its species' kinetic energy\n"
                       "           (> posopt_kmax_ratio = %.3g): the scaling is feeding single particles (flying ice cube);"
                       " stage 1 ends here\n", kfm, p->posopt_kmax_ratio);
                done1 = 3;
            }
            if (k >= max1 && !done1) {
                printf("  stage 1: reached posopt_scale_max = %.3g t_p without a flat U (slope %.3g +- %.3g per t_p per particle)\n",
                       p->posopt_scale_max, sc * b * tp / n, sc * se * tp / n);
                done1 = 2;
            }
            if (o->stop && o->stop(o->ctx)) {
                fprintf(stderr, "Error: stop requested during the position optimization (stage 1, t = %.4g); it cannot be "
                                "continued -- give it a job of its own (num_steps=0) or a longer wall_limit\n", t);
                free(ts); free(us); fclose(f); return -1;
            }
        }
    }
    const double t1 = k * p->dt;
    printf("  stage 1 done at t = %.4g (%.3g t_p): U/N %.6g -> %.6g, slope %.3g +- %.3g per t_p per particle (reported units)%s\n",
           t1, t1 / tp, sc * U0 / n, sc * U / n, sc * b * tp / n, sc * se * tp / n,
           done1 == 2 ? "  [max reached]" : done1 == 3 ? "  [flying ice cube guard]" : "");
    free(ts); free(us);
    run_info_note("posopt           %s, stage 1 %.6g t_p (U/N %.8g -> %.8g, reported units)%s\n",
                  p->posopt == 1 ? "two_temp" : "one_temp", t1 / tp, sc * U0 / n, sc * U / n,
                  done1 == 2 ? " max reached" : done1 == 3 ? " ended by the flying ice cube guard" : "");

    /* ---- stage 2 ---- */
    double *dl = malloc(sizeof(double) * (p->posopt_cycles_max + 1));
    if (!dl) goto fail;
    int c = 0, done2 = p->posopt_cycles_max == 0 ? 4 : 0;   /* md-sim-74: posopt_cycles_max=0 -> no stage 2 */
    double mean = NAN, sem = NAN;
    while (!done2) {
        if (get(o, ps) || reassign(ps, ns, Thold) || put(o, ps)) { free(dl); goto fail; }
        const double T0 = compute_temperature(ps);
        for (int j = 0; j < cyc; j++) {
            if (o->step(o->ctx)) { free(dl); goto fail; }
            k++;
        }
        if (get(o, ps)) { free(dl); goto fail; }
        const double T1 = compute_temperature(ps);
        dl[c++] = T1 / T0 - 1.0;
        mean = sem = NAN;
        if (c >= p->posopt_cycles_min && p->posopt_cycles_min >= 2) {
            const int m = p->posopt_cycles_min;
            double a = 0.0, v = 0.0;
            for (int j = c - m; j < c; j++) a += dl[j] / m;
            for (int j = c - m; j < c; j++) v += (dl[j] - a) * (dl[j] - a) / (m - 1);
            mean = a; sem = sqrt(v / m);
            if (fabs(mean) < p->posopt_z * sem) done2 = 1;
        }
        if (o->potential(o->ctx, ps, &U)) { free(dl); goto fail; }
        const double t = k * p->dt;
        fprintf(f, "2,%.6f,%.4f,%.10e,%.10e", t, t / tp, sc * U / n, sc * T1);
        for (int s = 0; s < ns; s++) fprintf(f, ",%.10e", sc * compute_species_temperature(ps, s));
        fprintf(f, ",nan,nan,%.6e", dl[c - 1]);
        moments_cols(f, ps, ns, p->box_length, NULL);
        if (!done2 && c >= p->posopt_cycles_max) {
            printf("  stage 2: reached posopt_cycles_max = %d (mean dT/T %.3g +- %.3g over the last %d cycles)\n",
                   p->posopt_cycles_max, mean, sem, p->posopt_cycles_min);
            done2 = 2;
        }
        if (o->stop && o->stop(o->ctx)) {
            fprintf(stderr, "Error: stop requested during the position optimization (stage 2, t = %.4g); it cannot be "
                            "continued -- give it a job of its own (num_steps=0) or a longer wall_limit\n", t);
            free(dl); fclose(f); return -1;
        }
    }
    free(dl);
    const double t2 = k * p->dt;
    if (done2 == 4)
        printf("  stage 2 skipped (posopt_cycles_max=0): released right after stage 1 (the TR-MU P2r preparation)\n");
    else
        printf("  stage 2 done after %d cycles at t = %.4g (%.3g t_p): mean dT/T over the last %d cycles %.3g +- %.3g%s\n",
               c, t2, t2 / tp, p->posopt_cycles_min, mean, sem, done2 == 2 ? "  [max reached]" : "");
    if (done2 == 4)
        run_info_note("posopt           stage 2 skipped (posopt_cycles_max=0); %ld optimization steps in all\n", k);
    else
        run_info_note("posopt           stage 2 %d cycles of %.6g t_p, mean dT/T %.3g +- %.3g%s; %ld optimization steps in all\n",
                      c, p->posopt_cycle, mean, sem, done2 == 2 ? " max reached" : "", k);

    /* ---- release ---- */
    if (get(o, ps) || reassign(ps, ns, Tfin)) goto fail;
    {   /* stage 3 row: the released state (before the drifts) */
        const double t = k * p->dt;
        if (put(o, ps) || o->potential(o->ctx, ps, &U)) goto fail;
        fprintf(f, "3,%.6f,%.4f,%.10e,%.10e", t, t / tp, sc * U / n, sc * compute_temperature(ps));
        for (int s = 0; s < ns; s++) fprintf(f, ",%.10e", sc * compute_species_temperature(ps, s));
        fprintf(f, ",nan,nan,nan");
        moments_cols(f, ps, ns, p->box_length, NULL);
    }
    if (ensure_dir(p->dump_dir) != 0) goto fail;
    snprintf(path, sizeof(path), "%s/posopt_release.in", p->dump_dir);
    if (write_particles_file(path, ps) != 0) { fprintf(stderr, "Error: cannot write %s\n", path); goto fail; }
    printf("  released at the species temperatures (fresh whitened Maxwellians, no drift) -> %s\n", path);
    if (apply_species_drift(p, ps) > 0) {
        printf("  species drift added:");
        for (int s = 0; s < ns; s++) {
            Vec3 u = compute_species_mean_velocity(ps, s);
            printf(" [%d] (%+.6f, %+.6f, %+.6f)", s, u.x, u.y, u.z);
        }
        printf("\n");
    }
    if (put(o, ps)) goto fail;
    fclose(f);
    return 0;
fail:
    fclose(f);
    fprintf(stderr, "Error: position optimization failed\n");
    return -1;
}
