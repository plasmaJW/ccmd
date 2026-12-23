#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* md-sim-64: nftw, mkdtemp */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>
#include <unistd.h>
#include <fcntl.h>
#include "types.h"
#include "params.h"
#include "particle.h"
#include "io.h"
#include "init.h"
#include "force.h"
#include "integrate.h"
#include "moments.h"
#include "energy.h"
#include "dump.h"
#include "mode.h"
#include "rundir.h"
#include "posopt.h"
#include "hmoments.h"
#include "entropy.h"
#include "ewald.h"
#include "fmm.h"
#include "force_core.h"
#include "kmodes.h"   /* md-sim-84 */
#include "diag.h"
#include "species_power.h"
#include "thermo.h"   /* md-sim-76 */
#include "bfield.h"
#include <string.h>
#include <signal.h>
#include <ftw.h>
#include <sys/stat.h>
#include "mpi_layer.h"

#ifdef MD_HAVE_CUDA
#include "gpu_ctx.h"
#include "gpu_force.h"
#include "gpu_integrate.h"
#include "gpu_ewald.h"
#include "gpu_fmm.h"
#include "gpu_multi.h"
#include "../src/fmm_gpu_tables.h"
#endif

/* Both backends follow the same shape:
 *
 *     compute the initial force once
 *     for step = 0 .. num_steps:
 *         if output step: bring the state to the host, write diagnostics
 *         if step < num_steps: advance one step
 *
 * and write through the same emit_output(), so a CPU run and a GPU run of
 * the same input produce byte-compatible CSVs that can be diffed directly.
 *
 * The GPU path keeps positions, velocities and forces resident on the device
 * and copies them out only at output steps. Potential energy for the energy
 * column is computed on the device too -- doing it on the host would be an
 * O(N^2) CPU pass per output, which at N = 65536 costs more than the entire
 * GPU step it is reporting on.
 */

static double wall_seconds(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

/* ---- chained runs (wall_limit / signals / continue_run) -------------------
 * md-sim-49: every CSV cadence (output, moments, VACF, g(r), dumps, thermostat)
 * follows the GLOBAL step, so a stop or periodic checkpoint can be taken at ANY
 * step. Before, stops were allowed only every lcm(output_interval,
 * moment_interval) steps, which for independently rounded intervals could be
 * tens of minutes: a window job then ran past its Slurm limit (GH200 cluster, 2026-11-13). A row at the stop step is written
 * only if that step is on the grid, and the continuation never writes its
 * step 0 (the previous segment wrote it if it was due). */
static volatile sig_atomic_t g_stop_signal = 0;
static void on_stop_signal(int sig) { g_stop_signal = sig; }
static int    g_append = 0;          /* continue_run segment appending to existing CSVs */
static int    g_stop_gstep = -1;     /* global step of an early stop, -1 = none */
static char   g_stop_ckpt[768];
static double g_energy0 = 0.0;
static double g_run_start;
static double wall_seconds(void);

/* md-sim-51: test hook. MD_TEST_STOP_EVERY=k in the environment stops the run (exactly as a wall_limit
 * stop: checkpoint, restart.in, exit 3) at every global step that is a multiple of k. The chain tests use
 * it so that the number of segments does not depend on the machine: with md-sim-49 a stop can fall on
 * any step, and on a GPU the start-up (CUDA context, FMM tune) alone can exceed a tiny wall_limit, so
 * every segment then made a single step (4090, 11/13: "chain did not finish"). */
static int test_stop_every(void)
{
    static int every = -1;
    if (every < 0) {
        const char *e = getenv("MD_TEST_STOP_EVERY");
        every = (e && atoi(e) > 0) ? atoi(e) : 0;
        if (every) printf("MD_TEST_STOP_EVERY=%d: test stops at every multiple of %d steps\n", every, every);
    }
    return every;
}

static int g_test_stop = 0;

/* md-sim-64: with several MPI ranks the decision is collective -- a signal on any rank, the test hook
 * (the same on every rank) or rank 0's wall clock -- so that all ranks stop at the same step. */
static int stop_due(const SimParams *p, int step)
{
    if (step <= 0 || step >= p->num_steps) return 0;
    int s = 0;
    if (g_stop_signal) s = 1;
    else {
        int k = test_stop_every();
        if (k > 0 && (p->start_step + step) % k == 0) { g_test_stop = 1; s = 1; }
        else if (md_mpi_rank() == 0)
            s = p->wall_limit > 0.0 && wall_seconds() - g_run_start > p->wall_limit;
    }
    return md_mpi_size() > 1 ? md_mpi_max_int(s) : s;
}

static int write_stop_checkpoint(const SimParams *p, const ParticleSystem *ps, int step)
{
    g_stop_gstep = p->start_step + step;
    if (write_checkpoint(p->dump_dir, g_stop_gstep, ps, g_stop_ckpt, sizeof(g_stop_ckpt)) != 0) return -1;
    printf("  stop requested (%s) at step %d: checkpoint -> %s\n",
           g_stop_signal ? "signal" : g_test_stop ? "test_stop" : "wall_limit", g_stop_gstep, g_stop_ckpt);
    return 0;
}

/* ---- periodic (rolling) checkpoint, md-sim-39 ------------------------------
 * A node failure kills the run without a signal, so wall_limit never fires and
 * no restart.in is written. With checkpoint_seconds > 0 the run writes, every that
 * many seconds of wall time (at the next step on the stop cadence), a checkpoint,
 * restart.in and status "incomplete ..." while it keeps going. The files are
 * fsync'ed so they survive the node. The previous periodic checkpoint of this
 * process is then deleted (unless it is also a regular dump_interval dump). A
 * continuation drops the CSV rows written after the checkpoint (truncate_csvs_after). */
static const char *g_input_file = NULL;
static double g_last_ckpt = 0.0;
static char   g_prev_periodic[768] = "";
static FILE  *g_out = NULL;
static int dump_due(const SimParams *p, int step);

static int periodic_due(const SimParams *p, int step)
{
    if (p->checkpoint_seconds <= 0.0) return 0;
    if (step <= 0 || step >= p->num_steps) return 0;
    int d = md_mpi_rank() == 0 && wall_seconds() - g_last_ckpt >= p->checkpoint_seconds;
    return md_mpi_size() > 1 ? md_mpi_bcast_int(d) : d;    /* md-sim-64: rank 0's clock decides */
}

/* md-sim-64: every rank integrates the same state the same way; at every output step check that it is
 * still the same (potential energy and a sum over positions and velocities, bit patterns) */
static int mpi_check_same(const ParticleSystem *ps, int step, double pe)
{
    if (md_mpi_size() <= 1) return 0;
    /* a hash of the bit patterns (a plain sum would lose a change in the last bit) */
    unsigned long long h = 1469598103934665603ULL;
    const unsigned long long *w = (const unsigned long long *)(const void *)ps->pos;
    for (size_t i = 0; i < 3 * (size_t)ps->n; i++) h = (h ^ w[i]) * 1099511628211ULL;
    w = (const unsigned long long *)(const void *)ps->vel;
    for (size_t i = 0; i < 3 * (size_t)ps->n; i++) h = (h ^ w[i]) * 1099511628211ULL;
    double hs;
    memcpy(&hs, &h, sizeof(hs));
    int a = md_mpi_same_double(pe), b = md_mpi_same_double(hs);
    if (a && b) return 0;
    fprintf(stderr, "Error: MPI rank %d: the ranks no longer hold the same state at step %d (%s differs); "
                    "all nodes need the same GPU model and the same binary (docs/MULTI_GPU.txt, stage C)\n",
            md_mpi_rank(), step, a ? "positions/velocities" : "potential energy");
    return -1;
}

static void fsync_file(FILE *f)
{
    if (!f) return;
    fflush(f);
    fsync(fileno(f));
}

static void fsync_path(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd >= 0) { fsync(fd); close(fd); }
}

static void drop_prev_periodic(const char *keep)
{
    if (g_prev_periodic[0] && (!keep || strcmp(g_prev_periodic, keep) != 0)) {
        if (remove(g_prev_periodic) == 0)
            printf("  removed previous periodic checkpoint %s\n", g_prev_periodic);
    }
    g_prev_periodic[0] = '\0';
}

static int write_periodic_checkpoint(const SimParams *p, const ParticleSystem *ps, int step)
{
    int gstep = p->start_step + step, last = p->start_step + p->num_steps;
    char ckpt[768], rpath[1200], st[160];
    if (write_checkpoint(p->dump_dir, gstep, ps, ckpt, sizeof(ckpt)) != 0) return -1;
    fsync_path(ckpt);
    fsync_file(g_out);
    hm_sync();
    en_sync();   /* md-sim-80 */
    diag_sync();
    thermo_sync();   /* md-sim-76 */
    bmom_sync();
    if (write_restart_input(p, g_input_file, ckpt, gstep, last - gstep, g_energy0, rpath, sizeof(rpath)) != 0)
        return -1;
    snprintf(st, sizeof(st), "incomplete %d %d (periodic checkpoint; the run was still going)", gstep, last);
    write_status(p, st);
    printf("  periodic checkpoint at step %d -> %s  (if the run dies: %s)\n", gstep, ckpt, rpath);
    drop_prev_periodic(ckpt);
    fflush(stdout);
    if (!dump_due(p, step)) {   /* a regular dump at this step is kept for good */
        strncpy(g_prev_periodic, ckpt, sizeof(g_prev_periodic) - 1);
        g_prev_periodic[sizeof(g_prev_periodic) - 1] = '\0';
    }
    g_last_ckpt = wall_seconds();
    return 0;
}

/* What one output step measured, kept for the progress line. */
typedef struct {
    double temperature;               /* reported convention (x temperature_report_scale) */
    double t_species[MAX_SPECIES];
    double energy, health;
} Diag;

/* md-sim-69: is the potential energy computed at this output row? (energy_interval on the global grid; the
 * last step always) */
static int energy_due(const SimParams *p, int step)
{
    return p->energy_interval <= 0 || (p->start_step + step) % p->energy_interval == 0 || step == p->num_steps;
}

/* pe = NAN: a row between energy steps (energy_interval); energy and health are written as nan */
static void emit_output(FILE *out, const SimParams *p, ParticleSystem *ps,
                        int step, double pe, double energy0, Diag *d)
{
    int global_step = p->start_step + step;   /* continues across restarts */
    double ke     = compute_kinetic_energy(ps);
    double energy = ke + pe;
    double health = isnan(pe) ? NAN : (ke > 0.0 && energy0 - pe > 0.0) ? sqrt((energy0 - pe) / ke) : -1.0;

    double temperature = compute_temperature(ps) * p->temperature_report_scale;
    Vec3   flux        = compute_mean_velocity(ps);
    write_step(out, global_step, global_step * p->dt, ps, temperature, flux,
               p->num_species, p->temperature_report_scale, energy, health);
    fflush(out);   /* so the CSV can be watched / plotted while the run is going */

    d->temperature = temperature;
    for (int s = 0; s < p->num_species && s < MAX_SPECIES; s++) {
        d->t_species[s] = p->temperature_report_scale * compute_species_temperature(ps, s);
    }
    d->energy = energy;
    d->health = health;
    bmom_write(p, ps, global_step, energy);   /* hb1; no-op unless bmom=on */
}

/* ---- md-sim-40 diagnostics glue (docs/SPECIES_ENERGY.txt) ---------------- */
typedef struct {
    double (*potential)(ParticleSystem *, double, double, double, double);
    const SimParams *p;
} CpuPotArg;

static int cpu_pot_masked(void *arg, ParticleSystem *ps, const double *q, double *u)
{
    CpuPotArg *a = (CpuPotArg *)arg;
    double *keep = ps->charge;
    ps->charge = (double *)q;
    *u = a->potential(ps, a->p->box_length, a->p->rmin2, a->p->rmax2, a->p->gamma);
    ps->charge = keep;
    return 0;
}

static double g_legacy_e0 = 0.0, g_legacy_vratio = 1.0;

/* species_energy row (and g(r) when due) at an output step; pe = full potential */
/* md-sim-79: ust_done = u_st already computed in one pass (gpu_potential_species), else NULL: masked calls */
static int diag_output(const SimParams *p, ParticleSystem *ps, int step, double pe, DiagPotFn pot, void *arg,
                       const double *ust_done)
{
    if (p->species_energy && p->num_species <= MAX_SPECIES) {
        double ust[MAX_SPECIES * MAX_SPECIES] = {0};
        if (ust_done) {
            for (int k = 0; k < p->num_species * p->num_species; k++) ust[k] = ust_done[k];
        } else if (p->num_species > 1) {
            if (diag_species_pe(p, ps, pot, arg, ust, pe) != 0) return -1;
        } else {
            ust[0] = pe;
        }
        diag_species_write(p, ps, p->start_step + step, pe, ust, g_legacy_vratio);
    }
    return 0;
}

#ifdef MD_HAVE_CUDA
/* md-sim-79: potential evaluations per energy row for the masked species_energy (1 for the energy line,
 * ns self masks, the pairs whose mask is not every particle) */
static int masked_calls_per_row(const SimParams *p, const ParticleSystem *ps)
{
    int ns = p->num_species, c = 1;
    if (!p->species_energy || ns < 2) return 1;
    int cnt[MAX_SPECIES] = {0};
    for (int i = 0; i < ps->n; i++) if (ps->species_id[i] >= 0 && ps->species_id[i] < ns) cnt[ps->species_id[i]]++;
    c += ns;
    for (int s = 0; s < ns; s++) for (int t = s + 1; t < ns; t++) if (cnt[s] + cnt[t] != ps->n) c++;
    return c;
}
#endif

/* per-species velocity-rescale thermostat (preparation); returns 1 if applied */
/* md-sim-77 (docs/PLASMA_OSCILLATION.txt): init_mode=random has S(k) = 1 at the longest wavelengths,
 * where an equilibrium plasma has S(k) ~ (k lambda_D)^2. The excess becomes a plasma oscillation at
 * k = 2 pi/L. When every species has the same Z/m (OCP-like) the long-wavelength charge current is
 * proportional to the total momentum, collisions cannot damp it, and a rescale / NHC thermostat (one
 * factor per species) keeps it: a kinetic anisotropy ~1e-3 T at N 1e5 (docs/PLASMA_OSCILLATION.txt).
 * One line at the start when that combination is used; nothing changes in the run. */
static void plasma_oscillation_note(const SimParams *p)
{
    if (p->init_mode != INIT_RANDOM_MAXWELLIAN || p->posopt || p->yukawa_kappa > 0.0) return;
    if (p->thermostat_steps > 0 && (p->thermostat_type == 1 || p->thermostat_type == 2)) return;
    if (p->box_aspect > 1) {   /* md-sim-85: seen in the md-sim-84 GPU test also with different Z/m (masses 1, 4) */
        printf("Note: box_aspect=%d with init_mode=random: the unscreened longest z modes start large plasma oscillations "
               "(pressure anisotropy, kmodes noise; md-sim-84 test: A up to 0.2 over 24 t0). For equilibrium properties "
               "start from a tiled cube dump (tools/tile_state.py) or use thermostat_type=langevin first "
               "(docs/BOX_ASPECT.txt).\n", p->box_aspect);
        return;
    }
    double zm = 0.0, ld2inv = 0.0, ntot = 0.0;
    int first = 1;
    for (int s = 0; s < p->num_species; s++) {
        const SpeciesParams *sp = &p->species[s];
        if (sp->count <= 0 || sp->charge == 0.0) continue;
        if (sp->temperature <= 0.0 || sp->mass <= 0.0) return;
        const double r = sp->charge / sp->mass;
        if (first) { zm = r; first = 0; }
        else if (fabs(r - zm) > 1e-9 * fabs(zm)) return;     /* Z/m differ: inter-species friction damps it */
        ntot += sp->count;
    }
    if (first || p->box_length <= 0.0) return;
    const double V = md_box_volume(p->box_length);   /* md-sim-84 */
    for (int s = 0; s < p->num_species; s++) {
        const SpeciesParams *sp = &p->species[s];
        if (sp->count <= 0 || sp->charge == 0.0) continue;
        ld2inv += 4.0 * M_PI * p->gamma * (sp->count / V) * sp->charge * sp->charge / sp->temperature;
    }
    if (ld2inv <= 0.0) return;
    const double kl = 2.0 * M_PI / md_box_lz(p->box_length) / sqrt(ld2inv);   /* md-sim-84: longest along z */
    if (kl >= 0.3) return;
    const char *how = p->thermostat_steps <= 0 ? "a run without a thermostat"
                    : p->thermostat_type == 3 ? "the nhc thermostat (one factor per species)"
                    : "the rescale thermostat (one factor per species)";
    printf("Note: init_mode=random gives the longest wavelength (k = 2 pi/L, k lambda_D = %.3f) about 1/(k lambda_D)^2 = %.0f\n"
           "      times its equilibrium potential energy. With one Z/m for all particles the resulting plasma oscillation\n"
           "      hardly decays, and %s keeps it (about 1e-3 T of kinetic anisotropy at N 1e5).\n"
           "      For equilibrium work prepare with thermostat_type=langevin (or andersen), or start from an equilibrated\n"
           "      dump; check with tools/analysis/modes_check.py. docs/PLASMA_OSCILLATION.txt\n",
           kl, 1.0 / (kl * kl), how);
    (void)ntot;
}

static int thermostat_due(const SimParams *p, int step)
{
    int g = p->start_step + step;   /* step just completed: g = global step after the move */
    if (p->thermostat_steps <= 0 || g > p->thermostat_steps) return 0;
    if (p->thermostat_type != 0) return 1;   /* md-sim-76: andersen, langevin, nhc act every step */
    return p->thermostat_interval > 0 && g % p->thermostat_interval == 0;
}

static void thermostat_rescale(const SimParams *p, ParticleSystem *ps);
static void thermostat_apply(const SimParams *p, ParticleSystem *ps, long g)
{
    if (p->thermostat_type != 0) thermo_apply(p, ps, g);   /* md-sim-76 */
    else thermostat_rescale(p, ps);
}

static void thermostat_rescale(const SimParams *p, ParticleSystem *ps)
{
    for (int s = 0; s < p->num_species; s++) {
        double target = p->species[s].temperature, now = compute_species_temperature(ps, s);
        if (target <= 0.0 || now <= 0.0) continue;
        Vec3 u = compute_species_mean_velocity(ps, s);
        double lam = sqrt(target / now);
        for (int i = 0; i < ps->n; i++) {
            if (ps->species_id[i] != s) continue;
            ps->vel[i].x = u.x + lam * (ps->vel[i].x - u.x);
            ps->vel[i].y = u.y + lam * (ps->vel[i].y - u.y);
            ps->vel[i].z = u.z + lam * (ps->vel[i].z - u.z);
        }
    }
}

/* old-code emulation: uniform velocity scaling to E0' = K' + f U (per particle) */
static void legacy_scale(const SimParams *p, ParticleSystem *ps, double pe)
{
    double k = diag_legacy_k(p, ps), r2 = (g_legacy_e0 - p->legacy_pe_factor * pe / ps->n) / k;
    double vr = (k > 0.0 && r2 > 0.0) ? sqrt(r2) : 1.0;
    for (int i = 0; i < ps->n; i++) { ps->vel[i].x *= vr; ps->vel[i].y *= vr; ps->vel[i].z *= vr; }
    g_legacy_vratio = vr;
}

/* ---- progress line ------------------------------------------------------
 * Like the Fortran main loop's "t= ... / totaltime", "(Ta,Tb)=", "Etotal=",
 * but on one line, and throttled: at most one line per progress_seconds of
 * wall time (always the first and the last step), so a fast small run does
 * not flood the terminal and a nohup log stays readable. */
static double g_last_progress = -1e30;

static void fmt_duration(double sec, char *buf, size_t len)
{
    if (sec < 0 || !isfinite(sec)) { snprintf(buf, len, "--"); return; }
    long s = (long)(sec + 0.5);
    if (s >= 86400)     snprintf(buf, len, "%ldd%02ldh%02ldm", s / 86400, (s % 86400) / 3600, (s % 3600) / 60);
    else if (s >= 3600) snprintf(buf, len, "%ldh%02ldm%02lds", s / 3600, (s % 3600) / 60, s % 60);
    else if (s >= 60)   snprintf(buf, len, "%ldm%02lds", s / 60, s % 60);
    else                snprintf(buf, len, "%lds", s);
}

static double wall_seconds(void);

static void progress(const SimParams *p, int step, const Diag *d)
{
    if (p->progress_seconds < 0) return;
    double now = wall_seconds();
    int last = (step == p->num_steps);
    if (!(step == 0 || last || now - g_last_progress >= p->progress_seconds)) return;
    g_last_progress = now;

    double elapsed = now - g_run_start;
    double per_step = (step > 0) ? elapsed / step : 0.0;
    double eta = (step > 0) ? per_step * (p->num_steps - step) : -1.0;
    char el[32], et[32];
    fmt_duration(elapsed, el, sizeof(el));
    fmt_duration(eta, et, sizeof(et));
    int gs = p->start_step + step, ge = p->start_step + p->num_steps;
    double pct = p->num_steps > 0 ? 100.0 * step / p->num_steps : 100.0;

    printf("[%5.1f%%] step %d/%d  t=%.4f/%.4f  T=%.6f", pct, gs, ge, gs * p->dt, ge * p->dt,
           d->temperature);
    if (p->num_species > 1) {
        printf(" (");
        for (int s = 0; s < p->num_species && s < MAX_SPECIES; s++)
            printf("%sT%d=%.6f", s ? " " : "", s, d->t_species[s]);
        printf(")");
    }
    printf("  E=%.8e  health=%.8f", d->energy, d->health);
    if (step > 0) printf("  %.1f ms/step  elapsed %s  ETA %s", 1e3 * per_step, el, et);
    printf("\n");
    fflush(stdout);
}

/* Dumps follow the GLOBAL step, so a restarted run keeps the same cadence.
 * The initial state is dumped on a fresh run (useful as a reference for
 * cross-code comparison) but not again on a restart, and the final state is
 * always dumped so every run leaves a restart point -- since md-sim-39 also with
 * dump_interval=0 (before, a run with dump_interval=0 left no final state). */
static int dump_due(const SimParams *p, int step)
{
    if (step == p->num_steps && p->num_steps > 0) {
        return 1;   /* also with dump_interval=0 (md-sim-39): every finished run can be extended */
    }
    if (p->dump_interval <= 0) {
        return 0;
    }
    if (step == 0) {
        return p->start_step == 0;
    }
    return (p->start_step + step) % p->dump_interval == 0;
}

static int write_dumps(const SimParams *p, const ParticleSystem *ps, int step)
{
    int global_step = p->start_step + step;
    if (p->dump_format == DUMP_NATIVE || p->dump_format == DUMP_BOTH) {
        char path[768];
        if (write_checkpoint(p->dump_dir, global_step, ps, path, sizeof(path)) != 0) {
            return -1;
        }
        printf("  checkpoint step %d -> %s   (restart: init_mode=file, init_file=%s, start_step=%d)\n",
               global_step, path, path, global_step);
    }
    if (p->dump_format == DUMP_FORTRAN || p->dump_format == DUMP_BOTH) {
        if (write_fortran_dump(p->dump_dir, global_step * p->dt, ps, p->box_length) != 0) {
            return -1;
        }
        printf("  fortran dump step %d (t=%.4f) -> %s/\n", global_step, global_step * p->dt, p->dump_dir);
    }
    return 0;
}

/* ---- md-sim-72: position optimization (src/posopt.c) -- backend callbacks ---- */
static void data_dir_of(const SimParams *p, char *dir, size_t len)
{
    snprintf(dir, len, "%s", p->output_file);
    char *sl = strrchr(dir, '/');
    if (sl) *sl = '\0'; else snprintf(dir, len, ".");
}
static int posopt_stop_cb(void *c)
{
    const SimParams *p = *(const SimParams **)c;   /* every ctx below starts with the SimParams pointer */
    int s = g_stop_signal != 0;
    if (!s && md_mpi_rank() == 0) s = p->wall_limit > 0.0 && wall_seconds() - g_run_start > p->wall_limit;
    return md_mpi_size() > 1 ? md_mpi_max_int(s) : s;
}
typedef struct {
    const SimParams *p;
    ParticleSystem *ps;
    Vec3 **force, **force_new;
    void (*forces)(ParticleSystem *, Vec3 *, double, double, double, double);
    double (*potential)(ParticleSystem *, double, double, double, double);
} CpuOptCtx;
static int cpu_opt_step(void *c)
{
    CpuOptCtx *a = (CpuOptCtx *)c;
    const SimParams *p = a->p;
    bfield_rotate_cpu(a->ps, p->bfield, 0.5 * p->dt);
    verlet_step(a->ps, *a->force, *a->force_new, p->dt, a->forces, p->box_length, p->rmin2, p->rmax2, p->gamma);
    bfield_rotate_cpu(a->ps, p->bfield, 0.5 * p->dt);
    Vec3 *t = *a->force; *a->force = *a->force_new; *a->force_new = t;
    return 0;
}
static int cpu_opt_pot(void *c, ParticleSystem *ps, double *u)
{
    CpuOptCtx *a = (CpuOptCtx *)c;
    *u = a->potential(ps, a->p->box_length, a->p->rmin2, a->p->rmax2, a->p->gamma);
    return 0;
}

static int run_cpu(SimParams *p, ParticleSystem *ps, FILE *out)
{
    int n = ps->n;
    Vec3 *force     = malloc((size_t)n * sizeof(Vec3));
    Vec3 *force_new = malloc((size_t)n * sizeof(Vec3));
    if (!force || !force_new) {
        fprintf(stderr, "Error: allocation failed for n=%d\n", n);
        free(force);
        free(force_new);
        return -1;
    }

    /* pick the force/energy pair; both have the compute_forces_cpu signature */
    void (*forces)(ParticleSystem *, Vec3 *, double, double, double, double) = compute_forces_cpu;
    double (*potential)(ParticleSystem *, double, double, double, double) = compute_potential_energy_cpu;
    EwaldCtx ewald;
    FmmCtx fmmc;
    memset(&fmmc, 0, sizeof(fmmc));
    if (p->force_method == FORCE_EWALD) {
        if (ewald_init(&ewald, n, p->box_length, p->ewald_tol, p->ewald_alpha, p->ewald_rc,
                       p->ewald_nmax, ps->charge) != 0) {
            free(force);
            free(force_new);
            return -1;
        }
        if (p->kappa > 0.0) ewald_set_kappa(&ewald, p->kappa);   /* md-sim-71 */
        ewald_report(&ewald, stdout, p->gamma);
        ewald_set_active(&ewald);
        forces = compute_forces_ewald;
        potential = compute_potential_energy_ewald;
    } else if (p->force_method == FORCE_FMM) {
        if (fmm_init_box(&fmmc, n, p->fmm_p, p->fmm_ws, 1, p->box_length, p->box_aspect, p->fmm_level, p->fmm_leaf) != 0) {
            fprintf(stderr, "Error: FMM setup failed (fmm_p=%d fmm_ws=%d)\n", p->fmm_p, p->fmm_ws);
            free(force);
            free(force_new);
            return -1;
        }
        printf("FMM (CPU reference): p=%d ws=%d leaf level %d (%d leaves, %.1f particles/leaf), periodic, Ewald convention\n",
               fmmc.p, fmmc.ws, fmmc.lev, fmmc.K * (1 << (3 * fmmc.lev)), (double)n / (fmmc.K * (1 << (3 * fmmc.lev))));
        if (fmmc.K > 1) printf("FMM: %d cubic roots along z (box_aspect), far field through %d lattice tensors\n", fmmc.K, fmmc.K);
        p->fmm_level = fmmc.lev;    /* recorded in restart.in */
        fmm_set_active(&fmmc);
        forces = compute_forces_fmm;
        potential = compute_potential_energy_fmm;
    } else if (p->force_method == FORCE_IMAGES) {
        printf("Explicit images: sphere rmax=%.6g (= %.3g L), %d image shells per axis\n",
               sqrt(p->rmax2), sqrt(p->rmax2) / p->box_length, md_image_shells(p->rmax2, p->box_length));
        forces = compute_forces_images_cpu;
        potential = compute_potential_energy_images_cpu;
    }

    /* md-sim-47: virial for stress.csv -- the force method's own Ewald context, or (FMM)
     * a separate one used only at output steps */
    EwaldCtx ews;
    EwaldCtx *stress_ctx = NULL;
    memset(&ews, 0, sizeof(ews));
    if (p->stress) {
        if (p->force_method == FORCE_EWALD) {
            stress_ctx = &ewald;
        } else {
            if (ewald_init(&ews, n, p->box_length, p->ewald_tol, p->ewald_alpha, p->ewald_rc,
                           p->ewald_nmax, ps->charge) != 0) {
                free(force); free(force_new);
                if (p->force_method == FORCE_FMM) fmm_free(&fmmc);
                return -1;
            }
            printf("stress=on: virial from a separate ");
            ewald_report(&ews, stdout, p->gamma);
            stress_ctx = &ews;
        }
    }

    forces(ps, force, p->box_length, p->rmin2, p->rmax2, p->gamma);
    if (p->posopt) {   /* md-sim-72 */
        CpuOptCtx oc = { p, ps, &force, &force_new, forces, potential };
        PosoptOps ops = { &oc, cpu_opt_step, NULL, NULL, cpu_opt_pot, posopt_stop_cb };
        char dd[1024];
        data_dir_of(p, dd, sizeof(dd));
        if (posopt_run(p, ps, &ops, dd) != 0) {
            free(force); free(force_new);
            if (p->force_method == FORCE_EWALD) ewald_free(&ewald);
            if (p->force_method == FORCE_FMM) fmm_free(&fmmc);
            return -1;
        }
    }
    double energy0 = (p->energy_ref != 0.0) ? p->energy_ref
                   : compute_kinetic_energy(ps) + potential(ps, p->box_length, p->rmin2, p->rmax2, p->gamma);
    g_energy0 = energy0;
    run_info_note("energy_ref_used  %.17g\n", energy0);   /* md-sim-46: exact E0 for tools/runs/extend_runs.py */
    int rc = 0;
    CpuPotArg parg = { potential, p };
    if (p->legacy_rescale)
        g_legacy_e0 = diag_legacy_k(p, ps) + p->legacy_pe_factor * potential(ps, p->box_length, p->rmin2, p->rmax2, p->gamma) / ps->n;

    double t_steps = 0.0;   /* md-sim-65: wall time of the integration steps alone */
    int n_steps = 0;
    for (int step = 0; step <= p->num_steps; step++) {
        int stop = stop_due(p, step);
        int skip0 = g_append && step == 0;   /* that row ends the previous segment's CSV */
        if (((p->start_step + step) % p->output_interval == 0 || step == p->num_steps) && !skip0) {   /* md-sim-49: global grid */
            const int with_e = energy_due(p, step);   /* md-sim-69 */
            double pe = with_e ? potential(ps, p->box_length, p->rmin2, p->rmax2, p->gamma) : NAN;
            Diag d;
            emit_output(out, p, ps, step, pe, energy0, &d);
            progress(p, step, &d);
            if (mpi_check_same(ps, p->start_step + step, pe) != 0) { rc = -1; break; }
            if (with_e && diag_output(p, ps, step, pe, cpu_pot_masked, &parg, NULL) != 0) { rc = -1; break; }
            if (stress_ctx) {   /* md-sim-47 */
                double W[6];
                ewald_virial(stress_ctx, ps, p->rmin2, p->gamma, W, NULL);
                diag_stress_write(p, ps, p->start_step + step, W);
            }
        }
        if (spw_due(p, step, skip0)) {   /* md-sim-83: masked forces at the current state */
            double *keep = ps->charge;
            for (int k = 0; k < spw_nmask(); k++) {
                ps->charge = (double *)spw_mask_charge(k);
                forces(ps, spw_mask_force(k), p->box_length, p->rmin2, p->rmax2, p->gamma);
            }
            ps->charge = keep;
            spw_write(p, ps, p->start_step + step);
        }
        if (km_due(p, step, skip0)) km_write(p, ps, p->start_step + step);   /* md-sim-84 */
        if (diag_gr_due(p, step) && !skip0) diag_gr_write(p, ps, p->start_step + step);
        if (diag_vacf_due(p, step) && !skip0) diag_vacf_sample(p, ps);   /* md-sim-42 */
        if (hm_due(p, step) && !skip0) {
            hm_write(p, ps, p->start_step + step);
        }
        if (en_due(p, step) && !skip0 && en_write(p, ps, p->start_step + step) != 0) {   /* md-sim-80 */
            free(force);
            free(force_new);
            return -1;
        }
        if (dump_due(p, step) && write_dumps(p, ps, step) != 0) {
            free(force);
            free(force_new);
            return -1;
        }
        if (stop) {
            rc = (write_stop_checkpoint(p, ps, step) == 0) ? 3 : -1;
            break;
        }
        if (periodic_due(p, step) && write_periodic_checkpoint(p, ps, step) != 0) {
            rc = -1;
            break;
        }
        if (step < p->num_steps) {
            double ts = wall_seconds();
            bfield_rotate_cpu(ps, p->bfield, 0.5 * p->dt);     /* hb1: R(dt/2) KDK(dt) R(dt/2) */
            verlet_step(ps, force, force_new, p->dt, forces,
                        p->box_length, p->rmin2, p->rmax2, p->gamma);
            bfield_rotate_cpu(ps, p->bfield, 0.5 * p->dt);
            t_steps += wall_seconds() - ts;
            n_steps++;
            Vec3 *tmp = force;
            force = force_new;
            force_new = tmp;
            if (p->legacy_rescale)
                legacy_scale(p, ps, potential(ps, p->box_length, p->rmin2, p->rmax2, p->gamma));
            if (thermostat_due(p, step + 1)) {
                thermostat_apply(p, ps, p->start_step + step + 1);
                if (p->start_step + step + 1 == p->thermostat_steps) {   /* switch to NVE: new energy reference */
                    energy0 = compute_kinetic_energy(ps) + potential(ps, p->box_length, p->rmin2, p->rmax2, p->gamma);
                    g_energy0 = energy0;
                    printf("  thermostat off after step %d: NVE from here, energy reference %.10e\n", p->thermostat_steps, energy0);
                }
            }
        }
    }

    if (rc == 0 || rc == 3) drop_prev_periodic(rc == 3 ? g_stop_ckpt : NULL);
    if (n_steps > 0)   /* md-sim-65 */
        printf("Stepping only: %.3f ms/step over %d steps (force + integrate; without setup, output steps, files)\n",
               1e3 * t_steps / n_steps, n_steps);
    free(force);
    free(force_new);
    if (p->force_method == FORCE_EWALD) ewald_free(&ewald);
    if (p->force_method == FORCE_FMM) fmm_free(&fmmc);
    if (stress_ctx == &ews) ewald_free(&ews);
    return rc;
}

#ifdef MD_HAVE_CUDA
typedef struct { GpuCtx *ctx; const SimParams *p; } GpuPotArg;
typedef struct { const SimParams *p; GpuCtx *ctx; } GpuOptCtx;   /* md-sim-72 */
static int gpu_opt_step(void *c)
{
    GpuOptCtx *a = (GpuOptCtx *)c;
    return gpu_verlet_step(a->ctx, a->p->dt, a->p->box_length, a->p->rmin2, a->p->rmax2, a->p->gamma);
}
static int gpu_opt_get(void *c, ParticleSystem *ps) { return gpu_download_state(((GpuOptCtx *)c)->ctx, ps); }
static int gpu_opt_put(void *c, ParticleSystem *ps) { return gpu_upload_state(((GpuOptCtx *)c)->ctx, ps); }
static int gpu_opt_pot(void *c, ParticleSystem *ps, double *u)
{
    GpuOptCtx *a = (GpuOptCtx *)c;
    (void)ps;
    return gpu_compute_potential(a->ctx, a->p->box_length, a->p->rmin2, a->p->rmax2, a->p->gamma, u);
}

static int gpu_pot_masked(void *arg, ParticleSystem *ps, const double *q, double *u)
{
    GpuPotArg *a = (GpuPotArg *)arg;
    if (gpu_set_charges(a->ctx, q) != 0) return -1;
    int rc = gpu_compute_potential(a->ctx, a->p->box_length, a->p->rmin2, a->p->rmax2, a->p->gamma, u);
    if (gpu_set_charges(a->ctx, ps->charge) != 0) return -1;
    return rc;
}

static int run_gpu(SimParams *p, ParticleSystem *ps, FILE *out)
{
    GpuCtx ctx;
    /* md-sim-64: several ranks on one node take consecutive groups of gpu_count devices */
    if (md_mpi_local_size() > 1 && gpu_ctx_pick_device(md_mpi_local_rank(), md_mpi_local_size(), p->gpu_count) != 0)
        return -1;
    if (gpu_ctx_init(&ctx, ps, p->gpu_block_size) != 0) {
        return -1;
    }
    /* md-sim-55/58: replicated data over gpu_count GPUs (docs/MULTI_GPU.txt); before the FMM set-up,
     * which builds a replica of its state on every GPU (and times levels on all of them) */
    if (p->gpu_count > 1 && gpu_multi_init(&ctx, p->gpu_count) != 0) {
        gpu_multi_free();
        gpu_ctx_free(&ctx);
        return -1;
    }
    gpu_force_set_yukawa(p->kappa);   /* md-sim-71: all-pairs kernels (0 = Coulomb) */
    EwaldCtx ewh;               /* host-side parameters / k table for the GPU Ewald */
    memset(&ewh, 0, sizeof(ewh));
    if (p->force_method == FORCE_EWALD) {
        /* The GPU real-space kernel visits every pair anyway, so the largest
         * cutoff (L/2) is free and minimizes the number of k vectors. */
        double rc = (p->ewald_rc > 0.0) ? p->ewald_rc : 0.5 * p->box_length;
        if (ewald_init(&ewh, ps->n, p->box_length, p->ewald_tol, p->ewald_alpha, rc,
                       p->ewald_nmax, ps->charge) != 0) {
            gpu_ctx_free(&ctx);
            return -1;
        }
        if (p->kappa > 0.0) ewald_set_kappa(&ewh, p->kappa);   /* md-sim-71, before the tables go to the GPU */
        if (gpu_ewald_init(&ewh, ps->charge, ps->n) != 0) {
            gpu_ctx_free(&ctx);
            return -1;
        }
        printf("GPU ");
        ewald_report(&ewh, stdout, p->gamma);
    } else if (p->stress) {   /* md-sim-47: FMM forces, Ewald virial at output steps */
        double rc = (p->ewald_rc > 0.0) ? p->ewald_rc : 0.5 * p->box_length;
        if (ewald_init(&ewh, ps->n, p->box_length, p->ewald_tol, p->ewald_alpha, rc,
                       p->ewald_nmax, ps->charge) != 0 ||
            gpu_ewald_init_diag(&ewh, ps->charge, ps->n) != 0) {
            gpu_ctx_free(&ctx);
            return -1;
        }
        printf("stress=on: virial at output steps from a separate GPU ");
        ewald_report(&ewh, stdout, p->gamma);
    }
    if (p->force_method == FORCE_FMM) {
        gpu_fmm_set_mixed(p->pair_precision == 1);
        gpu_fmm_set_aspect(p->box_aspect);   /* md-sim-85: K cubic roots along z (docs/BOX_ASPECT.txt) */
        int lev = p->fmm_level, sb = p->fmm_smallbox;
        if (lev < 0) {
            int lev0 = fmmg_auto_level(ps->n / (p->box_aspect > 0 ? p->box_aspect : 1), p->fmm_leaf);   /* per root */
            if (p->fmm_level_select == 0 && md_mpi_size() > 1) {
                /* md-sim-64: timings differ between nodes, so rank 0 alone times the levels (on its own
                 * gpu_count GPUs, without MPI) and every rank takes its choice */
                lev = -1;
                if (md_mpi_rank() == 0) {
                    printf("FMM level tune on rank 0 only (its %d GPU%s, without the MPI gather); the choice goes to all %d ranks\n",
                           gpu_multi_count(), gpu_multi_count() > 1 ? "s" : "", md_mpi_size());
                    gpu_fmm_set_mpi(0);
                    lev = gpu_fmm_tune_level(&ctx, p->fmm_p, p->fmm_ws, p->box_length, lev0, p->rmin2, p->gamma, sb, &sb);
                    gpu_fmm_set_mpi(1);
                }
                lev = md_mpi_bcast_int(lev);
                sb = md_mpi_bcast_int(sb);
            } else
            lev = (p->fmm_level_select == 0)
                ? gpu_fmm_tune_level(&ctx, p->fmm_p, p->fmm_ws, p->box_length, lev0, p->rmin2, p->gamma, sb, &sb) : lev0;
            if (lev < 0) {
                gpu_ctx_free(&ctx);
                return -1;
            }
            /* The near-field mode only matters when the chosen level is a small
             * box (leaves per side < 2 (ws + 1)); md-sim-45 prints it only then. */
            const int small = (1 << lev) < 2 * (p->fmm_ws + 1);
            if (p->fmm_level_select == 0 && p->pair_precision == 1 && small)
                printf("FMM leaf level %d chosen (fmm_leaf rule: %d), small-box near field %s; written into restart.in "
                       "as fmm_level=%d fmm_smallbox=%s\n", lev, lev0, sb == 1 ? "fp64" : "image", lev,
                       sb == 1 ? "fp64" : "image");
            else if (p->fmm_level_select == 0 && p->pair_precision == 1)
                printf("FMM leaf level %d chosen (fmm_leaf rule: %d), not a small box (%d leaves per side >= %d); "
                       "written into restart.in as fmm_level=%d (the fmm_smallbox line there has no effect at this level)\n",
                       lev, lev0, 1 << lev, 2 * (p->fmm_ws + 1), lev);
            else if (p->fmm_level_select == 0)    /* fp64: the near-field mode does not apply (md-sim-41) */
                printf("FMM leaf level %d chosen (fmm_leaf rule: %d); written into restart.in as fmm_level=%d\n",
                       lev, lev0, lev);
        }
        if (sb < 0) sb = 0;    /* auto without tuning: image index */
        p->fmm_level = lev;    /* both recorded in restart.in */
        p->fmm_smallbox = sb;
        /* md-sim-46: also in run_info.txt, so a FINISHED run (no restart.in) can be extended
         * with the same tree (tools/runs/extend_runs.py reads these two lines) */
        run_info_note("fmm_level_used   %d\nfmm_smallbox_used %s\n", lev, sb == 1 ? "fp64" : "image");
        gpu_fmm_set_smallbox_fp64(sb == 1);
        if (gpu_fmm_init(&ctx, p->fmm_p, p->fmm_ws, 1, p->box_length, lev) != 0) {
            gpu_ctx_free(&ctx);
            return -1;
        }
        printf("GPU FMM: p=%d ws=%d leaf level %d (%d leaves, %.1f particles/leaf), periodic, Ewald convention\n",
               p->fmm_p, p->fmm_ws, lev, p->box_aspect * (1 << (3 * lev)), (double)ps->n / (p->box_aspect * (1 << (3 * lev))));
        if (p->box_aspect > 1)
            printf("GPU FMM: %d cubic roots along z (box_aspect), far field through %d lattice tensors\n", p->box_aspect, p->box_aspect);
        if (p->pair_precision == 1 && (1 << lev) < 2 * (p->fmm_ws + 1))
            printf("Note: %d leaves per side < 2 (fmm_ws + 1) = %d: the near block wraps around the box; "
                   "mixed near field %s (fmm_smallbox=%s)\n", 1 << lev, 2 * (p->fmm_ws + 1),
                   sb == 1 ? "in FP64" : "with the image index", sb == 1 ? "fp64" : "image");
    }
    if (p->pair_precision == 1 && p->force_method == FORCE_FMM) {
        printf("FMM precision: mixed (near field: fixed-point displacement + FP32 pair math, FP32 tile sums in FP64; "
               "M2L: compensated FP32 per source cell, FP64 over cells); potential/energy diagnostics stay FP64\n");
    } else if (p->pair_precision == 1) {
        if (p->force_method == FORCE_IMAGES) {
            printf("Note: pair_precision=mixed is not implemented for force_method=images; using fp64.\n");
        } else {
            gpu_set_pair_precision(1);
            printf("Pair precision: mixed (fixed-point displacement, FP32 pair math, FP64 tile sums); "
                   "potential/energy diagnostics stay FP64\n");
        }
    }
    if (p->force_method == FORCE_IMAGES) {
        int nimg = md_image_shells(p->rmax2, p->box_length);
        gpu_set_image_shells(nimg);
        printf("Explicit images: sphere rmax=%.6g (= %.3g L), %d image shells per axis\n",
               sqrt(p->rmax2), sqrt(p->rmax2) / p->box_length, nimg);
    }
    gpu_set_bfield(p->bfield);   /* hb1: rotation kernels in gpu_verlet_step (0 = none) */
    run_info_note("gpu_count_used   %d\n", gpu_multi_count());
    /* required once before the first step: each KDK step opens with a kick
     * that uses the force left over from the previous one */
    if (gpu_compute_forces(&ctx, p->box_length, p->rmin2, p->rmax2, p->gamma) != 0) {
        gpu_ctx_free(&ctx);
        return -1;
    }
    if (p->posopt) {   /* md-sim-72 */
        GpuOptCtx oc = { p, &ctx };
        PosoptOps ops = { &oc, gpu_opt_step, gpu_opt_get, gpu_opt_put, gpu_opt_pot, posopt_stop_cb };
        char dd[1024];
        data_dir_of(p, dd, sizeof(dd));
        if (posopt_run(p, ps, &ops, dd) != 0) { gpu_ctx_free(&ctx); return -1; }
    }

    double pe0;
    if (gpu_compute_potential(&ctx, p->box_length, p->rmin2, p->rmax2, p->gamma, &pe0) != 0) {
        gpu_ctx_free(&ctx);
        return -1;
    }
    double energy0 = (p->energy_ref != 0.0) ? p->energy_ref : compute_kinetic_energy(ps) + pe0;
    g_energy0 = energy0;
    run_info_note("energy_ref_used  %.17g\n", energy0);   /* md-sim-46: exact E0 for tools/runs/extend_runs.py */
    int rc = 0;
    GpuPotArg garg = { &ctx, p };
    if (p->legacy_rescale) g_legacy_e0 = diag_legacy_k(p, ps) + p->legacy_pe_factor * pe0 / ps->n;
    double t_steps = 0.0;   /* md-sim-65: wall time of the integration steps alone (force + integrate) */
    int n_steps = 0;
    /* md-sim-79: species_energy in one FP64 pass over the pairs (all-pairs or Ewald on one GPU, 2-4 species);
     * otherwise (FMM, gpu_count > 1, explicit images) the masked calls. MD_SPECIES_PE_MASK=1 forces the
     * masked calls (tests/test_species_pe_gpu.sh compares the two). */
    int sp_onepass = 0;
    if (p->species_energy && p->num_species > 1) {
        const char *ev = getenv("MD_SPECIES_PE_MASK");
        if (!(ev && atoi(ev) == 1) && p->force_method != FORCE_FMM && p->force_method != FORCE_IMAGES &&
            gpu_multi_count() <= 1) {
            int r = gpu_species_setup(&ctx, ps, p->num_species);
            if (r < 0) { gpu_ctx_free(&ctx); return -1; }
            sp_onepass = (r == 0);
        }
        if (sp_onepass)
            printf("species_energy: one FP64 pass over the pairs per energy row gives u_st and the energy line (md-sim-79)\n");
        else
            printf("species_energy: %d FP64 potential evaluations per energy row (charge masks; md-sim-79: one pass only "
                   "with force_method allpairs/ewald on one GPU and 2-4 species)\n", masked_calls_per_row(p, ps));
    }
    /* md-sim-86 (docs/BOX_ASPECT.txt, Cost): with GPU FMM mixed every energy row runs FP64 FMM potential passes,
     * each about 6 mixed force steps (md-sim-85 GPU test, K = 128, N 89600: 754 ms per row on an RTX 5090 shared with another job). */
    if (p->force_method == FORCE_FMM && p->pair_precision == 1) {
        const int calls = sp_onepass ? 1 : masked_calls_per_row(p, ps);
        const int ei = p->energy_interval > 0 ? p->energy_interval : p->output_interval;
        const double frac = ei > 0 ? 6.0 * calls / ei : 0.0;
        if (frac > 0.2)
            printf("Note: each energy row runs %d FP64 FMM potential pass%s (about 6 mixed force steps each); every %d "
                   "steps that adds about %.0f %% to the stepping time. Raise energy_interval (a multiple of "
                   "output_interval) for long runs (docs/BOX_ASPECT.txt, Cost).\n",
                   calls, calls == 1 ? "" : "es", ei, 100.0 * frac);
    }
    if (p->species_power) {   /* md-sim-83: one GPU, one rank */
        if (gpu_multi_count() > 1 || md_mpi_size() > 1) {
            fprintf(stderr, "Error: species_power=on needs gpu_count=1 and one MPI rank\n");
            gpu_ctx_free(&ctx);
            return -1;
        }
        if (gpu_power_setup(&ctx) != 0) { gpu_ctx_free(&ctx); return -1; }
    }
    double t_loop0 = wall_seconds(), t_pot = 0.0;   /* md-sim-79: output cost (docs/SPECIES_ENERGY.txt) */
    int n_erows = 0;

    for (int step = 0; step <= p->num_steps; step++) {
        int stop      = stop_due(p, step);
        int skip0     = g_append && step == 0;   /* that row ends the previous segment's CSV */
        int want_out  = ((p->start_step + step) % p->output_interval == 0 || step == p->num_steps) && !skip0;   /* md-sim-49: global grid */
        int periodic  = !stop && periodic_due(p, step);
        int want_dump = dump_due(p, step) || stop || periodic;
        int want_mom  = hm_due(p, step) && !skip0;
        int want_gr   = diag_gr_due(p, step) && !skip0;
        int want_vacf = diag_vacf_due(p, step) && !skip0;   /* md-sim-42 */
        int want_ent  = en_due(p, step) && !skip0;          /* md-sim-80 */
        int want_spw  = spw_due(p, step, skip0);           /* md-sim-83 */
        int want_km   = km_due(p, step, skip0);            /* md-sim-84 */
        if (want_out || want_dump || want_mom || want_gr || want_vacf || want_ent || want_spw || want_km) {
            if (gpu_download_state(&ctx, ps) != 0) {
                gpu_ctx_free(&ctx);
                return -1;
            }
        }
        if (want_out) {
            const int with_e = energy_due(p, step);   /* md-sim-69: energy_interval */
            double pe = NAN, ust1[16];
            int one = 0;
            double tp = wall_seconds();
            if (with_e && sp_onepass) {
                int r = gpu_potential_species(&ctx, p->box_length, p->rmin2, p->rmax2, p->gamma, ust1, &pe);
                if (r < 0) { gpu_ctx_free(&ctx); return -1; }
                one = (r == 0);
            }
            if (with_e && !one && gpu_compute_potential(&ctx, p->box_length, p->rmin2, p->rmax2,
                                                        p->gamma, &pe) != 0) {
                gpu_ctx_free(&ctx);
                return -1;
            }
            t_pot += wall_seconds() - tp;
            Diag d;
            emit_output(out, p, ps, step, pe, energy0, &d);
            progress(p, step, &d);
            if (mpi_check_same(ps, p->start_step + step, pe) != 0) {
                gpu_ctx_free(&ctx);
                return -1;
            }
            tp = wall_seconds();
            if (with_e && diag_output(p, ps, step, pe, gpu_pot_masked, &garg, one ? ust1 : NULL) != 0) {
                gpu_ctx_free(&ctx);
                return -1;
            }
            t_pot += wall_seconds() - tp;
            n_erows += with_e;
            if (p->stress) {   /* md-sim-47 */
                double W[6];
                if (gpu_ewald_virial(&ctx, p->rmin2, p->gamma, W) != 0) {
                    gpu_ctx_free(&ctx);
                    return -1;
                }
                diag_stress_write(p, ps, p->start_step + step, W);
            }
        }
        if (want_spw) {   /* md-sim-83: masked forces at the current state; the stepping force is saved and put back */
            if (gpu_save_forces(&ctx) != 0) { gpu_ctx_free(&ctx); return -1; }
            for (int k = 0; k < spw_nmask(); k++) {
                if (gpu_set_charges(&ctx, spw_mask_charge(k)) != 0 ||
                    gpu_compute_forces(&ctx, p->box_length, p->rmin2, p->rmax2, p->gamma) != 0 ||
                    gpu_download_forces(&ctx, spw_mask_force(k)) != 0) { gpu_ctx_free(&ctx); return -1; }
            }
            if (gpu_set_charges(&ctx, ps->charge) != 0 || gpu_restore_forces(&ctx) != 0) { gpu_ctx_free(&ctx); return -1; }
            spw_write(p, ps, p->start_step + step);
        }
        if (want_km) km_write(p, ps, p->start_step + step);   /* md-sim-84 */
        if (want_gr) diag_gr_write(p, ps, p->start_step + step);
        if (want_vacf) diag_vacf_sample(p, ps);
        if (want_mom) {
            hm_write(p, ps, p->start_step + step);
        }
        if (want_ent && en_write(p, ps, p->start_step + step) != 0) {   /* md-sim-80 */
            gpu_ctx_free(&ctx);
            return -1;
        }
        if (dump_due(p, step) && write_dumps(p, ps, step) != 0) {
            gpu_ctx_free(&ctx);
            return -1;
        }
        if (stop) {
            rc = (write_stop_checkpoint(p, ps, step) == 0) ? 3 : -1;
            break;
        }
        if (periodic && write_periodic_checkpoint(p, ps, step) != 0) {
            gpu_ctx_free(&ctx);
            return -1;
        }
        if (step < p->num_steps) {
            double ts = wall_seconds();
            if (gpu_verlet_step(&ctx, p->dt, p->box_length, p->rmin2, p->rmax2, p->gamma) != 0 ||
                gpu_ctx_sync(&ctx) != 0) {   /* md-sim-65: sync only for the step timer below */
                gpu_ctx_free(&ctx);
                return -1;
            }
            t_steps += wall_seconds() - ts;
            n_steps++;
            if (p->legacy_rescale) {      /* old-code emulation: costs a download, a potential and an upload per step */
                double pel;
                if (gpu_download_state(&ctx, ps) != 0 ||
                    gpu_compute_potential(&ctx, p->box_length, p->rmin2, p->rmax2, p->gamma, &pel) != 0) {
                    gpu_ctx_free(&ctx);
                    return -1;
                }
                legacy_scale(p, ps, pel);
                if (gpu_upload_state(&ctx, ps) != 0) { gpu_ctx_free(&ctx); return -1; }
            }
            if (thermostat_due(p, step + 1)) {
                if (gpu_download_state(&ctx, ps) != 0) { gpu_ctx_free(&ctx); return -1; }
                thermostat_apply(p, ps, p->start_step + step + 1);
                if (gpu_upload_state(&ctx, ps) != 0) { gpu_ctx_free(&ctx); return -1; }
                if (p->start_step + step + 1 == p->thermostat_steps) {
                    double pet;
                    if (gpu_compute_potential(&ctx, p->box_length, p->rmin2, p->rmax2, p->gamma, &pet) != 0) {
                        gpu_ctx_free(&ctx);
                        return -1;
                    }
                    energy0 = compute_kinetic_energy(ps) + pet;
                    g_energy0 = energy0;
                    printf("  thermostat off after step %d: NVE from here, energy reference %.10e\n", p->thermostat_steps, energy0);
                }
            }
        }
    }

    if (rc == 0 || rc == 3) drop_prev_periodic(rc == 3 ? g_stop_ckpt : NULL);
    /* md-sim-65: "Simulation complete ... ms/step" divides the whole run (setup, output steps, the last state
     * file) by the steps; for short runs of large N that is mostly not stepping */
    if (n_steps > 0)
        printf("Stepping only: %.3f ms/step over %d steps (force + integrate; without setup, output steps, files)\n",
               1e3 * t_steps / n_steps, n_steps);
    {   /* md-sim-79: where the rest of the loop went (wall time, after the steps above) */
        const double t_rest = wall_seconds() - t_loop0 - t_steps;
        printf("Outside the steps: %.2f s in the loop; of it potential energy + species_energy %.2f s over %d energy rows "
               "(%.1f ms per row, FP64), the rest (downloads, CSV, moments, g(r), dumps, thermostat) %.2f s\n",
               t_rest, t_pot, n_erows, n_erows > 0 ? 1e3 * t_pot / n_erows : 0.0, t_rest - t_pot);
    }
    if (p->force_method == FORCE_FMM && gpu_fmm_mpi_ranks() > 1) {   /* md-sim-64, md-sim-65 */
        double a[5];
        int c = gpu_fmm_mpi_stats(a);
        long long chunk = 0, bytes = 0;
        const char *mode = gpu_fmm_mpi_mode(&chunk, &bytes);
        char cs[64] = "";
        if (chunk > 0) snprintf(cs, sizeof(cs), " in messages of %lld doubles", chunk);   /* md-sim-68: exact */
        printf("MPI exchange per FMM call (average of %d, %s, %s%s): own GPUs finish %.2f, D2H %.2f, wait for the slowest "
               "rank %.2f, %s %.2f, H2D %.2f ms\n", c,
               gpu_fmm_mpi_cuda_aware() ? "CUDA-aware, device buffer" : "through host memory", mode, cs, a[0], a[1], a[2],
               strcmp(mode, "p2p") == 0 ? "MPI_Isend/Irecv" : "MPI_Allgatherv", a[3], a[4]);
        /* md-sim-67: bytes of the last call (a potential call: 4 doubles per particle; the others 3) */
        printf("MPI exchange of the last FMM call: this rank received %.1f MB\n", bytes / 1048576.0);
        printf("MPI exchange of the last FMM call (D2H own slice, MPI_Allgatherv incl. waiting for the slowest rank, H2D the others): %.2f ms\n",
               gpu_fmm_mpi_ms());
    }
    gpu_download_state(&ctx, ps);   /* leave the host copy holding the final state */
    gpu_multi_free();
    gpu_ewald_free();
    gpu_fmm_free();
    ewald_free(&ewh);
    gpu_ctx_free(&ctx);
    return rc;
}
#endif

/* ---- md-sim-64: several MPI ranks (docs/MULTI_GPU.txt, stage C) -------------
 * Rank 0 is the run: its parameters (after the environment overrides) go to every rank, it writes the
 * run folder. The other ranks write the same files into a private scratch folder g_rank_dir (their
 * stdout too), removed at the end (kept with MD_MPI_KEEP_RANK_DIRS=1). */
static char g_rank_dir[512] = "";

static int mpi_setup(SimParams *p)
{
    const int size = md_mpi_size(), rank = md_mpi_rank();
    if (md_mpi_bcast_bytes(p, sizeof(*p)) != 0) return -1;
    if (rank == 0) {
        printf("MPI: %d ranks, %d per node (this node); every rank holds the whole state and integrates it, rank 0 writes the run folder\n",
               size, md_mpi_local_size());
        if (p->backend == BACKEND_GPU)
            printf("MPI: GPU FMM target leaves over %d ranks x gpu_count %d = %d GPUs, results gathered with MPI_Allgatherv\n",
                   size, p->gpu_count, size * p->gpu_count);
        else
            printf("MPI: CPU backend: every rank computes all forces (redundant; for tests of the MPI layer)\n");
    }
    if (p->backend == BACKEND_GPU && p->force_method != FORCE_FMM) {
        if (rank == 0) fprintf(stderr, "Error: %d MPI ranks with backend=gpu need force_method=fmm (docs/MULTI_GPU.txt, stage C)\n", size);
        return -1;
    }
    if (rank > 0) {
        if (strlen(g_rank_dir) >= sizeof(p->run_root)) {
            fprintf(stderr, "Error: MPI rank %d: scratch folder path too long: %s\n", rank, g_rank_dir);
            return -1;
        }
        p->run_dir = 1;                       /* everything this rank writes goes below g_rank_dir */
        strcpy(p->run_root, g_rank_dir);
        p->output_file_set = 0;
        p->dump_dir_set = 0;
    }
    return 0;
}

static int mpi_share_state(ParticleSystem *ps)
{
    const int n0 = md_mpi_bcast_int(ps->n);
    if (n0 != ps->n) {
        fprintf(stderr, "Error: MPI rank %d made %d particles, rank 0 %d\n", md_mpi_rank(), ps->n, n0);
        return -1;
    }
    const size_t n = (size_t)ps->n;
    if (md_mpi_bcast_bytes(ps->pos, n * sizeof(Vec3)) || md_mpi_bcast_bytes(ps->vel, n * sizeof(Vec3)) ||
        md_mpi_bcast_bytes(ps->mass, n * sizeof(double)) || md_mpi_bcast_bytes(ps->charge, n * sizeof(double)) ||
        md_mpi_bcast_bytes(ps->species_id, n * sizeof(int))) {
        fprintf(stderr, "Error: MPI rank %d: broadcast of the initial state failed\n", md_mpi_rank());
        return -1;
    }
    /* test hook (tests/test_mpi.sh): the last rank changes one velocity in the last bit, so the check
     * at the output steps must stop the run */
    const char *e = getenv("MD_TEST_MPI_DIVERGE");
    if (e && atoi(e) > 0 && md_mpi_rank() == md_mpi_size() - 1 && ps->n > 0)
        ps->vel[0].x = nextafter(ps->vel[0].x, 1e300);
    return 0;
}

static int rm_entry(const char *path, const struct stat *sb, int flag, struct FTW *f)
{
    (void)sb; (void)flag; (void)f;
    return remove(path);
}

static void mpi_drop_rank_dir(void)
{
    if (!g_rank_dir[0]) return;
    const char *keep = getenv("MD_MPI_KEEP_RANK_DIRS");
    fflush(stdout);
    if (keep && atoi(keep) > 0) { fprintf(stderr, "MPI rank %d: scratch folder kept: %s\n", md_mpi_rank(), g_rank_dir); return; }
    nftw(g_rank_dir, rm_entry, 16, FTW_DEPTH | FTW_PHYS);
    g_rank_dir[0] = '\0';
}

static int md_main(int argc, char *argv[])
{
    const char *input_file = (argc > 1) ? argv[1] : "input/params.in";

    SimParams params;
    if (read_params(input_file, &params) != 0) {
        return 1;
    }
    md_box_aspect_host = (double)params.box_aspect;   /* md-sim-84: before any box arithmetic */
    if (params.box_aspect > 1 && md_mpi_size() > 1) {
        fprintf(stderr, "Error: box_aspect > 1 runs in one process in this version (got %d MPI ranks; docs/BOX_ASPECT.txt)\n", md_mpi_size());
        return 1;
    }

#ifndef MD_HAVE_CUDA
    if (params.backend == BACKEND_GPU) {
        fprintf(stderr,
                "Error: backend=gpu requested, but this binary was built without CUDA.\n"
                "       Build and run the GPU binary instead:  make md_sim_gpu && ./md_sim_gpu %s\n",
                input_file);
        return 1;
    }
#endif

    if (params.force_method == FORCE_IMAGES && params.rmax2 > 1e17 && params.rmax_box <= 0.0) {
        fprintf(stderr, "Error: force_method=images needs rmax_box (e.g. 1.5, as in the Fortran code) or rmax2.\n");
        return 1;
    }
    /* batch scripts set the remaining wall time per launch (the job script exports MD_WALL_LIMIT) */
    const char *wl = getenv("MD_WALL_LIMIT");
    if (wl && atof(wl) > 0.0) {
        params.wall_limit = atof(wl);
        printf("MD_WALL_LIMIT from the environment: wall_limit = %.0f s\n", params.wall_limit);
    }
    /* periodic checkpoints for batch jobs, unless the input sets them */
    const char *cs = getenv("MD_CHECKPOINT_SECONDS");
    if (cs && atof(cs) > 0.0 && params.checkpoint_seconds <= 0.0) {
        params.checkpoint_seconds = atof(cs);
        printf("MD_CHECKPOINT_SECONDS from the environment: checkpoint_seconds = %.0f s\n", params.checkpoint_seconds);
    }
    if (params.pair_precision == 1 && params.backend != BACKEND_GPU) {
        printf("Note: pair_precision=mixed applies to the GPU backend only; the CPU backend runs in fp64.\n");
    }
    if ((params.force_method == FORCE_EWALD || params.force_method == FORCE_FMM) && params.rmax2 < 1e17) {
        printf("Note: force_method=%s ignores rmax2 (no cutoff).\n", params.force_method == FORCE_FMM ? "fmm" : "ewald");
    }
    plasma_oscillation_note(&params);   /* md-sim-77 */
    if (params.force_method == FORCE_FMM &&
        (params.fmm_p < 1 || params.fmm_p > 16 || params.fmm_ws < 1 || params.fmm_ws > 2 || params.fmm_level > 7)) {
        fprintf(stderr, "Error: force_method=fmm needs 1 <= fmm_p <= 16, fmm_ws = 1 or 2, fmm_level <= 7 "
                        "(got fmm_p=%d fmm_ws=%d fmm_level=%d)\n", params.fmm_p, params.fmm_ws, params.fmm_level);
        return 1;
    }

    if (md_mpi_size() > 1 && mpi_setup(&params) != 0) return 1;   /* md-sim-64 */
    if (setup_run_dir(&params, input_file) != 0) {
        return 1;
    }

    ParticleSystem ps;
    if (init_particles(&params, &ps) != 0) {
        return 1;
    }
    resolve_gamma_box(&params, ps.n);
    if (params.box_aspect > 1)   /* md-sim-84 */
        printf("Box: L_x = L_y = %.10g, L_z = %d L_x = %.10g (box_aspect), volume %.10g\n", params.box_length,
               params.box_aspect, md_box_lz(params.box_length), md_box_volume(params.box_length));
    if (params.yukawa_kappa > 0.0) {   /* md-sim-71: kappa r0 -> code units, r0 = L / N^{1/3} */
        const double r0 = params.box_aspect > 1 ? cbrt(md_box_volume(params.box_length) / (double)ps.n)   /* md-sim-84 */
                                                : params.box_length / cbrt((double)ps.n);
        params.kappa = params.yukawa_kappa / r0;
        md_force_set_yukawa(params.kappa);
        printf("Yukawa pair: kappa r0 = %.6g (r0 = %.6g, kappa = %.6g, screening length %.6g, kappa L/2 = %.3g)\n",
               params.yukawa_kappa, r0, params.kappa, 1.0 / params.kappa, 0.5 * params.kappa * params.box_length);
        if (params.force_method == FORCE_ALLPAIRS && exp(-0.5 * params.kappa * params.box_length) > 1e-6)
            printf("Warning: force_method=allpairs (minimum image) drops the pairs beyond L/2: exp(-kappa L/2) = %.2e; "
                   "force_method=ewald includes them\n", exp(-0.5 * params.kappa * params.box_length));
    }
    if (params.rmin2_attract > 0.0) {   /* md-sim-82: separate soft core for attractive pairs (force_core.h) */
        int pos = 0, neg = 0;
        for (int i = 0; i < ps.n; i++) { if (ps.charge[i] > 0.0) pos = 1; else if (ps.charge[i] < 0.0) neg = 1; }
        md_rmin2_attract_host = params.rmin2_attract;
        printf("Soft core: rmin = %.6g for repulsive pairs, rmin_attract = %.6g for pairs with q_i q_j < 0 (code length units)\n",
               sqrt(params.rmin2), sqrt(params.rmin2_attract));
        if (!(pos && neg))
            printf("Warning: rmin2_attract is set but all charges have the same sign: it has no effect\n");
    }
    if (params.init_mode != INIT_RANDOM_MAXWELLIAN) {   /* md-sim-83: per-particle masses come from the state file */
        for (int sp = 0; sp < params.num_species && sp < MAX_SPECIES; sp++) {
            int cnt = 0, diff = 0; double m = 0.0;
            for (int i = 0; i < ps.n; i++) if (ps.species_id[i] == sp) { if (cnt == 0) m = ps.mass[i]; if (ps.mass[i] != params.species[sp].mass) diff++; cnt++; }
            if (cnt > 0 && diff > 0)
                printf("Note: species %d: %d of %d particles in the state file have a mass other than species%d_mass=%g (e.g. %g); "
                       "the file's masses are used\n", sp, diff, cnt, sp, params.species[sp].mass, m);
        }
    }
    if (params.rmax_box > 0.0) {
        params.rmax2 = (params.rmax_box * params.box_length) * (params.rmax_box * params.box_length);
        printf("rmax = %.4g L = %.6f\n", params.rmax_box, params.rmax_box * params.box_length);
    }
    if (resolve_bfield(&params, &ps) != 0) {   /* hb1 */
        particle_system_free(&ps);
        return 1;
    }

    if (params.init_mode == INIT_FROM_FORTRAN_DUMP) {
        /* Print both temperature conventions so the load can be checked
         * against the Fortran run's own Temperature.csv at the same time.
         * See docs/FORTRAN_INTEROP.txt. */
        printf("Loaded Fortran dump: N=%d, box L=%.6f\n", ps.n, params.box_length);
        for (int sp = 0; sp < params.num_species; sp++) {
            double ke = 0.0;
            int cnt = 0;
            for (int i = 0; i < ps.n; i++) {
                if (ps.species_id[i] != sp) continue;
                ke += 0.5 * ps.mass[i] * (ps.vel[i].x * ps.vel[i].x + ps.vel[i].y * ps.vel[i].y
                                          + ps.vel[i].z * ps.vel[i].z);
                cnt++;
            }
            double t_fortran = (cnt > 0) ? ke / cnt * 2.0 / 3.0 : 0.0;
            printf("  species %d: %d particles, m=%g Z=%g   T as md-sim reports it = %.6f   "
                   "T as the Fortran code printed it = %.6f\n",
                   sp, cnt, params.species[sp].mass, params.species[sp].charge,
                   params.temperature_report_scale * compute_species_temperature(&ps, sp),
                   t_fortran);
        }
    }

    if (!params.posopt && apply_species_drift(&params, &ps) > 0) {   /* md-sim-72: posopt adds it at the release */
        printf("Applied species drift:\n");
        double px = 0.0, py = 0.0, pz = 0.0;
        for (int i = 0; i < ps.n; i++) {
            px += ps.mass[i] * ps.vel[i].x;
            py += ps.mass[i] * ps.vel[i].y;
            pz += ps.mass[i] * ps.vel[i].z;
        }
        for (int sp = 0; sp < params.num_species; sp++) {
            Vec3 u = compute_species_mean_velocity(&ps, sp);
            printf("  species %d: drift (%+g, %+g, %+g)  ->  flow velocity now (%+.6f, %+.6f, %+.6f)\n",
                   sp, params.species[sp].drift[0], params.species[sp].drift[1],
                   params.species[sp].drift[2], u.x, u.y, u.z);
        }
        printf("  total momentum after drift: (%+.6e, %+.6e, %+.6e)\n", px, py, pz);
    }

    if (md_mpi_size() > 1 && mpi_share_state(&ps) != 0) {   /* md-sim-64: rank 0's initial state everywhere */
        particle_system_free(&ps);
        return 1;
    }
    write_run_info(&params, input_file, ps.n);
    if (md_mpi_size() > 1) run_info_note("mpi_ranks_used   %d\n", md_mpi_size());   /* md-sim-64 */

    g_input_file = input_file;
    if (params.continue_run && params.start_step > 0) {
        FILE *chk = fopen(params.output_file, "r");
        if (chk) { g_append = (fgetc(chk) != EOF); fclose(chk); }
        /* md-sim-64: whether this segment appends decides whether step 0 is an output step (collective
         * calls there), so rank 0's answer holds for all; the scratch folders of the others are empty */
        if (md_mpi_size() > 1) g_append = md_mpi_bcast_int(g_append);
        if (g_append && md_mpi_rank() > 0) {
            printf("continue_run=on: rank 0 appends to its CSVs; this rank writes into its scratch folder\n");
        } else if (g_append) {
            printf("continue_run=on: appending to %s (and its moment files)\n", params.output_file);
            /* a run that died after a periodic checkpoint left rows beyond it */
            int cut = truncate_csvs_after(&params, params.start_step);
            if (cut < 0) {
                particle_system_free(&ps);
                return 1;
            }
            if (cut > 0)
                printf("continue_run=on: dropped %d CSV row(s) after step %d (written after the checkpoint "
                       "by a run that did not stop cleanly; they are recomputed identically)\n",
                       cut, params.start_step);
        }
    }
    FILE *out = fopen(params.output_file, g_append ? "a" : "w");
    if (!out) {
        fprintf(stderr, "Error: cannot open output file '%s'\n", params.output_file);
        particle_system_free(&ps);
        return 1;
    }
    if (!g_append) write_header(out, params.num_species);
    g_out = out;
    signal(SIGUSR1, on_stop_signal);
    signal(SIGTERM, on_stop_signal);
    if (params.wall_limit > 0.0) printf("wall_limit: stop with a checkpoint after %.0f s\n", params.wall_limit);
    if (params.checkpoint_seconds > 0.0)
        printf("checkpoint_seconds: periodic checkpoint + restart.in every %.0f s of wall time\n",
               params.checkpoint_seconds);

    /* moment files go next to the main CSV (the <name>Data folder) */
    char data_dir[1024];
    strncpy(data_dir, params.output_file, sizeof(data_dir) - 1);
    data_dir[sizeof(data_dir) - 1] = '\0';
    char *slash = strrchr(data_dir, '/');
    if (slash) *slash = '\0'; else strcpy(data_dir, ".");
    if (hm_open(&params, &ps, data_dir) < 0) {
        fclose(out);
        particle_system_free(&ps);
        return 1;
    }
    if (en_open(&params, &ps, data_dir, g_append) < 0) {   /* md-sim-80 */
        fclose(out);
        particle_system_free(&ps);
        return 1;
    }
    if (diag_open(&params, &ps, data_dir, g_append) < 0) {
        fclose(out);
        particle_system_free(&ps);
        return 1;
    }
    if (spw_open(&params, &ps, data_dir, g_append) < 0) {   /* md-sim-83 */
        fclose(out);
        particle_system_free(&ps);
        return 1;
    }
    if (km_open(&params, &ps, data_dir, g_append) < 0) {   /* md-sim-84 */
        fclose(out);
        particle_system_free(&ps);
        return 1;
    }
    if (thermo_init(&params, &ps, data_dir, g_append) < 0) {   /* md-sim-76 */
        fclose(out);
        particle_system_free(&ps);
        return 1;
    }
    if (bmom_open(&params, &ps, data_dir, g_append) < 0) {   /* hb1 */
        fclose(out);
        particle_system_free(&ps);
        return 1;
    }
    if (params.bfield != 0.0) run_info_note("bfield_used      %.17g\n", params.bfield);
    if (params.legacy_rescale)
        printf("legacy_rescale=%s, legacy_pe_factor=%g: OLD-CODE EMULATION (velocity rescale every step) -- "
               "not physics; for the P0 cause test only\n", params.legacy_rescale == 2 ? "massweighted" : "sum",
               params.legacy_pe_factor);

    const char *name = (params.backend == BACKEND_GPU) ? "gpu" : "cpu";
    printf("Running %d particles, %d steps on %s backend...\n", ps.n, params.num_steps, name);
    fflush(stdout);

    double t0 = wall_seconds();
    g_run_start = t0;
    g_last_ckpt = t0;
    int rc;
#ifdef MD_HAVE_CUDA
    if (params.backend == BACKEND_GPU) {
        rc = run_gpu(&params, &ps, out);
    } else {
        rc = run_cpu(&params, &ps, out);
    }
#else
    rc = run_cpu(&params, &ps, out);
#endif
    double elapsed = wall_seconds() - t0;
    int n_particles = ps.n;   /* particle_system_free zeroes ps.n */

    fclose(out);
    g_out = NULL;
    hm_close();
    en_close();
    diag_close();
    spw_close();   /* md-sim-83 */
    km_close();    /* md-sim-84 */
    thermo_close();
    bmom_close();
    particle_system_free(&ps);

    if (rc == 3) {
        char rpath[1200];
        int remaining = params.start_step + params.num_steps - g_stop_gstep;
        if (write_restart_input(&params, input_file, g_stop_ckpt, g_stop_gstep, remaining, g_energy0,
                                rpath, sizeof(rpath)) != 0) {
            fprintf(stderr, "Error: could not write the restart input\n");
            return 1;
        }
        char st[128];
        snprintf(st, sizeof(st), "incomplete %d %d", g_stop_gstep, params.start_step + params.num_steps);
        write_status(&params, st);
        printf("INCOMPLETE: stopped at step %d of %d after %.0f s. Continue with:\n    %s %s\n",
               g_stop_gstep, params.start_step + params.num_steps, elapsed, argv[0], rpath);
        return 3;
    }
    if (rc != 0) {
        fprintf(stderr, "Simulation failed.\n");
        write_status(&params, "failed");
        return 1;
    }
    write_status(&params, "done");
    printf("Simulation complete: %d particles, %d steps on %s in %.2f s (%.3f ms/step) -> %s\n",
           n_particles, params.num_steps, name, elapsed,
           params.num_steps > 0 ? 1e3 * elapsed / params.num_steps : 0.0,
           params.output_file);
    return 0;
}

/* md-sim-64: MPI start-up and shutdown around md_main (one process: the stubs of mpi_layer.c) */
int main(int argc, char *argv[])
{
    if (md_mpi_init(&argc, &argv) != 0) {
        fprintf(stderr, "Error: MPI_Init failed\n");
        return 1;
    }
    const int size = md_mpi_size(), rank = md_mpi_rank();
    if (size > 1 && rank > 0) {
        const char *base = getenv("MD_MPI_RANK_TMP");
        if (!base || !*base) base = getenv("TMPDIR");
        if (!base || !*base) base = "/tmp";
        snprintf(g_rank_dir, sizeof(g_rank_dir), "%s/md_sim_rank%d_XXXXXX", base, rank);
        if (!mkdtemp(g_rank_dir)) {
            fprintf(stderr, "Error: MPI rank %d: cannot create a scratch folder in %s (set MD_MPI_RANK_TMP)\n", rank, base);
            g_rank_dir[0] = '\0';
            md_mpi_abort(1);
        }
        char so[600];
        snprintf(so, sizeof(so), "%s/stdout.txt", g_rank_dir);
        if (!freopen(so, "w", stdout)) {
            fprintf(stderr, "Error: MPI rank %d: cannot redirect stdout to %s\n", rank, so);
            mpi_drop_rank_dir();
            md_mpi_abort(1);
        }
    }
    int rc = md_main(argc, argv);
    fflush(stdout);
    if (size > 1) {
        mpi_drop_rank_dir();
        /* rank 0 has written restart.in / status before it gets here: a launcher that kills the job on
         * the first non-zero exit (mpirun on exit 3) cannot cut its files short */
        if (rc == 0 || rc == 3) md_mpi_barrier();
        if (rc != 0 && rc != 3) {             /* the other ranks may wait in a collective call */
            fprintf(stderr, "MPI rank %d: failed (exit %d); stopping all ranks\n", rank, rc);
            fflush(stderr);
            md_mpi_abort(rc);
        }
    }
    md_mpi_finalize();
    return rc;
}
