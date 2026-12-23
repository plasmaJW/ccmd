#include "thermo.h"
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <dirent.h>
#include <unistd.h>
#include "rundir.h"
#include "bfield.h"
#include "dump.h"

static char g_data_dir[1400];   /* remembered for write_run_info */
static char g_run_path[640];

static int path_exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0;
}

static int copy_file(const char *src, const char *dst)
{
    FILE *in = fopen(src, "rb");
    if (!in) return -1;
    FILE *out = fopen(dst, "wb");
    if (!out) { fclose(in); return -1; }
    char buf[8192];
    size_t k;
    while ((k = fread(buf, 1, sizeof(buf), in)) > 0) {
        fwrite(buf, 1, k, out);
    }
    fclose(in);
    fclose(out);
    return 0;
}

int setup_run_dir(SimParams *p, const char *input_file)
{
    if (!p->run_dir) {
        return 0;
    }

    char name[160];
    if (p->run_name[0] != '\0') {
        /* a '/' would silently create nested folders -- keep the name flat */
        size_t k = 0;
        for (; p->run_name[k] && k < sizeof(name) - 1; k++) {
            name[k] = (p->run_name[k] == '/') ? '_' : p->run_name[k];
        }
        name[k] = '\0';
    } else {
        time_t now = time(NULL);
        struct tm lt;
        localtime_r(&now, &lt);
        strftime(name, sizeof(name), "D=%Y%m%d+T=%H%M%S", &lt);
    }

    /* never reuse a folder: append _2, _3, ... -- except for continue_run=on,
     * which continues (appends to) the folder of an earlier segment */
    snprintf(g_run_path, sizeof(g_run_path), "%s/%s", p->run_root, name);
    if (p->continue_run && path_exists(g_run_path)) {
        printf("continue_run=on: continuing in the existing run folder\n");
    } else {
        for (int k = 2; path_exists(g_run_path); k++) {
            snprintf(g_run_path, sizeof(g_run_path), "%s/%s_%d", p->run_root, name, k);
        }
    }
    const char *base = strrchr(g_run_path, '/') ? strrchr(g_run_path, '/') + 1 : g_run_path;

    snprintf(g_data_dir, sizeof(g_data_dir), "%s/%sData", g_run_path, base);
    char dump_dir[768];
    snprintf(dump_dir, sizeof(dump_dir), "%s/dump", g_run_path);

    /* output_file and dump_dir are fixed-size fields; refuse rather than
     * silently truncate a long run_root/run_name into a different path */
    if (strlen(g_data_dir) + strlen("/timeseries.csv") >= sizeof(p->output_file)
        || strlen(dump_dir) >= sizeof(p->dump_dir)) {
        fprintf(stderr, "Error: run folder path '%s' is too long (max ~%zu characters); "
                        "use a shorter run_root or run_name\n",
                g_run_path, sizeof(p->output_file) - 32);
        return -1;
    }

    if (ensure_dir(g_data_dir) != 0) {
        return -1;
    }

    if (p->output_file_set) {
        printf("Note: run_dir=on, so output_file='%s' is ignored (output goes into the run folder; "
               "set run_dir=off to use output_file)\n", p->output_file);
    }
    if (p->dump_dir_set) {
        printf("Note: run_dir=on, so dump_dir='%s' is ignored (dumps go into %s)\n",
               p->dump_dir, dump_dir);
    }
    /* lengths were checked above, so these copies cannot truncate */
    strcpy(p->output_file, g_data_dir);
    strcat(p->output_file, "/timeseries.csv");
    strcpy(p->dump_dir, dump_dir);

    char setup_copy[1500];
    if (p->continue_run && p->start_step > 0)
        snprintf(setup_copy, sizeof(setup_copy), "%s/setup_from_step%d.in", g_data_dir, p->start_step);
    else
        snprintf(setup_copy, sizeof(setup_copy), "%s/setup.in", g_data_dir);
    if (copy_file(input_file, setup_copy) != 0) {
        fprintf(stderr, "Warning: could not copy the input file into %s\n", setup_copy);
    }

    printf("Run folder: %s\n", g_run_path);
    return 0;
}

static int g_run_info_ok = 0;   /* write_run_info wrote the file */

void run_info_note(const char *fmt, ...)
{
    if (!g_run_info_ok) return;
    char path[1500];
    snprintf(path, sizeof(path), "%s/run_info.txt", g_data_dir);
    FILE *f = fopen(path, "a");
    if (!f) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fclose(f);
}

void write_run_info(const SimParams *p, const char *input_file, int n_particles)
{
    if (!p->run_dir) {
        return;
    }
    char path[1500];
    snprintf(path, sizeof(path), "%s/run_info.txt", g_data_dir);
    int append = p->continue_run && p->start_step > 0 && path_exists(path);
    FILE *f = fopen(path, append ? "a" : "w");
    if (!f) {
        return;
    }
    if (append) fprintf(f, "\n=== continued segment (continue_run=on) ===\n");
    time_t now = time(NULL);
    char when[64];
    strftime(when, sizeof(when), "%Y-%m-%d %H:%M:%S", localtime(&now));

    const char *init = p->init_mode == INIT_RANDOM_MAXWELLIAN ? "random"
                     : p->init_mode == INIT_FROM_FILE         ? "file"
                     :                                          "fortran_dump";
    fprintf(f, "started          %s\n", when);
    fprintf(f, "input file       %s   (copied here as setup.in)\n", input_file);
    fprintf(f, "backend          %s\n", p->backend == BACKEND_GPU ? "gpu" : "cpu");
    fprintf(f, "run_mode         %s\n", p->mode == RUN_MODE_GAMMA ? "gamma" : "conventional");
    if (p->mode == RUN_MODE_GAMMA) {
        fprintf(f, "Gamma            %.10g   (force coefficient gamma = Gamma/2 = %.10g)\n",
                p->coupling_gamma, p->gamma);
    } else {
        fprintf(f, "gamma            %.10g\n", p->gamma);
    }
    fprintf(f, "N                %d\n", n_particles);
    fprintf(f, "box_length       %.10g\n", p->box_length);
    if (p->box_aspect > 1)   /* md-sim-84 */
        fprintf(f, "box_aspect       %d   (L_z = %.10g)\n", p->box_aspect, p->box_length * p->box_aspect);
    fprintf(f, "rmin             %.10g\n", sqrt(p->rmin2));
    if (p->rmin2_attract > 0.0) fprintf(f, "rmin_attract     %.10g\n", sqrt(p->rmin2_attract));   /* md-sim-82 */
    if (p->species_power) {   /* md-sim-83 */
        fprintf(f, "species_power    every %d steps, pairs", p->species_power_interval);
        for (int k = 0; k < p->species_power_npair; k++) fprintf(f, " %d-%d", p->species_power_pair[k][0], p->species_power_pair[k][1]);
        fprintf(f, "\n");
    }
    if (p->force_method == FORCE_EWALD || p->force_method == FORCE_FMM) {
        fprintf(f, "rmax             not used (%s sums all periodic images)\n",   /* md-sim-45 */
                p->force_method == FORCE_EWALD ? "ewald" : "fmm");
    } else if (p->rmax2 < 1e17) {
        fprintf(f, "rmax             %.10g   (= %.4f L)\n", sqrt(p->rmax2), sqrt(p->rmax2) / p->box_length);
    } else {
        fprintf(f, "rmax             none (minimum image)\n");
    }
    fprintf(f, "dt               %.10g\n", p->dt);
    fprintf(f, "steps            %d .. %d\n", p->start_step, p->start_step + p->num_steps);
    fprintf(f, "init_mode        %s\n", init);
    if (p->init_mode == INIT_FROM_FILE) {
        fprintf(f, "init_file        %s\n", p->init_file);
    } else if (p->init_mode == INIT_FROM_FORTRAN_DUMP) {
        fprintf(f, "fortran_pos_file %s\n", p->fortran_pos_file);
        fprintf(f, "fortran_vel_file %s\n", p->fortran_vel_file);
    } else {
        fprintf(f, "random_seed      %u\n", p->random_seed);
    }
    for (int s = 0; s < p->num_species; s++) {
        const SpeciesParams *sp = &p->species[s];
        fprintf(f, "species %d        count=%d mass=%g charge=%g drift=(%g,%g,%g)\n",
                s, sp->count, sp->mass, sp->charge, sp->drift[0], sp->drift[1], sp->drift[2]);
    }
    fprintf(f, "output           timeseries.csv every %d steps\n", p->output_interval);
    if (p->energy_interval > p->output_interval)   /* md-sim-69 */
        fprintf(f, "energy           potential energy (energy, health, species_energy) every %d steps; nan on the rows between\n",
                p->energy_interval);
    if (p->force_method == FORCE_EWALD)
        fprintf(f, "force_method     ewald (periodic Coulomb + uniform background, tinfoil), tol=%g%s\n",
                p->ewald_tol, (p->ewald_alpha > 0 || p->ewald_rc > 0 || p->ewald_nmax > 0) ? " (with overrides)" : "");
    else if (p->force_method == FORCE_IMAGES)
        fprintf(f, "force_method     images (explicit periodic images within a sphere of radius rmax = %.4g L)\n",
                sqrt(p->rmax2) / p->box_length);
    else if (p->force_method == FORCE_FMM) {    /* md-sim-45: was printed as allpairs */
        char lev[160];
        if (p->fmm_level >= 0)
            snprintf(lev, sizeof lev, "%d (set in input or restart.in)", p->fmm_level);
        else if (p->backend == BACKEND_GPU && p->fmm_level_select == 0)
            snprintf(lev, sizeof lev, "auto, tune around the fmm_leaf=%d rule (chosen level in the log and restart.in)",
                     p->fmm_leaf);
        else
            snprintf(lev, sizeof lev, "auto, fmm_leaf=%d rule", p->fmm_leaf);
        fprintf(f, "force_method     fmm (periodic Coulomb + uniform background, Ewald convention), p=%d ws=%d, "
                   "leaf level %s\n", p->fmm_p, p->fmm_ws, lev);
    } else
        fprintf(f, "force_method     allpairs (minimum image)\n");
    if (p->backend == BACKEND_GPU)
        fprintf(f, "pair_precision   %s\n", !p->pair_precision ? "fp64"
                : p->force_method == FORCE_FMM
                ? "mixed (near field: fixed-point displacement + FP32 pair math; far field: compensated FP32 M2L)"
                : "mixed (fixed-point displacement, FP32 pair math, FP64 tile accumulation)");
    fprintf(f, "moments          %s  (frame=%s, every %d steps)\n", p->moments,
            p->moment_frame ? "total" : "random",
            p->moment_interval > 0 ? p->moment_interval : p->output_interval);
    if (p->entropy)   /* md-sim-80 */
        fprintf(f, "entropy          on  (moments %s, pair %s, every %d steps)\n", p->entropy_moments,
                p->entropy_pair ? "on" : "off", p->entropy_interval > 0 ? p->entropy_interval : p->output_interval);
    if (p->dump_interval > 0) {
        fprintf(f, "dumps            ../dump every %d steps (%s)\n", p->dump_interval,
                p->dump_format == DUMP_NATIVE ? "native" : p->dump_format == DUMP_FORTRAN ? "fortran" : "both");
    }
    fclose(f);
    g_run_info_ok = 1;
}

/* <data dir> = folder of output_file (run folder's <name>Data, or wherever
 * output_file points with run_dir=off) */
static void data_dir_of(const SimParams *p, char *buf, size_t len)
{
    strncpy(buf, p->output_file, len - 1);
    buf[len - 1] = '\0';
    char *slash = strrchr(buf, '/');
    if (slash) *slash = '\0'; else snprintf(buf, len, ".");
}

void write_status(const SimParams *p, const char *text)
{
    char dir[1024], path[1100];
    data_dir_of(p, dir, sizeof(dir));
    snprintf(path, sizeof(path), "%s/status", dir);
    FILE *f = fopen(path, "w");
    if (!f) return;
    time_t now = time(NULL);
    char when[64];
    strftime(when, sizeof(when), "%Y-%m-%d %H:%M:%S", localtime(&now));
    fprintf(f, "%s   (%s)\n", text, when);
    fclose(f);
}

/* keys that restart.in sets itself; dropped from the copied input */
static int restart_drops(const char *line)
{
    static const char *keys[] = { "init_mode", "init_file", "start_step", "num_steps", "continue_run",
                                  "energy_ref", "fortran_pos_file", "fortran_vel_file", "run_name",
                                  "run_root", "fmm_level", "fmm_smallbox", "bmom_vt", "posopt",
                                  "thermostat_nhc_state", NULL };
    while (*line == ' ' || *line == '\t') line++;
    if (strncmp(line, "# md_check: new_experiment", 26) == 0) return 1;
    for (int i = 0; keys[i]; i++) {
        size_t k = strlen(keys[i]);
        if (strncmp(line, keys[i], k) == 0 && line[k] == '=') return 1;
    }
    if (strncmp(line, "species", 7) == 0) {        /* species<k>_drift=... */
        const char *u = strchr(line, '_');
        const char *eq = strchr(line, '=');
        if (u && eq && u < eq && strncmp(u, "_drift=", 7) == 0) return 1;
    }
    return 0;
}

int write_restart_input(const SimParams *p, const char *input_file, const char *ckpt,
                        int global_step, int remaining, double energy_ref, char *out, size_t outlen)
{
    char dir[1024];
    data_dir_of(p, dir, sizeof(dir));
    snprintf(out, outlen, "%s/restart.in", dir);
    FILE *in = fopen(input_file, "r");
    if (!in) return -1;
    /* write to a temporary name first: the input being read may itself be restart.in */
    char tmp[1100];
    snprintf(tmp, sizeof(tmp), "%s.tmp", out);
    FILE *f = fopen(tmp, "w");
    if (!f) { fclose(in); return -1; }
    char line[8192];   /* md-sim-76: long thermostat_nhc_state lines */
    while (fgets(line, sizeof(line), in)) {
        if (restart_drops(line)) continue;
        if (strncmp(line, "# --- continuation written by md_sim", 36) == 0) break;   /* old tail */
        fputs(line, f);
    }
    fclose(in);
    time_t now = time(NULL);
    char when[64];
    strftime(when, sizeof(when), "%Y-%m-%d %H:%M:%S", localtime(&now));
    fprintf(f, "# --- continuation written by md_sim %s (stopped at step %d) ---\n", when, global_step);
    fprintf(f, "init_mode=file\ninit_file=%s\nstart_step=%d\nnum_steps=%d\ncontinue_run=on\nenergy_ref=%.17g\n",
            ckpt, global_step, remaining, energy_ref);
    if (p->force_method == FORCE_FMM && p->fmm_level >= 0)
        fprintf(f, "fmm_level=%d\n", p->fmm_level);   /* the level this run used (possibly tuned) */
    if (p->force_method == FORCE_FMM && p->pair_precision == 1 && p->fmm_smallbox >= 0)
        fprintf(f, "fmm_smallbox=%s\n", p->fmm_smallbox ? "fp64" : "image");   /* md-sim-40 */
    if (p->bmom && bmom_vt() > 0.0)
        fprintf(f, "bmom_vt=%.17g\n", bmom_vt());   /* hb1: same c = w/v_T scale in the continuation */
    if (p->posopt) fprintf(f, "posopt=off\n");   /* md-sim-72: the checkpoint is after the optimization */
    thermo_restart_lines(p, f, global_step);   /* md-sim-76: Nose-Hoover chain state */
    if (p->run_dir) {
        /* the run folder this segment wrote into */
        const char *base = strrchr(g_run_path, '/') ? strrchr(g_run_path, '/') + 1 : g_run_path;
        fprintf(f, "run_root=%s\nrun_name=%s\n", p->run_root, base);
    }
    fflush(f);
    fsync(fileno(f));   /* periodic checkpoints must survive a node failure */
    fclose(f);
    return rename(tmp, out);
}

/* keeps the header and every row whose first field (the global step) is <= last;
 * returns rows removed or -1 */
static int truncate_one(const char *path, int last)
{
    FILE *in = fopen(path, "r");
    if (!in) return 0;
    char line[8192];
    if (!fgets(line, sizeof(line), in) || strncmp(line, "step,", 5) != 0) { fclose(in); return 0; }
    /* first pass: anything to drop? (most continuations have nothing) */
    int drop = 0;
    while (fgets(line, sizeof(line), in)) {
        if (atol(line) > last) drop++;
    }
    if (drop == 0) { fclose(in); return 0; }
    rewind(in);
    char tmp[1500];
    snprintf(tmp, sizeof(tmp), "%s.trunc", path);
    FILE *o = fopen(tmp, "w");
    if (!o) { fclose(in); return -1; }
    int first = 1;
    /* rows are longer than 8 KB only for absurd moment sets; read by chunks anyway */
    int keep = 1, at_start = 1;
    while (fgets(line, sizeof(line), in)) {
        if (at_start) keep = first || atol(line) <= last;
        first = 0;
        if (keep) fputs(line, o);
        at_start = strchr(line, '\n') != NULL;
    }
    fclose(in);
    fflush(o);
    fsync(fileno(o));
    fclose(o);
    if (rename(tmp, path) != 0) return -1;
    return drop;
}

int truncate_csvs_after(const SimParams *p, int last_step)
{
    char dir[1024];
    data_dir_of(p, dir, sizeof(dir));
    DIR *d = opendir(dir);
    if (!d) return 0;
    int total = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        size_t n = strlen(e->d_name);
        if (n < 5 || strcmp(e->d_name + n - 4, ".csv") != 0) continue;
        char path[1400];
        snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
        int r = truncate_one(path, last_step);
        if (r < 0) {
            fprintf(stderr, "Error: could not truncate %s after step %d\n", path, last_step);
            closedir(d);
            return -1;
        }
        total += r;
    }
    closedir(d);
    return total;
}
