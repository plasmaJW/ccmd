#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "io.h"
#include "mode.h"

/* ---- strict parsing ------------------------------------------------------
 * Every malformed line is an ERROR (the run does not start): an unknown key,
 * an enum value that is not one of the allowed words, a number that is not
 * entirely a number (atoi("1e5") used to give 1), a line without '='.
 * Unattended batch jobs must not silently run with a default instead of what
 * the input meant. MD_LAX_INPUT=1 in the environment restores the old
 * warn-and-continue behaviour (the messages are still printed). */
static int g_input_errors = 0;
static void in_error(void) { g_input_errors++; }

static long in_int(const char *key, const char *v)
{
    char *end;
    long x = strtol(v, &end, 10);
    while (*end == ' ' || *end == '\t') end++;
    if (end == v || *end != '\0') {
        in_error();
        fprintf(stderr, "Error: %s=%s is not an integer\n", key, v);
    }
    return x;
}

static double in_dbl(const char *key, const char *v)
{
    char *end;
    double x = strtod(v, &end);
    while (*end == ' ' || *end == '\t') end++;
    if (end == v || *end != '\0') {
        in_error();
        fprintf(stderr, "Error: %s=%s is not a number\n", key, v);
    }
    return x;
}

int read_params(const char *filename, SimParams *p)
{
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        fprintf(stderr, "Error: cannot open input file '%s'\n", filename);
        return -1;
    }

    /* defaults, used for any key not present in the input file */
    p->num_steps       = 1000;
    p->dt              = 0.001;
    p->box_length      = 100.0;
    p->box_aspect      = 1;      /* md-sim-84 */
    p->kmodes          = 0;
    p->kmodes_m        = 10;
    p->kmodes_interval = 0;
    p->rmin2           = 0.01;
    p->rmin2_attract   = 0.0;    /* md-sim-82 */
    p->species_power   = 0;      /* md-sim-83 */
    p->species_power_interval = 0;
    p->species_power_npair = 1;
    p->species_power_pair[0][0] = 0; p->species_power_pair[0][1] = 1;
    p->rmax2           = 1.0e18; /* effectively no cutoff unless the user sets one */
    p->gamma           = 1.0;
    p->output_interval = 10;
    p->energy_interval = 0;
    strncpy(p->output_file, "output/trajectory.csv", sizeof(p->output_file) - 1);
    p->output_file[sizeof(p->output_file) - 1] = '\0';

    p->init_mode    = INIT_RANDOM_MAXWELLIAN;
    p->random_seed  = 12345;
    p->init_file[0] = '\0';
    p->num_species  = 1;
    for (int i = 0; i < MAX_SPECIES; i++) {
        p->species[i].count       = 0;
        p->species[i].mass        = 1.0;
        p->species[i].charge      = 1.0;
        p->species[i].temperature = 0.0;
        p->species[i].drift[0] = p->species[i].drift[1] = p->species[i].drift[2] = 0.0;
    }
    p->species[0].count       = 2;    /* default: small enough to eyeball */
    p->species[0].temperature = 1.0;

    p->mode           = RUN_MODE_CONVENTIONAL;
    p->coupling_gamma = 1.0;
    p->temperature_report_scale = 1.0; /* overwritten by resolve_gamma_mode in gamma mode */
    p->backend        = BACKEND_CPU;
    p->gpu_block_size = 256;
    p->gpu_count      = 1;
    p->fortran_pos_file[0] = '\0';
    p->fortran_vel_file[0] = '\0';
    p->dump_interval  = 0;
    strncpy(p->dump_dir, "output/dumps", sizeof(p->dump_dir) - 1);
    p->dump_dir[sizeof(p->dump_dir) - 1] = '\0';
    p->dump_format    = DUMP_NATIVE;
    p->start_step     = 0;
    p->run_dir        = 1;
    strncpy(p->run_root, "output", sizeof(p->run_root) - 1);
    p->run_root[sizeof(p->run_root) - 1] = '\0';
    p->run_name[0]    = '\0';
    p->output_file_set = 0;
    p->dump_dir_set    = 0;
    strncpy(p->moments, "M02 M03 M04 M11 M12 M13 M20 M21 M22 M30 M31 M32", sizeof(p->moments) - 1);
    p->moments[sizeof(p->moments) - 1] = '\0';
    p->moment_interval  = 0;
    p->moment_frame     = 0;
    p->progress_seconds = 10.0;
    p->wall_limit       = 0.0;
    p->checkpoint_seconds = 0.0;
    p->continue_run     = 0;
    p->energy_ref       = 0.0;
    p->force_method     = FORCE_ALLPAIRS;
    p->pair_precision   = 0;
    p->ewald_tol        = 1e-6;
    p->ewald_alpha      = 0.0;
    p->ewald_rc         = 0.0;
    p->ewald_nmax       = 0;
    p->rmax_box         = 0.0;
    p->fmm_p            = 8;
    p->fmm_ws           = 2;
    p->fmm_level        = -1;
    p->fmm_leaf         = 64;
    p->fmm_level_select = 0;
    p->fmm_smallbox     = -1;
    p->species_energy   = 0;
    p->stress           = 0;
    p->yukawa_kappa     = 0.0;
    p->kappa            = 0.0;
    p->entropy          = 0;
    p->entropy_interval = 0;
    strncpy(p->entropy_moments, "M02 M03 M04 M11 M20", sizeof(p->entropy_moments) - 1);
    p->entropy_moments[sizeof(p->entropy_moments) - 1] = '\0';
    p->entropy_pair     = 1;
    p->gr_count         = 0;
    p->gr_rmax          = 5.0;
    p->gr_bins          = 250;
    p->legacy_rescale   = 0;
    p->legacy_pe_factor = 2.0;
    p->thermostat_steps = 0;
    p->thermostat_interval = 10;
    p->thermostat_type = 0;            /* md-sim-76 */
    p->thermostat_tau = 1.0;
    p->thermostat_frame = 0;
    p->thermostat_nhc_chain = 3;
    p->thermostat_nhc_nstate = 0;
    p->vacf_interval    = 0;
    p->vacf_lags        = 200;
    p->vacf_start       = 0;
    p->vacf_frame       = 1;
    p->bfield           = 0.0;   /* hb1 */
    p->bfield_beta      = 0.0;
    p->bmom             = 0;
    p->bmom_vt          = 0.0;
    p->posopt             = 0;      /* md-sim-72 */
    p->posopt_temperature = 0.0;
    p->posopt_window      = 3.0;     /* md-sim-74: 10, 20, 200 before */
    p->posopt_scale_min   = 5.0;
    p->posopt_z           = 2.0;
    p->posopt_scale_max   = 20.0;
    p->posopt_kmax_ratio  = 20.0;   /* md-sim-75: 50 -> 20 */
    p->posopt_sample      = 0.05;
    p->posopt_cycle       = 1.0;
    p->posopt_cycles_min  = 10;
    p->posopt_cycles_max  = 100;

    char raw[8192];   /* md-sim-76: thermostat_nhc_state can be long */
    while (fgets(raw, sizeof(raw), fp)) {
        /* skip leading blanks, so indented comment lines (continuation
         * comments that happen to contain '=') are recognised as comments */
        char *line = raw;
        while (*line == ' ' || *line == '\t') {
            line++;
        }
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r' || line[0] == '\0') {
            continue; /* comment or blank line */
        }

        /* key = everything before the first '='; value = everything after
         * it, with trailing whitespace stripped. The value is NOT cut at
         * the first space, because file paths can contain spaces -- the
         * Fortran code names its dumps "t=  0.0010_pos.csv". */
        char key[128], value[600];
        char *eq = strchr(line, '=');
        if (!eq || eq == line || (size_t)(eq - line) >= sizeof(key)) {
            char shown[80];
            snprintf(shown, sizeof(shown), "%.79s", line);
            shown[strcspn(shown, "\r\n")] = '\0';
            in_error();
            fprintf(stderr, "Error: cannot read line '%s' in %s (expected key=value)\n", shown, filename);
            continue;
        }
        memcpy(key, line, (size_t)(eq - line));
        key[eq - line] = '\0';
        strncpy(value, eq + 1, sizeof(value) - 1);
        value[sizeof(value) - 1] = '\0';
        /* inline comment: a '#' preceded by whitespace ends the value.
         * (A '#' with no space before it is kept, so it can still appear
         * inside a path.) */
        for (char *c = value + 1; *c; c++) {
            if (*c == '#' && (c[-1] == ' ' || c[-1] == '\t')) {
                *c = '\0';
                break;
            }
        }
        for (size_t k = strlen(value); k > 0 && (value[k-1] == '\n' || value[k-1] == '\r'
                                               || value[k-1] == ' ' || value[k-1] == '\t'); k--) {
            value[k-1] = '\0';
        }

        if      (strcmp(key, "num_steps")       == 0) p->num_steps       = in_int(key, value);
        else if (strcmp(key, "dt")              == 0) p->dt              = in_dbl(key, value);
        else if (strcmp(key, "box_length")      == 0) p->box_length      = in_dbl(key, value);
        else if (strcmp(key, "box_aspect")      == 0) p->box_aspect      = in_int(key, value);   /* md-sim-84 */
        else if (strcmp(key, "kmodes") == 0) {   /* md-sim-84 */
            if      (strcmp(value, "on") == 0)  p->kmodes = 1;
            else if (strcmp(value, "off") == 0) p->kmodes = 0;
            else { in_error(); fprintf(stderr, "Error: kmodes must be on or off\n"); }
        }
        else if (strcmp(key, "kmodes_m")        == 0) p->kmodes_m        = in_int(key, value);   /* md-sim-84 */
        else if (strcmp(key, "kmodes_interval") == 0) p->kmodes_interval = in_int(key, value);   /* md-sim-84 */
        else if (strcmp(key, "rmin2")           == 0) p->rmin2           = in_dbl(key, value);
        else if (strcmp(key, "rmin2_attract")   == 0) p->rmin2_attract   = in_dbl(key, value);   /* md-sim-82 */
        else if (strcmp(key, "rmax2")           == 0) p->rmax2           = in_dbl(key, value);
        else if (strcmp(key, "gamma")           == 0) p->gamma           = in_dbl(key, value);
        else if (strcmp(key, "output_interval") == 0) p->output_interval = in_int(key, value);
        else if (strcmp(key, "energy_interval") == 0) p->energy_interval = in_int(key, value);   /* md-sim-69 */
        else if (strcmp(key, "output_file")     == 0) {
            strncpy(p->output_file, value, sizeof(p->output_file) - 1);
            p->output_file[sizeof(p->output_file) - 1] = '\0';
            p->output_file_set = 1;
        }
        else if (strcmp(key, "init_mode") == 0) {
            if      (strcmp(value, "random") == 0) p->init_mode = INIT_RANDOM_MAXWELLIAN;
            else if (strcmp(value, "file")   == 0) p->init_mode = INIT_FROM_FILE;
            else if (strcmp(value, "fortran_dump") == 0) p->init_mode = INIT_FROM_FORTRAN_DUMP;
            else { in_error(); fprintf(stderr, "Error: unknown init_mode '%s' (keeping default)\n", value); }
        }
        else if (strcmp(key, "init_file") == 0) {
            strncpy(p->init_file, value, sizeof(p->init_file) - 1);
            p->init_file[sizeof(p->init_file) - 1] = '\0';
        }
        else if (strcmp(key, "random_seed") == 0) p->random_seed = (unsigned int)in_int(key, value);
        else if (strcmp(key, "num_species") == 0) p->num_species = in_int(key, value);
        else if (strcmp(key, "run_mode") == 0) {
            if      (strcmp(value, "conventional") == 0) p->mode = RUN_MODE_CONVENTIONAL;
            else if (strcmp(value, "gamma")        == 0) p->mode = RUN_MODE_GAMMA;
            else { in_error(); fprintf(stderr, "Error: unknown run_mode '%s' (keeping default)\n", value); }
        }
        else if (strcmp(key, "coupling_gamma") == 0) p->coupling_gamma = in_dbl(key, value);
        else if (strcmp(key, "backend") == 0) {
            if      (strcmp(value, "cpu") == 0) p->backend = BACKEND_CPU;
            else if (strcmp(value, "gpu") == 0) p->backend = BACKEND_GPU;
            else { in_error(); fprintf(stderr, "Error: unknown backend '%s' (keeping cpu)\n", value); }
        }
        else if (strcmp(key, "gpu_block_size") == 0) p->gpu_block_size = in_int(key, value);
        else if (strcmp(key, "gpu_count") == 0) p->gpu_count = in_int(key, value);   /* md-sim-55 */
        else if (strcmp(key, "fortran_pos_file") == 0) {
            strncpy(p->fortran_pos_file, value, sizeof(p->fortran_pos_file) - 1);
            p->fortran_pos_file[sizeof(p->fortran_pos_file) - 1] = '\0';
        }
        else if (strcmp(key, "fortran_vel_file") == 0) {
            strncpy(p->fortran_vel_file, value, sizeof(p->fortran_vel_file) - 1);
            p->fortran_vel_file[sizeof(p->fortran_vel_file) - 1] = '\0';
        }
        else if (strcmp(key, "dump_interval") == 0) p->dump_interval = in_int(key, value);
        else if (strcmp(key, "dump_dir") == 0) {
            strncpy(p->dump_dir, value, sizeof(p->dump_dir) - 1);
            p->dump_dir[sizeof(p->dump_dir) - 1] = '\0';
            p->dump_dir_set = 1;
        }
        else if (strcmp(key, "dump_format") == 0) {
            if      (strcmp(value, "native")  == 0) p->dump_format = DUMP_NATIVE;
            else if (strcmp(value, "fortran") == 0) p->dump_format = DUMP_FORTRAN;
            else if (strcmp(value, "both")    == 0) p->dump_format = DUMP_BOTH;
            else { in_error(); fprintf(stderr, "Error: unknown dump_format '%s' (keeping native)\n", value); }
        }
        else if (strcmp(key, "start_step") == 0) p->start_step = in_int(key, value);
        else if (strcmp(key, "run_dir") == 0) {
            if      (strcmp(value, "on")  == 0) p->run_dir = 1;
            else if (strcmp(value, "off") == 0) p->run_dir = 0;
            else { in_error(); fprintf(stderr, "Error: run_dir must be on or off (keeping on)\n"); }
        }
        else if (strcmp(key, "run_root") == 0) {
            strncpy(p->run_root, value, sizeof(p->run_root) - 1);
            p->run_root[sizeof(p->run_root) - 1] = '\0';
        }
        else if (strcmp(key, "run_name") == 0) {
            strncpy(p->run_name, value, sizeof(p->run_name) - 1);
            p->run_name[sizeof(p->run_name) - 1] = '\0';
        }
        else if (strcmp(key, "moments") == 0) {
            strncpy(p->moments, value, sizeof(p->moments) - 1);
            p->moments[sizeof(p->moments) - 1] = '\0';
        }
        else if (strcmp(key, "moment_interval") == 0) p->moment_interval = in_int(key, value);
        else if (strcmp(key, "moment_frame") == 0) {
            if      (strcmp(value, "random") == 0) p->moment_frame = 0;
            else if (strcmp(value, "total")  == 0) p->moment_frame = 1;
            else { in_error(); fprintf(stderr, "Error: moment_frame must be random or total (keeping random)\n"); }
        }
        else if (strcmp(key, "progress_seconds") == 0) p->progress_seconds = in_dbl(key, value);
        else if (strcmp(key, "wall_limit") == 0) {
            int h = 0, m = 0, s = 0;
            if (sscanf(value, "%d:%d:%d", &h, &m, &s) == 3) p->wall_limit = 3600.0 * h + 60.0 * m + s;
            else p->wall_limit = in_dbl(key, value);
        }
        else if (strcmp(key, "checkpoint_seconds") == 0) {
            int h = 0, m = 0, s = 0;
            if (sscanf(value, "%d:%d:%d", &h, &m, &s) == 3) p->checkpoint_seconds = 3600.0 * h + 60.0 * m + s;
            else p->checkpoint_seconds = in_dbl(key, value);
        }
        else if (strcmp(key, "continue_run") == 0) {
            if      (strcmp(value, "on")  == 0) p->continue_run = 1;
            else if (strcmp(value, "off") == 0) p->continue_run = 0;
            else { in_error(); fprintf(stderr, "Error: continue_run must be on or off (keeping off)\n"); }
        }
        else if (strcmp(key, "energy_ref") == 0) p->energy_ref = in_dbl(key, value);
        else if (strcmp(key, "force_method") == 0) {
            if      (strcmp(value, "allpairs") == 0) p->force_method = FORCE_ALLPAIRS;
            else if (strcmp(value, "ewald")    == 0) p->force_method = FORCE_EWALD;
            else if (strcmp(value, "images")   == 0) p->force_method = FORCE_IMAGES;
            else if (strcmp(value, "fmm")      == 0) p->force_method = FORCE_FMM;
            else { in_error(); fprintf(stderr, "Error: force_method must be allpairs, ewald, images or fmm (keeping allpairs)\n"); }
        }
        else if (strcmp(key, "pair_precision") == 0) {
            if      (strcmp(value, "fp64")  == 0) p->pair_precision = 0;
            else if (strcmp(value, "mixed") == 0) p->pair_precision = 1;
            else { in_error(); fprintf(stderr, "Error: pair_precision must be fp64 or mixed (keeping fp64)\n"); }
        }
        else if (strcmp(key, "ewald_tol")   == 0) p->ewald_tol   = in_dbl(key, value);
        else if (strcmp(key, "ewald_alpha") == 0) p->ewald_alpha = in_dbl(key, value);
        else if (strcmp(key, "ewald_rc")    == 0) p->ewald_rc    = in_dbl(key, value);
        else if (strcmp(key, "ewald_nmax")  == 0) p->ewald_nmax  = in_int(key, value);
        else if (strcmp(key, "rmax_box")    == 0) p->rmax_box    = in_dbl(key, value);
        else if (strcmp(key, "fmm_p")       == 0) p->fmm_p       = in_int(key, value);
        else if (strcmp(key, "fmm_ws")      == 0) p->fmm_ws      = in_int(key, value);
        else if (strcmp(key, "fmm_level")   == 0) p->fmm_level   = in_int(key, value);
        else if (strcmp(key, "fmm_leaf")    == 0) p->fmm_leaf    = in_int(key, value);
        else if (strcmp(key, "fmm_smallbox") == 0) {
            if      (strcmp(value, "auto")  == 0) p->fmm_smallbox = -1;
            else if (strcmp(value, "image") == 0) p->fmm_smallbox = 0;
            else if (strcmp(value, "fp64")  == 0) p->fmm_smallbox = 1;
            else { in_error(); fprintf(stderr, "Error: fmm_smallbox must be auto, image or fp64 (keeping auto)\n"); }
        }
        else if (strcmp(key, "fmm_level_select") == 0) {
            if      (strcmp(value, "tune") == 0) p->fmm_level_select = 0;
            else if (strcmp(value, "leaf") == 0) p->fmm_level_select = 1;
            else { in_error(); fprintf(stderr, "Error: fmm_level_select must be tune or leaf (keeping tune)\n"); }
        }
        else if (strcmp(key, "yukawa_kappa") == 0) p->yukawa_kappa = in_dbl(key, value);   /* md-sim-71 */
        else if (strcmp(key, "stress") == 0) {        /* md-sim-47 */
            if      (strcmp(value, "on") == 0)  p->stress = 1;
            else if (strcmp(value, "off") == 0) p->stress = 0;
            else { in_error(); fprintf(stderr, "Error: stress must be on or off\n"); }
        }
        else if (strcmp(key, "species_power") == 0) {   /* md-sim-83 */
            if      (strcmp(value, "on") == 0)  p->species_power = 1;
            else if (strcmp(value, "off") == 0) p->species_power = 0;
            else { in_error(); fprintf(stderr, "Error: species_power must be on or off\n"); }
        }
        else if (strcmp(key, "species_power_interval") == 0) p->species_power_interval = in_int(key, value);   /* md-sim-83 */
        else if (strcmp(key, "species_power_pairs") == 0) {   /* md-sim-83: e.g. 0-1 or 0-1,0-2 */
            int np = 0, ok = 1;
            const char *c = value;
            while (*c && ok) {
                int a, b, used = 0;
                if (np >= 4 || sscanf(c, " %d - %d%n", &a, &b, &used) != 2) { ok = 0; break; }
                p->species_power_pair[np][0] = a; p->species_power_pair[np][1] = b; np++;
                c += used;
                while (*c == ' ' || *c == '\t') c++;
                if (*c == ',') c++;
                else if (*c) ok = 0;
            }
            if (!ok || np == 0) { in_error(); fprintf(stderr, "Error: species_power_pairs must be like 0-1 or 0-1,0-2 (at most 4 pairs)\n"); }
            else p->species_power_npair = np;
        }
        else if (strcmp(key, "species_energy") == 0) {
            if      (strcmp(value, "on") == 0)  p->species_energy = 1;
            else if (strcmp(value, "off") == 0) p->species_energy = 0;
            else { in_error(); fprintf(stderr, "Error: species_energy must be on or off\n"); }
        }
        else if (strcmp(key, "entropy") == 0) {   /* md-sim-80 */
            if      (strcmp(value, "on") == 0)  p->entropy = 1;
            else if (strcmp(value, "off") == 0) p->entropy = 0;
            else { in_error(); fprintf(stderr, "Error: entropy must be on or off\n"); }
        }
        else if (strcmp(key, "entropy_pair") == 0) {
            if      (strcmp(value, "on") == 0)  p->entropy_pair = 1;
            else if (strcmp(value, "off") == 0) p->entropy_pair = 0;
            else { in_error(); fprintf(stderr, "Error: entropy_pair must be on or off\n"); }
        }
        else if (strcmp(key, "entropy_interval") == 0) p->entropy_interval = in_int(key, value);
        else if (strcmp(key, "entropy_moments") == 0) {
            strncpy(p->entropy_moments, value, sizeof(p->entropy_moments) - 1);
            p->entropy_moments[sizeof(p->entropy_moments) - 1] = '\0';
        }
        else if (strcmp(key, "gr_steps") == 0) {
            p->gr_count = 0;
            char tmp[600]; strncpy(tmp, value, sizeof(tmp) - 1); tmp[sizeof(tmp) - 1] = '\0';
            for (char *tok = strtok(tmp, ", "); tok; tok = strtok(NULL, ", ")) {
                if (p->gr_count >= 32) { in_error(); fprintf(stderr, "Error: gr_steps: at most 32 steps\n"); break; }
                p->gr_steps[p->gr_count++] = in_int(key, tok);   /* md-sim-41: strict like other integer keys */
            }
        }
        else if (strcmp(key, "gr_rmax") == 0) p->gr_rmax = in_dbl(key, value);
        else if (strcmp(key, "gr_bins") == 0) p->gr_bins = in_int(key, value);
        else if (strcmp(key, "legacy_rescale") == 0) {
            if      (strcmp(value, "off") == 0)          p->legacy_rescale = 0;
            else if (strcmp(value, "sum") == 0)          p->legacy_rescale = 1;
            else if (strcmp(value, "massweighted") == 0) p->legacy_rescale = 2;
            else { in_error(); fprintf(stderr, "Error: legacy_rescale must be off, sum or massweighted\n"); }
        }
        else if (strcmp(key, "legacy_pe_factor") == 0) p->legacy_pe_factor = in_dbl(key, value);
        else if (strcmp(key, "thermostat_steps") == 0) p->thermostat_steps = in_int(key, value);
        else if (strcmp(key, "thermostat_interval") == 0) p->thermostat_interval = in_int(key, value);
        else if (strcmp(key, "thermostat_type") == 0) {          /* md-sim-76 */
            if      (strcmp(value, "rescale") == 0)  p->thermostat_type = 0;
            else if (strcmp(value, "andersen") == 0) p->thermostat_type = 1;
            else if (strcmp(value, "langevin") == 0) p->thermostat_type = 2;
            else if (strcmp(value, "nhc") == 0)      p->thermostat_type = 3;
            else { in_error(); fprintf(stderr, "Error: thermostat_type must be rescale, andersen, langevin or nhc\n"); }
        }
        else if (strcmp(key, "thermostat_tau") == 0) p->thermostat_tau = in_dbl(key, value);
        else if (strcmp(key, "thermostat_frame") == 0) {
            if      (strcmp(value, "species") == 0) p->thermostat_frame = 0;
            else if (strcmp(value, "lab") == 0)     p->thermostat_frame = 1;
            else { in_error(); fprintf(stderr, "Error: thermostat_frame must be species or lab\n"); }
        }
        else if (strcmp(key, "thermostat_nhc_chain") == 0) p->thermostat_nhc_chain = in_int(key, value);
        else if (strcmp(key, "thermostat_nhc_state") == 0) {
            int k = 0;
            char buf[8192];
            strncpy(buf, value, sizeof(buf) - 1); buf[sizeof(buf) - 1] = '\0';
            for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
                char *end;
                double x = strtod(tok, &end);
                while (*end == ' ' || *end == '\t') end++;
                if (end == tok || *end != '\0' || k >= 2 * MAX_SPECIES * 8) {
                    in_error(); fprintf(stderr, "Error: thermostat_nhc_state: bad list\n"); break;
                }
                p->thermostat_nhc_state[k++] = x;
            }
            p->thermostat_nhc_nstate = k;
        }
        else if (strcmp(key, "vacf_interval") == 0) {
            p->vacf_interval = in_int(key, value);
            if (p->vacf_interval < 0) { in_error(); fprintf(stderr, "Error: vacf_interval must be >= 0 (0 = off)\n"); }
        }
        else if (strcmp(key, "vacf_lags") == 0) {   /* md-sim-42: range checked while reading, like other keys */
            p->vacf_lags = in_int(key, value);
            if (p->vacf_lags < 1 || p->vacf_lags > 4096) { in_error(); fprintf(stderr, "Error: vacf_lags must be 1..4096\n"); }
        }
        else if (strcmp(key, "vacf_start") == 0) {
            p->vacf_start = in_int(key, value);
            if (p->vacf_start < 0) { in_error(); fprintf(stderr, "Error: vacf_start must be >= 0 (global step)\n"); }
        }
        else if (strcmp(key, "vacf_frame") == 0) {
            if      (strcmp(value, "species") == 0) p->vacf_frame = 1;
            else if (strcmp(value, "lab") == 0)     p->vacf_frame = 0;
            else { in_error(); fprintf(stderr, "Error: vacf_frame must be species or lab\n"); }
        }
        else if (strcmp(key, "bfield") == 0) p->bfield = in_dbl(key, value);            /* hb1 */
        else if (strcmp(key, "bfield_beta") == 0) {
            p->bfield_beta = in_dbl(key, value);
            if (p->bfield_beta < 0.0) { in_error(); fprintf(stderr, "Error: bfield_beta must be >= 0\n"); }
        }
        else if (strcmp(key, "bmom") == 0) {
            if      (strcmp(value, "on") == 0)  p->bmom = 1;
            else if (strcmp(value, "off") == 0) p->bmom = 0;
            else { in_error(); fprintf(stderr, "Error: bmom must be on or off\n"); }
        }
        else if (strcmp(key, "bmom_vt") == 0) p->bmom_vt = in_dbl(key, value);
        else if (strcmp(key, "posopt") == 0) {         /* md-sim-72 */
            if      (strcmp(value, "off") == 0)      p->posopt = 0;
            else if (strcmp(value, "two_temp") == 0) p->posopt = 1;
            else if (strcmp(value, "one_temp") == 0) p->posopt = 2;
            else { in_error(); fprintf(stderr, "Error: posopt must be off, two_temp or one_temp\n"); }
        }
        else if (strcmp(key, "posopt_temperature") == 0) p->posopt_temperature = in_dbl(key, value);
        else if (strcmp(key, "posopt_window") == 0)      p->posopt_window      = in_dbl(key, value);
        else if (strcmp(key, "posopt_z") == 0)           p->posopt_z           = in_dbl(key, value);
        else if (strcmp(key, "posopt_scale_min") == 0)   p->posopt_scale_min   = in_dbl(key, value);
        else if (strcmp(key, "posopt_scale_max") == 0)   p->posopt_scale_max   = in_dbl(key, value);
        else if (strcmp(key, "posopt_sample") == 0)      p->posopt_sample      = in_dbl(key, value);
        else if (strcmp(key, "posopt_cycle") == 0)       p->posopt_cycle       = in_dbl(key, value);
        else if (strcmp(key, "posopt_cycles_min") == 0)  p->posopt_cycles_min  = in_int(key, value);
        else if (strcmp(key, "posopt_cycles_max") == 0)  p->posopt_cycles_max  = in_int(key, value);
        else if (strcmp(key, "posopt_kmax_ratio") == 0)  p->posopt_kmax_ratio  = in_dbl(key, value);
        else if (strncmp(key, "species", 7) == 0) {
            int idx;
            char field[32];
            if (sscanf(key, "species%d_%31s", &idx, field) == 2
                && idx >= 0 && idx < MAX_SPECIES) {
                if      (strcmp(field, "count")       == 0) p->species[idx].count       = in_int(key, value);
                else if (strcmp(field, "mass")        == 0) p->species[idx].mass        = in_dbl(key, value);
                else if (strcmp(field, "charge")      == 0) p->species[idx].charge      = in_dbl(key, value);
                else if (strcmp(field, "temperature") == 0) p->species[idx].temperature = in_dbl(key, value);
                else if (strcmp(field, "drift") == 0) {
                    double u[3];
                    if (sscanf(value, " %lf , %lf , %lf", &u[0], &u[1], &u[2]) == 3) {
                        p->species[idx].drift[0] = u[0];
                        p->species[idx].drift[1] = u[1];
                        p->species[idx].drift[2] = u[2];
                    } else {
                        in_error(); fprintf(stderr, "Error: %s must be three comma-separated numbers, "
                                        "e.g. 2.0,0,0 (ignored)\n", key);
                    }
                }
                else { in_error(); fprintf(stderr, "Error: unknown species field '%s' in key '%s'\n", field, key); }
            } else {
                in_error(); fprintf(stderr, "Error: could not parse species key '%s'\n", key);
            }
        }
        else {
            in_error(); fprintf(stderr, "Error: unknown parameter '%s' in %s (ignored)\n", key, filename);
        }
    }

    fclose(fp);

    if (p->gpu_count < 1 || p->gpu_count > 8) {   /* md-sim-55 */
        in_error(); fprintf(stderr, "Error: gpu_count=%d (1 to 8)\n", p->gpu_count);
    } else if (p->gpu_count > 1 && p->backend != BACKEND_GPU) {
        in_error(); fprintf(stderr, "Error: gpu_count=%d needs backend=gpu\n", p->gpu_count);
    } else if (p->gpu_count > 1 && p->force_method == FORCE_EWALD) {   /* md-sim-58: FMM allowed */
        in_error();
        fprintf(stderr, "Error: gpu_count > 1 needs force_method=fmm, allpairs or images "
                        "(Ewald runs on one GPU; docs/MULTI_GPU.txt)\n");
    }
    if (p->rmin2_attract < 0.0) { in_error(); fprintf(stderr, "Error: rmin2_attract must be >= 0 (0 = attractive pairs use rmin2)\n"); }   /* md-sim-82 */
    /* md-sim-71: Yukawa with all-pairs (minimum image) or Ewald only; no virial yet */
    if (p->yukawa_kappa < 0.0) { in_error(); fprintf(stderr, "Error: yukawa_kappa must be >= 0 (kappa r0; 0 = Coulomb)\n"); }
    if (p->yukawa_kappa > 0.0 && p->force_method != FORCE_ALLPAIRS && p->force_method != FORCE_EWALD) {
        in_error();
        fprintf(stderr, "Error: yukawa_kappa > 0 needs force_method=allpairs or ewald (docs/YUKAWA.txt)\n");
    }
    if (p->yukawa_kappa > 0.0 && p->stress) {
        in_error();
        fprintf(stderr, "Error: stress=on is not implemented for the Yukawa pair (yukawa_kappa > 0)\n");
    }
    if (p->stress && p->force_method != FORCE_EWALD && p->force_method != FORCE_FMM) {
        in_error();
        fprintf(stderr, "Error: stress=on needs force_method=ewald or fmm (the virial of the periodic Coulomb system)\n");
    }

    /* md-sim-76: thermostats */
    if (p->thermostat_type != 0) {
        if (p->thermostat_tau <= 0.0) { in_error(); fprintf(stderr, "Error: thermostat_tau must be > 0 (plasma periods)\n"); }
        if (p->thermostat_nhc_chain < 1 || p->thermostat_nhc_chain > 8) { in_error(); fprintf(stderr, "Error: thermostat_nhc_chain must be 1..8\n"); }
        if (p->legacy_rescale) { in_error(); fprintf(stderr, "Error: thermostat_type=%s with legacy_rescale\n", p->thermostat_type == 1 ? "andersen" : p->thermostat_type == 2 ? "langevin" : "nhc"); }
    }
    if (p->thermostat_nhc_nstate > 0 && p->thermostat_type != 3) {
        in_error(); fprintf(stderr, "Error: thermostat_nhc_state needs thermostat_type=nhc\n");
    }

    /* md-sim-72: position optimization */
    if (p->posopt) {
        if (p->continue_run) { in_error(); fprintf(stderr, "Error: posopt with continue_run=on (a continuation starts from the optimized state; restart.in sets posopt=off)\n"); }
        if (p->thermostat_steps > 0) { in_error(); fprintf(stderr, "Error: posopt and thermostat_steps together (posopt is the preparation)\n"); }
        if (p->legacy_rescale) { in_error(); fprintf(stderr, "Error: posopt with legacy_rescale\n"); }
        if (p->posopt_window <= 0.0 || p->posopt_scale_min < 0.0 || p->posopt_scale_max < p->posopt_window ||
            p->posopt_scale_max < p->posopt_scale_min || p->posopt_sample <= 0.0 ||
            p->posopt_sample * 3.0 > p->posopt_window || p->posopt_cycle <= 0.0 || p->posopt_z <= 0.0 ||
            !((p->posopt_cycles_min == 0 && p->posopt_cycles_max == 0) ||
              (p->posopt_cycles_min >= 2 && p->posopt_cycles_max >= p->posopt_cycles_min))) {
            in_error();
            fprintf(stderr, "Error: posopt settings: need posopt_window > 0, posopt_scale_max >= posopt_window and >= posopt_scale_min >= 0, "
                            "0 < 3 posopt_sample <= posopt_window, posopt_cycle > 0, posopt_z > 0, "
                            "2 <= posopt_cycles_min <= posopt_cycles_max (or both 0: no stage 2)\n");
        }
    }

    /* md-sim-83: species_power */
    if (p->species_power) {
        if (p->species_power_interval <= 0) { in_error(); fprintf(stderr, "Error: species_power=on needs species_power_interval > 0 (steps)\n"); }
        if (p->num_species < 2) { in_error(); fprintf(stderr, "Error: species_power=on needs num_species >= 2\n"); }
        for (int k = 0; k < p->species_power_npair; k++) {
            int a = p->species_power_pair[k][0], b = p->species_power_pair[k][1];
            if (a < 0 || b < 0 || a >= p->num_species || b >= p->num_species || a == b) {
                in_error(); fprintf(stderr, "Error: species_power_pairs: pair %d-%d needs two different species below num_species=%d\n", a, b, p->num_species);
            }
        }
    }

    /* md-sim-84: box_aspect, kmodes (docs/BOX_ASPECT.txt, docs/KMODES.txt) */
    if (p->box_aspect < 1 || p->box_aspect > 4096) {
        in_error(); fprintf(stderr, "Error: box_aspect=%d must be an integer 1..4096 (L_z / L_x)\n", p->box_aspect);
    } else if (p->box_aspect > 1) {
        const char *why = NULL;
        if (p->gr_count > 0)                  why = "gr_steps (g(r) assumes a cubic box)";
        else if (p->entropy)                  why = "entropy=on";
        else if (p->posopt)                   why = "posopt";
        else if (p->dump_interval > 0 && (p->dump_format == DUMP_FORTRAN || p->dump_format == DUMP_BOTH)) why = "dump_format=fortran or both";
        else if (p->init_mode == INIT_FROM_FORTRAN_DUMP) why = "init_mode=fortran_dump";
        else if (p->gpu_count > 1)            why = "gpu_count > 1";
        else if (p->backend == BACKEND_GPU && p->force_method != FORCE_EWALD && p->force_method != FORCE_FMM) why = "backend=gpu with force_method allpairs or images (on the GPU only Ewald and FMM take a box_aspect; use backend=cpu)";
        if (why) { in_error(); fprintf(stderr, "Error: box_aspect=%d > 1 does not work with %s in this version (docs/BOX_ASPECT.txt)\n", p->box_aspect, why); }
    }
    if (p->kmodes) {
        if (p->kmodes_interval <= 0) { in_error(); fprintf(stderr, "Error: kmodes=on needs kmodes_interval > 0 (steps)\n"); }
        if (p->kmodes_m < 1 || p->kmodes_m > 4096) { in_error(); fprintf(stderr, "Error: kmodes_m=%d must be 1..4096\n", p->kmodes_m); }
    }

    /* md-sim-69: rows between energy steps carry no potential energy, so energy steps must be output rows */
    if (p->energy_interval < 0 || (p->energy_interval > 0 && p->output_interval > 0 && p->energy_interval % p->output_interval != 0)) {
        in_error();
        fprintf(stderr, "Error: energy_interval=%d must be 0 (every output row) or a multiple of output_interval=%d\n",
                p->energy_interval, p->output_interval);
    }

    if (g_input_errors > 0) {
        const char *lax = getenv("MD_LAX_INPUT");
        if (lax && atoi(lax) > 0) {
            fprintf(stderr, "MD_LAX_INPUT set: continuing despite %d input error(s) above "
                            "(defaults used for those lines)\n", g_input_errors);
        } else {
            fprintf(stderr, "%d input error(s) in %s -- not starting. Fix the lines above "
                            "(or set MD_LAX_INPUT=1 to run with defaults for them).\n",
                    g_input_errors, filename);
            return -1;
        }
    }

    resolve_gamma_mode(p); /* no-op unless run_mode=gamma */

    return 0;
}
