#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <sys/stat.h>
#include "dump.h"
#include "io.h"

int ensure_dir(const char *dir)
{
    char buf[512];
    size_t len = strlen(dir);
    if (len == 0 || len >= sizeof(buf)) {
        return -1;
    }
    memcpy(buf, dir, len + 1);

    for (size_t i = 1; i <= len; i++) {
        if (buf[i] == '/' || buf[i] == '\0') {
            char saved = buf[i];
            buf[i] = '\0';
            if (mkdir(buf, 0755) != 0 && errno != EEXIST) {
                fprintf(stderr, "Error: cannot create directory '%s'\n", buf);
                return -1;
            }
            buf[i] = saved;
        }
    }
    return 0;
}

/* Parses one DumpWrite line "<id>,<a>,<b>,<c>[,...]". Extra trailing columns
 * are tolerated (the Fortran reader itself declares a fourth velocity column
 * that DumpWrite never writes). Returns 0 on success. */
static int parse_dump_line(const char *line, long *id, double *a, double *b, double *c)
{
    char *end;
    *id = strtol(line, &end, 10);
    if (end == line || *end != ',') return -1;
    const char *p = end + 1;

    double *dst[3] = { a, b, c };
    for (int k = 0; k < 3; k++) {
        *dst[k] = strtod(p, &end);
        if (end == p) return -1;
        p = end;
        if (k < 2) {
            if (*p != ',') return -1;
            p++;
        }
    }
    return 0;
}

int read_fortran_dump(ParticleSystem *ps, const char *pos_file, const char *vel_file,
                      const SpeciesParams *species, int num_species, double box_length)
{
    if (num_species <= 0) {
        fprintf(stderr, "Error: fortran_dump needs species<k>_count/mass/charge (num_species >= 1)\n");
        return -1;
    }
    int n = 0;
    for (int s = 0; s < num_species; s++) {
        n += species[s].count;
    }
    if (n <= 0) {
        fprintf(stderr, "Error: fortran_dump: species counts sum to %d\n", n);
        return -1;
    }

    FILE *fp = fopen(pos_file, "r");
    if (!fp) {
        fprintf(stderr, "Error: cannot open Fortran position dump '%s'\n", pos_file);
        return -1;
    }
    FILE *fv = fopen(vel_file, "r");
    if (!fv) {
        fprintf(stderr, "Error: cannot open Fortran velocity dump '%s'\n", vel_file);
        fclose(fp);
        return -1;
    }

    if (particle_system_alloc(ps, n) != 0) {
        fprintf(stderr, "Error: allocation failed for n=%d\n", n);
        fclose(fp); fclose(fv);
        return -1;
    }

    /* species in order: first species[0].count particles are species 0, ... */
    int idx = 0;
    for (int s = 0; s < num_species; s++) {
        for (int k = 0; k < species[s].count; k++, idx++) {
            ps->mass[idx]       = species[s].mass;
            ps->charge[idx]     = species[s].charge;
            ps->species_id[idx] = s;
        }
    }

    char lp[256], lv[256];
    double tol = 1e-4 * box_length;
    double pmin = 1e300, pmax = -1e300;
    int i = 0;
    int bad = 0;

    while (i < n) {
        char *gp = fgets(lp, sizeof(lp), fp);
        char *gv = fgets(lv, sizeof(lv), fv);
        if (!gp || !gv) {
            fprintf(stderr,
                    "Error: Fortran dump has only %d particle line(s), but the species counts sum to %d.\n"
                    "       Check species<k>_count against Na/Nb of the run that wrote the dump.\n",
                    i, n);
            bad = 1;
            break;
        }
        long idp, idv;
        double x, y, z, vx, vy, vz;
        if (parse_dump_line(lp, &idp, &x, &y, &z) != 0
            || parse_dump_line(lv, &idv, &vx, &vy, &vz) != 0) {
            fprintf(stderr, "Error: malformed line %d in the Fortran dump\n", i + 1);
            bad = 1;
            break;
        }
        if (idp != i + 1 || idv != i + 1) {
            fprintf(stderr, "Error: Fortran dump line %d carries id %ld (pos) / %ld (vel), expected %d\n",
                    i + 1, idp, idv, i + 1);
            bad = 1;
            break;
        }

        ps->pos[i].x = x;  ps->pos[i].y = y;  ps->pos[i].z = z;
        ps->vel[i].x = vx; ps->vel[i].y = vy; ps->vel[i].z = vz;

        double lo = fmin(x, fmin(y, z)), hi = fmax(x, fmax(y, z));
        if (lo < pmin) pmin = lo;
        if (hi > pmax) pmax = hi;
        i++;
    }

    /* there must be nothing left in either file */
    if (!bad) {
        char extra[256];
        int more_p = 0, more_v = 0;
        while (fgets(extra, sizeof(extra), fp)) { if (extra[0] != '\n' && extra[0] != '\r') more_p = 1; }
        while (fgets(extra, sizeof(extra), fv)) { if (extra[0] != '\n' && extra[0] != '\r') more_v = 1; }
        if (more_p || more_v) {
            fprintf(stderr,
                    "Error: Fortran dump has MORE particle lines than the species counts sum to (%d).\n"
                    "       Check species<k>_count against Na/Nb of the run that wrote the dump.\n", n);
            bad = 1;
        }
    }

    if (!bad && (pmin < -tol || pmax > box_length + tol)) {
        fprintf(stderr,
                "Error: Fortran dump positions span [%.6f, %.6f] but the box is [0, %.6f].\n"
                "       The Fortran code keeps positions in [0, N^(1/3)), so this almost always means\n"
                "       the particle count or box length here does not match the run that wrote it\n"
                "       (positions reach %.4f, i.e. N ~ %.0f).\n",
                pmin, pmax, box_length, pmax, pmax * pmax * pmax);
        bad = 1;
    }

    fclose(fp);
    fclose(fv);
    if (bad) {
        particle_system_free(ps);
        return -1;
    }
    return 0;
}

static double wrap01(double x, double L)
{
    double w = x - L * floor(x / L);
    if (w >= L) w -= L;      /* guards the x == L roundoff case */
    if (w < 0.0) w = 0.0;
    return w;
}

int write_fortran_dump(const char *dir, double t, const ParticleSystem *ps, double box_length)
{
    if (ensure_dir(dir) != 0) {
        return -1;
    }
    char fpos[768], fvel[768];
    /* same naming as DumpWrite: '(A,F8.4,A)' -> "t=" + 8-wide fixed + suffix */
    snprintf(fpos, sizeof(fpos), "%s/t=%8.4f_pos.csv", dir, t);
    snprintf(fvel, sizeof(fvel), "%s/t=%8.4f_vel.csv", dir, t);

    FILE *fp = fopen(fpos, "w");
    FILE *fv = fopen(fvel, "w");
    if (!fp || !fv) {
        fprintf(stderr, "Error: cannot write Fortran dump in '%s'\n", dir);
        if (fp) fclose(fp);
        if (fv) fclose(fv);
        return -1;
    }
    /* same layout as DumpWrite: '(I0,3(A,ES25.10))' */
    for (int i = 0; i < ps->n; i++) {
        fprintf(fp, "%d,%25.10E,%25.10E,%25.10E\n", i + 1,
                wrap01(ps->pos[i].x, box_length),
                wrap01(ps->pos[i].y, box_length),
                wrap01(ps->pos[i].z, box_length));
        fprintf(fv, "%d,%25.10E,%25.10E,%25.10E\n", i + 1,
                ps->vel[i].x, ps->vel[i].y, ps->vel[i].z);
    }
    fclose(fp);
    fclose(fv);
    return 0;
}

int write_checkpoint(const char *dir, int step, const ParticleSystem *ps,
                     char *path_out, size_t path_len)
{
    if (ensure_dir(dir) != 0) {
        return -1;
    }
    char path[768];
    snprintf(path, sizeof(path), "%s/state_step%010d.in", dir, step);
    if (write_particles_file(path, ps) != 0) {
        return -1;
    }
    if (path_out && path_len > 0) {
        strncpy(path_out, path, path_len - 1);
        path_out[path_len - 1] = '\0';
    }
    return 0;
}
