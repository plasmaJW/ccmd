/* Reads the example Fortran dump, writes it back in Fortran format, and
 * requires the result to be BYTE-IDENTICAL to the original files -- which
 * checks the reader, the writer's number format, and its file naming at once. */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "params.h"
#include "particle.h"
#include "dump.h"

static int same_file(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    if (!fa || !fb) { if (fa) fclose(fa); if (fb) fclose(fb); return 0; }
    int ca, cb, same = 1;
    do { ca = fgetc(fa); cb = fgetc(fb); if (ca != cb) { same = 0; break; } } while (ca != EOF);
    fclose(fa); fclose(fb);
    return same;
}

int main(void)
{
    SpeciesParams sp[2];
    sp[0].count = 1024; sp[0].mass = 1.0; sp[0].charge = 1.0; sp[0].temperature = 0.0;
    sp[1].count = 1024; sp[1].mass = 1.0; sp[1].charge = 1.0; sp[1].temperature = 0.0;
    double L = cbrt(2048.0);

    ParticleSystem ps;
    if (read_fortran_dump(&ps, "input/fortran_example/t=  0.0010_pos.csv",
                               "input/fortran_example/t=  0.0010_vel.csv", sp, 2, L) != 0) {
        printf("FAIL: could not read the example Fortran dump\n");
        return 1;
    }
    if (write_fortran_dump("output/_fortran_roundtrip", 0.001, &ps, L) != 0) {
        printf("FAIL: could not write the Fortran dump\n");
        return 1;
    }
    particle_system_free(&ps);

    int ok_p = same_file("input/fortran_example/t=  0.0010_pos.csv", "output/_fortran_roundtrip/t=  0.0010_pos.csv");
    int ok_v = same_file("input/fortran_example/t=  0.0010_vel.csv", "output/_fortran_roundtrip/t=  0.0010_vel.csv");
    if (!ok_p || !ok_v) {
        printf("FAIL: Fortran dump round trip is not byte-identical (pos %s, vel %s)\n",
               ok_p ? "ok" : "DIFFERS", ok_v ? "ok" : "DIFFERS");
        return 1;
    }
    printf("PASS: Fortran dump read + write reproduces the original files byte-for-byte\n");
    return 0;
}
