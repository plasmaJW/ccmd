/* Strict input parsing: every shipped input file must parse without errors,
 * and each kind of malformed line must make read_params fail.
 * usage: tests/test_input_strict <input files...>
 * md-sim-48: particle state files that live next to the inputs (input/seeds/state_T*.in,
 * made by tools/seeds/make_state.py: first line = particle count, no key=value) are
 * skipped, and output/ is created if missing (a git checkout has no empty dirs). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <sys/stat.h>
#include "params.h"
#include "io.h"

/* a state file (positions/velocities), not a parameter file: the first line that is
 * not empty or a comment has no '=' and starts with a digit */
static int is_state_file(const char *fn)
{
    FILE *f = fopen(fn, "r");
    if (!f) return 0;
    char line[512];
    int state = 0;
    while (fgets(line, sizeof line, f)) {
        char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '#' || *s == '\n' || *s == '\r' || *s == '\0') continue;
        state = (strchr(s, '=') == NULL) && isdigit((unsigned char)*s);
        break;
    }
    fclose(f);
    return state;
}

static int parse_text(const char *text)
{
    const char *fn = "output/_strict_test.in";
    FILE *f = fopen(fn, "w");
    if (!f) { printf("     cannot write %s: %s\n", fn, strerror(errno)); return -2; }
    fputs(text, f);
    fclose(f);
    SimParams p;
    return read_params(fn, &p);
}

int main(int argc, char **argv)
{
    int fail = 0, nparsed = 0, nstate = 0;
    if (mkdir("output", 0755) != 0 && errno != EEXIST) { printf("FAIL: cannot create output/\n"); return 1; }
    for (int i = 1; i < argc; i++) {
        if (is_state_file(argv[i])) { nstate++; continue; }
        SimParams p;
        nparsed++;
        if (read_params(argv[i], &p) != 0) { printf("FAIL: %s does not parse\n", argv[i]); fail = 1; }
    }
    const char *good = "num_steps=10\ndt=0.001\nforce_method=ewald   # comment\nspecies0_drift=0.5,0,0\n";
    const char *bad[] = {
        "num_steps=1e5\n",                 /* atoi would give 1 */
        "dt = 0.001\n",                    /* key 'dt ' unknown */
        "force_method=ewlad\n",
        "pair_precision=mix\n",
        "continue_run=yes\n",
        "dt 0.001\n",                      /* no '=' */
        "species0_drift=0.5\n",
        "species0_masss=1\n",
        "unknown_key=3\n",
        "rmin2=abc\n",
    };
    if (parse_text(good) != 0) { printf("FAIL: a valid input was rejected\n"); fail = 1; }
    fflush(stderr);
    if (!getenv("STRICT_TEST_VERBOSE") && !freopen("/dev/null", "w", stderr)) return 2;   /* the expected error messages */
    for (size_t k = 0; k < sizeof(bad) / sizeof(bad[0]); k++) {
        if (parse_text(bad[k]) == 0) { printf("FAIL: accepted malformed input: %s", bad[k]); fail = 1; }
    }
    remove("output/_strict_test.in");
    if (!fail) printf("PASS: strict input parsing (%d inputs parse, %d state files skipped; %zu malformed kinds rejected)\n",
                      nparsed, nstate, sizeof(bad) / sizeof(bad[0]));
    return fail;
}
