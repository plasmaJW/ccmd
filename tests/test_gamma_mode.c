#include <stdio.h>
#include <math.h>
#include "params.h"
#include "mode.h"

int main(void)
{
    SimParams p;
    p.mode           = RUN_MODE_GAMMA;
    p.coupling_gamma = 10.0;
    p.num_species    = 2;

    p.species[0].count = 500; p.species[0].mass = 1.0; p.species[0].charge =  1.0; p.species[0].temperature = 1.0;
    p.species[1].count = 500; p.species[1].mass = 2.0; p.species[1].charge = -1.0; p.species[1].temperature = 0.5;

    resolve_gamma_mode(&p);

    int failed = 0;

    /* box_length = N_total^(1/3), N_total = 500+500 = 1000 -> box_length = 10 */
    double expected_box = cbrt(1000.0);
    if (fabs(p.box_length - expected_box) > 1e-9) {
        printf("FAIL: box_length = %.9f, expected %.9f\n", p.box_length, expected_box);
        failed = 1;
    }

    /* gamma = coupling_gamma / 2 */
    double expected_gamma = 10.0 / 2.0;
    if (fabs(p.gamma - expected_gamma) > 1e-9) {
        printf("FAIL: gamma = %.9f, expected %.9f\n", p.gamma, expected_gamma);
        failed = 1;
    }

    /* species temperature ratio is halved (v_T convention has a factor of 2) */
    if (fabs(p.species[0].temperature - 0.5) > 1e-9) {
        printf("FAIL: species[0].temperature = %.9f, expected 0.5\n", p.species[0].temperature);
        failed = 1;
    }
    if (fabs(p.species[1].temperature - 0.25) > 1e-9) {
        printf("FAIL: species[1].temperature = %.9f, expected 0.25\n", p.species[1].temperature);
        failed = 1;
    }

    /* the reported-temperature scale must undo the halving exactly, so that
     * scale * (halved temperature) == the temperature the user typed in */
    if (fabs(p.temperature_report_scale - 2.0) > 1e-9) {
        printf("FAIL: temperature_report_scale = %.9f, expected 2.0\n", p.temperature_report_scale);
        failed = 1;
    }
    if (fabs(p.species[0].temperature * p.temperature_report_scale - 1.0) > 1e-9
        || fabs(p.species[1].temperature * p.temperature_report_scale - 0.5) > 1e-9) {
        printf("FAIL: reported temperature does not round-trip to the input value\n");
        failed = 1;
    }

    /* mass and charge are already ratios/Z as given -- must be untouched */
    if (fabs(p.species[0].mass - 1.0) > 1e-9 || fabs(p.species[1].mass - 2.0) > 1e-9) {
        printf("FAIL: species mass should be unchanged by Gamma mode\n");
        failed = 1;
    }
    if (fabs(p.species[0].charge - 1.0) > 1e-9 || fabs(p.species[1].charge + 1.0) > 1e-9) {
        printf("FAIL: species charge should be unchanged by Gamma mode\n");
        failed = 1;
    }

    /* conventional mode must be a strict no-op */
    SimParams q;
    q.mode = RUN_MODE_CONVENTIONAL;
    q.box_length = 42.0;
    q.gamma = 3.0;
    q.num_species = 1;
    q.species[0].temperature = 7.0;
    q.temperature_report_scale = 1.0;
    resolve_gamma_mode(&q);
    if (q.box_length != 42.0 || q.gamma != 3.0 || q.species[0].temperature != 7.0
        || q.temperature_report_scale != 1.0) {
        printf("FAIL: RUN_MODE_CONVENTIONAL should leave params untouched\n");
        failed = 1;
    }

    if (failed) {
        return 1;
    }

    printf("PASS: Gamma-mode parameter translation matches hand-derived formulas\n");
    return 0;
}
