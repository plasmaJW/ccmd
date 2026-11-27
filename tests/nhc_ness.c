/* md-sim-78: the Nose-Hoover chain integrator of src/thermo.c in a two-temperature steady state.
 * The two species exchange heat at a fixed rate (a model of the collisional exchange: dK_hot/dt =
 * -rate (K_hot - K_cold)/2), each species is held by its own NHC at its own temperature, and the
 * extended energy K_hot + K_cold + E_thermostat must stay constant.
 *   chain 1 (plain NH per species): conserved to ~1e-6 and both temperatures within 3 % of the targets
 *   chain 3: printed only (the documented failure: the temperatures drift together and, for N_s 40960,
 *            the extended energy is not conserved), docs/THERMOSTAT.txt 9
 * Settings of a two-temperature test (equal masses): N_s 40960, targets 0.5 and 0.25 (code units), dt 0.002, tau 1.585 (1 t_p
 * at Gamma 2.5), 7927 steps, exchange rate 2 per time unit.
 * usage: tests/nhc_ness (exit 0 = PASS) */
#include "../src/thermo.c"

static int run(int M, int ns_count, double rate, double *t0, double *t1, double *drift, double *vmax)
{
    const double dt = 0.002, tau = 1.585, T[2] = { 0.5, 0.25 };
    const double g = 3.0 * (ns_count - 1), w = tau / (2.0 * M_PI);
    double K[2] = { 0.5 * g * T[0], 0.5 * g * T[1] };
    memset(g_xi, 0, sizeof(g_xi)); memset(g_v, 0, sizeof(g_v));
    for (int s = 0; s < 2; s++) {
        g_dof[s] = g;
        for (int k = 0; k < M; k++) g_Q[s][k] = (k == 0 ? g : 1.0) * T[s] * w * w;
    }
    double eth0 = 0.0, eth = 0.0;
    *vmax = 0.0;
    for (int n = 0; n <= 7927; n++) {
        if (n > 0) {
            const double dq = rate * dt * (K[0] - K[1]) / 2.0;
            K[0] -= dq; K[1] += dq;
            for (int s = 0; s < 2; s++) {
                const double f = nhc_propagate(s, M, T[s], 2.0 * K[s], dt);
                K[s] *= f * f;
            }
        }
        eth = 0.0;
        for (int s = 0; s < 2; s++) {
            for (int k = 0; k < M; k++) {
                eth += 0.5 * g_Q[s][k] * g_v[s][k] * g_v[s][k];
                if (fabs(g_v[s][k]) > *vmax) *vmax = fabs(g_v[s][k]);
            }
            eth += g * T[s] * g_xi[s][0];
            for (int k = 1; k < M; k++) eth += T[s] * g_xi[s][k];
        }
        if (n == 0) eth0 = K[0] + K[1] + eth;
    }
    *t0 = 2.0 * K[0] / g / T[0];
    *t1 = 2.0 * K[1] / g / T[1];
    *drift = (K[0] + K[1] + eth - eth0) / eth0;
    return 0;
}

int main(void)
{
    double a, b, d, v;
    int ok = 1;
    run(1, 40960, 2.0, &a, &b, &d, &v);
    printf("    chain 1, N_s 40960: T/T_target %.4f %.4f, extended energy drift %.1e (relative), max |v_xi| %.3g\n", a, b, d, v);
    if (fabs(a - 1.0) > 0.03 || fabs(b - 1.0) > 0.03 || fabs(d) > 1e-6) ok = 0;
    run(1, 256, 2.0, &a, &b, &d, &v);
    printf("    chain 1, N_s 256:   T/T_target %.4f %.4f, extended energy drift %.1e\n", a, b, d);
    if (fabs(a - 1.0) > 0.03 || fabs(b - 1.0) > 0.03 || fabs(d) > 1e-6) ok = 0;
    run(3, 256, 2.0, &a, &b, &d, &v);
    printf("    chain 3, N_s 256:   T/T_target %.4f %.4f, extended energy drift %.1e, max |v_xi| %.3g  (documented: drift together)\n", a, b, d, v);
    run(3, 40960, 2.0, &a, &b, &d, &v);
    printf("    chain 3, N_s 40960: T/T_target %.4f %.4f, extended energy drift %.1e, max |v_xi| %.3g  (documented: not conserved)\n", a, b, d, v);
    printf("%s: Nose-Hoover chain 1 holds a two-temperature steady state (model exchange, N_s 40960 and 256)\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
