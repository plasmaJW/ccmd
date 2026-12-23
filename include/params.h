#ifndef PARAMS_H
#define PARAMS_H

#define MAX_SPECIES 8

/* How the initial particle ensemble is created -- see init.h. */
typedef enum {
    INIT_RANDOM_MAXWELLIAN,  /* uniform random positions + Maxwellian velocities */
    INIT_FROM_FILE,          /* read per-particle pos/vel/mass/charge from a file */
    INIT_FROM_FORTRAN_DUMP   /* read the previous Fortran code's DumpWrite pos/vel CSVs */
} InitMode;

/* What a periodic dump writes -- see dump.h. */
typedef enum {
    DUMP_NATIVE,    /* this code's own state file: exact (%.17g), restartable */
    DUMP_FORTRAN,   /* the previous Fortran code's t=..._pos/_vel.csv pair */
    DUMP_BOTH
} DumpFormat;

/* How box_length / gamma / species temperatures are specified -- see mode.h.
 * "Conventional": give box_length, gamma, and each species' absolute
 *   mass/temperature directly, like most general-purpose MD codes.
 * "Gamma": give the coupling parameter Gamma directly (the parameter
 *   actually swept in plasma-collision studies) plus per-species mass/temperature
 *   RATIOS relative to a reference species; box_length and gamma are
 *   derived automatically (see CutoffCoulombForce.pdf / resolve_gamma_mode).
 */
typedef enum {
    RUN_MODE_CONVENTIONAL,
    RUN_MODE_GAMMA
} RunMode;

/* Where the timestep loop runs. The physics is identical either way: both
 * paths take the pair force from force_core.h, and the GPU stepping is the
 * kick-drift-kick form of the same velocity Verlet scheme. BACKEND_GPU is
 * only available in the md_sim_gpu binary (built with `make md_sim_gpu`);
 * the CPU-only md_sim rejects it with a clear message rather than silently
 * falling back. */
typedef enum {
    FORCE_ALLPAIRS,
    FORCE_EWALD,
    FORCE_IMAGES,    /* explicit periodic images inside a sphere of radius rmax (Fortran scheme) */
    FORCE_FMM        /* fast multipole method, same problem as FORCE_EWALD (docs/FMM.txt) */
} ForceMethod;

typedef enum {
    BACKEND_CPU,
    BACKEND_GPU
} Backend;

/* Per-species parameters, used only when init_mode == INIT_RANDOM_MAXWELLIAN.
 * Right now only species[0] is populated (num_species = 1). The array
 * exists so a second species later is just "fill species[1], bump
 * num_species" -- no structural change to this struct or to init.c.
 *
 * In RUN_MODE_CONVENTIONAL, mass/temperature are absolute values.
 * In RUN_MODE_GAMMA, mass/temperature are RATIOS (m_a/m_0, T_a/T_0);
 * resolve_gamma_mode() converts them in place after read_params().
 */
typedef struct {
    int    count;         /* number of particles of this species */
    double mass;
    double charge;         /* charge number Z; pair force uses gamma * Z_i * Z_j */
    double temperature;    /* sets the Maxwellian velocity spread for this species */
    double drift[3];       /* species<k>_drift=ux,uy,uz : added to every particle of
                            * this species AFTER initialization, whatever init_mode
                            * is (random, file or fortran_dump). This is how a flow
                            * velocity relaxation run is set up: e.g. +2,0,0 on
                            * species 0 and -2,0,0 on species 1. Velocity units are
                            * the code's (v_T in gamma mode). Default 0,0,0. */
} SpeciesParams;

typedef struct {
    int    num_steps;
    double dt;
    double box_length;      /* PBC box edge length, centered on the origin.
                              * RUN_MODE_GAMMA overwrites this with N^(1/3).
                              * md-sim-84: with box_aspect K > 1 this is L_x = L_y; L_z = K box_length
                              * (gamma mode: box_length = (N/K)^(1/3)). docs/BOX_ASPECT.txt */
    int    box_aspect;        /* md-sim-84: integer aspect K = L_z / L_x (default 1 = cubic) */
    int    kmodes;            /* md-sim-84: kmodes.csv on/off (docs/KMODES.txt) */
    int    kmodes_m;          /* md-sim-84: modes m = 1..kmodes_m, k = 2 pi m / L_z */
    int    kmodes_interval;   /* md-sim-84: sample every this many steps (global step grid) */
    double rmin2;             /* soft-core cutoff, squared */
    double rmin2_attract;     /* md-sim-82: soft-core cutoff squared for pairs with q_i q_j < 0; 0 = use rmin2 */
    int    species_power;          /* md-sim-83: species_power.csv on/off (docs/SPECIES_POWER.txt) */
    int    species_power_interval; /* md-sim-83: sample every this many steps (global step grid) */
    int    species_power_npair;    /* md-sim-83: number of species pairs (1..4) */
    int    species_power_pair[4][2];
    double rmax2;             /* interaction-range cutoff, squared (pairs beyond
                              * this contribute zero force/energy). Default is
                              * a very large sentinel value, i.e. no cutoff. */
    double gamma;             /* base coupling constant. Pair coefficient is
                              * gamma * charge_i * charge_j. RUN_MODE_GAMMA
                              * overwrites this with coupling_gamma / 2. */
    int    output_interval;
    int    energy_interval;   /* md-sim-69: potential energy every this many steps (multiple of output_interval); 0 = every output row */
    char   output_file[256];

    InitMode     init_mode;
    unsigned int random_seed;   /* used by INIT_RANDOM_MAXWELLIAN */
    char         init_file[256]; /* used by INIT_FROM_FILE */
    int          num_species;    /* used by INIT_RANDOM_MAXWELLIAN, <= MAX_SPECIES */
    SpeciesParams species[MAX_SPECIES];

    RunMode mode;              /* RUN_MODE_CONVENTIONAL or RUN_MODE_GAMMA */
    double  coupling_gamma;    /* Gamma input, used only in RUN_MODE_GAMMA */

    /* Diagnostic-only scale factor applied to compute_temperature() before
     * it is written to the output file, so that the reported temperature
     * uses the SAME convention the user typed in.
     *
     * compute_temperature() returns m*<(v-<v>)^2>/3, i.e. the T that appears
     * in exp(-m v^2 / 2T) -- the physical-units convention. In gamma mode the
     * user supplies T_a/T_0 under the v_T = sqrt(2*T_0/m_0) convention, which
     * resolve_gamma_mode() halves before handing it to the sampler. Without
     * this factor the output would read back half of what was typed in
     * (input species0_temperature=1.0 -> reported 0.5), which is correct
     * physics but a confusing round-trip during a Gamma scan.
     *
     * 1.0 in conventional mode, 2.0 in gamma mode. Affects the written
     * diagnostic ONLY -- never the forces, the integration, or the sampled
     * velocities.
     */
    double temperature_report_scale;

    Backend backend;           /* BACKEND_CPU (default) or BACKEND_GPU */
    int     gpu_block_size;    /* CUDA threads per block, GPU backend only */
    int     gpu_count;         /* md-sim-55: GPUs for ONE run (docs/MULTI_GPU.txt); 1 = single GPU (default) */

    /* INIT_FROM_FORTRAN_DUMP: the two files DumpWrite produces. Species are
     * assigned in order from species<k>_count (the Fortran code puts the
     * first Na particles in species a), and mass/charge come from the
     * species<k>_mass/_charge keys because the dumps do not store them. */
    char fortran_pos_file[512];
    char fortran_vel_file[512];

    /* Periodic dumps. dump_interval = 0 turns them off. */
    int        dump_interval;
    char       dump_dir[256];
    DumpFormat dump_format;

    /* Step number of the first step of this run. A restart from a dump
     * written at step K sets start_step=K so the step and time columns of
     * the output continue rather than restarting from 0. */
    int start_step;

    /* Run directory. With run_dir on (the default), every run gets its own
     * folder so results are never overwritten and the input travels with
     * them:
     *     <run_root>/<name>/
     *         <name>Data/   timeseries.csv, setup.in (copy of the input),
     *                       run_info.txt (resolved parameters)
     *         dump/         checkpoints
     * <name> is run_name if given, else "D=YYYYMMDD+T=HHMMSS" (local time).
     * An existing folder is never reused: "_2", "_3", ... is appended.
     * In this mode output_file and dump_dir are set automatically; giving
     * them in the input file is ignored with a note. run_dir=off restores
     * the old behaviour (output_file / dump_dir used as written). */
    int  run_dir;
    char run_root[256];
    char run_name[128];
    int  output_file_set;   /* set by the parser: was output_file given? */
    int  dump_dir_set;      /* set by the parser: was dump_dir given? */

    /* Higher-order moments M^{lk} (see hermite.h, hmoments.h).
     * moments = space/comma separated list such as "M02 M20 M30", or "none".
     * Each M<l><k> goes to <data dir>/M<l><k>.csv. */
    char moments[256];
    int  moment_interval;   /* every this many steps; 0 = same as output_interval */
    int  moment_frame;      /* 0 = random (about each group's own flow), 1 = total */

    /* Console progress line, printed at output steps but at most once every
     * progress_seconds of wall time (plus the first and last step).
     * 0 = every output step, < 0 = off. */
    double progress_seconds;

    /* Chained runs on batch systems with a wall-time limit (docs/CHAIN_RUNS.txt).
     *   wall_limit   : stop cleanly after this many seconds of wall time (0 = never).
     *                  Also stops on SIGUSR1 / SIGTERM (e.g. sbatch --signal=USR1@600).
     *                  On a stop the run writes a native checkpoint, <data dir>/restart.in
     *                  (the continuation input) and <data dir>/status, and exits with code 3.
     *   continue_run : reuse the run folder named run_name instead of creating name_2,
     *                  and APPEND to its CSVs (written into restart.in automatically).
     *   energy_ref   : reference energy for energy_health (0 = measure at start); restart.in
     *                  carries the first segment's value so health stays continuous.
     *   checkpoint_seconds : periodic (rolling) checkpoint every this many seconds of wall
     *                  time (0 = off, md-sim-39). Writes the checkpoint, restart.in and
     *                  status "incomplete ..." while the run goes on, so a run killed
     *                  without warning (node failure) can be continued from restart.in.
     *                  The previous periodic checkpoint of the same process is deleted. */
    double wall_limit;
    double checkpoint_seconds;
    int    continue_run;
    double energy_ref;

    /* Pair force method (see ewald.h).
     *   FORCE_ALLPAIRS : every pair once, nearest image (minimum image), optional
     *                    rmax cutoff with the shifted potential -- the original method
     *   FORCE_EWALD    : periodic Coulomb with uniform neutralizing background and
     *                    tinfoil boundary, Ewald summation; rmax is not used
     * ewald_tol sets the accuracy (erfc(s) ~ e^{-s^2} = tol); ewald_alpha,
     * ewald_rc, ewald_nmax override the automatic choice when > 0. */
    int    force_method;
    /* Pair arithmetic of the GPU kernels (all-pairs and Ewald real space):
     *   0 = fp64  : everything in FP64 (reference; default)
     *   1 = mixed : exact fixed-point displacement, FP32 pair math, FP64
     *               accumulation per tile (include/force_mixed.h). For
     *               GeForce GPUs (FP64 = 1/64 FP32). Not used by the CPU
     *               backend or force_method=images. */
    int    pair_precision;
    double ewald_tol;
    double ewald_alpha;
    double ewald_rc;
    int    ewald_nmax;
    /* force_method=fmm (docs/FMM.txt): expansion order, well-separatedness
     * (1 or 2), leaf level (< 0: auto from fmm_leaf = target particles per
     * leaf). Defaults p = 8, ws = 2 give relative RMS force error ~4e-7
     * against Ewald on an N = 40960 equilibrium state.
     * fmm_level_select (md-sim-39, GPU backend, used when fmm_level < 0):
     *   tune (default): time the force at the fmm_leaf level and its neighbours
     *                   on this GPU and precision, take the fastest;
     *   leaf          : the fmm_leaf rule alone (md-sim-38 behaviour).
     * The level used is written into restart.in as fmm_level=, so a continuation
     * uses the same level (the trajectory depends on the level at roundoff). */
    int    fmm_p;
    int    fmm_ws;
    int    fmm_level;
    int    fmm_leaf;
    int    fmm_level_select;   /* 0 tune, 1 leaf */
    /* fmm_smallbox (md-sim-40): mixed-precision near field at levels with fewer than
     * 2 (fmm_ws+1) leaves per side (small boxes, N < ~16000 with fmm_leaf 64):
     *   auto (default): timed together with the level when the level is tuned,
     *                   otherwise image;
     *   image : fixed point + image index, FP32 (md-sim-39; faster on RTX 4090);
     *   fp64  : FP64 near field (md-sim-38; faster on GH200).
     * The mode used is written into restart.in. Ignored for fp64 runs and larger boxes. */
    int    fmm_smallbox;       /* -1 auto, 0 image, 1 fp64 */
    double rmax_box;     /* rmax in units of the box length (e.g. 1.5 as in the Fortran code);
                          * > 0 overrides rmax2 once L is known */

    /* md-sim-40 diagnostics (docs/SPECIES_ENERGY.txt)
     *   species_energy=on : <data dir>/species_energy.csv at every output step:
     *                       per-particle K_s (per particle of species s), U_st, U, E, total momentum
     *                       of each species, in the REPORTED temperature unit (x temperature_report_scale)
     *   gr_steps=0,250,-1 : g_st(r) snapshot at these GLOBAL steps (-1 = the last step of the run)
     *                       -> <data dir>/gr_step<10 digits>.dat ; gr_rmax (r0 units, <= L/2), gr_bins
     *   legacy_rescale=off|sum|massweighted, legacy_pe_factor (old-code emulation, NOT physics):
     *                       after every step all velocities are scaled by sqrt((E0' - f U)/K') with
     *                       K' = total K (sum) or (m_a k_a + m_b k_b)/(m_a + m_b) (massweighted, the
     *                       MJUFLOW form), f = legacy_pe_factor (old code: 2), E0' = K'(0) + f U(0). */
    int    species_energy;
    /* md-sim-47 (docs/STRESS.txt): stress=on writes <data dir>/stress.csv at every output step:
     * kinetic tensor K_ab = sum_i m_i w_a w_b (w = v - centre-of-mass velocity) and the virial
     * W_ab = -dU/d strain_ab of the periodic Coulomb system (Ewald, also for force_method=fmm),
     * in code energy units; P_ab V = K_ab + W_ab. Needs force_method=ewald or fmm. */
    int    stress;
    /* md-sim-71 (docs/YUKAWA.txt): Yukawa pair U = gamma q_i q_j exp(-kappa r) / r instead of Coulomb.
     * yukawa_kappa = kappa r0 (r0 = n^{-1/3} = L / N^{1/3}); 0 = Coulomb. force_method allpairs or ewald.
     * kappa (code length units) is set in main after the box is known. */
    double yukawa_kappa;
    double kappa;
    /* md-sim-80 (docs/ENTROPY.txt): entropy per particle -> <data dir>/entropy.csv
     *   entropy=on            kinetic (one-particle) entropy of each species from its moments M^{lk}
     *   entropy_interval=0    every this many steps; 0 = output_interval
     *   entropy_moments=...   the (l,k) set of the expansion (default M02 M03 M04 M11 M20)
     *   entropy_pair=on       + two-body excess entropy s2 from g_st(r) (gr_rmax, gr_bins) */
    int    entropy;
    int    entropy_interval;
    char   entropy_moments[256];
    int    entropy_pair;
    int    gr_count;
    int    gr_steps[32];
    double gr_rmax;
    int    gr_bins;
    int    legacy_rescale;      /* 0 off, 1 sum, 2 massweighted */
    double legacy_pe_factor;
    /* md-sim-40 per-species velocity-rescale thermostat (preparation only):
     *   for GLOBAL steps < thermostat_steps, every thermostat_interval steps each species' random
     *   velocities (about its own mean) are scaled to species<k>_temperature; afterwards plain NVE.
     *   energy_health is re-referenced at the switch. 0 = off (default). */
    int    thermostat_steps;
    int    thermostat_interval;
    /* md-sim-76 (docs/THERMOSTAT.txt): thermostat_type = rescale (0, the md-sim-40 scaling every
     * thermostat_interval steps) | andersen (1) | langevin (2) | nhc (3, Nose-Hoover chain); the last
     * three act every step for GLOBAL steps <= thermostat_steps, each species at species<k>_temperature.
     *   thermostat_tau   coupling time in plasma periods t_p of species 0 (Andersen 1/nu, Langevin
     *                    1/friction, NHC the thermostat period 2 pi/omega)
     *   thermostat_frame species (0: about each species' mean velocity, species momenta kept exactly)
     *                    | lab (1: about zero; flows are damped too)
     *   thermostat_nhc_chain  chain length M (1..8, default 3; use 1 for two different species temperatures, md-sim-78)
     *   thermostat_nhc_state  written by restart.in: xi then v_xi, species by species */
    int    thermostat_type;
    double thermostat_tau;
    int    thermostat_frame;
    int    thermostat_nhc_chain;
    int    thermostat_nhc_nstate;
    double thermostat_nhc_state[2 * MAX_SPECIES * 8];
    /* md-sim-42: equilibrium VACF accumulated in the code:
     *   every vacf_interval steps (GLOBAL step >= vacf_start) the velocities w are kept in a ring of
     *   vacf_lags snapshots; c_s(k) += sum_{i in s} w_i(t).w_i(t - k*interval) for k < vacf_lags.
     *   vacf_frame=species: w = v - (species mean velocity at that time); lab: w = v.
     *   -> <data dir>/vacf.csv (sums and counts; resumed on restart). 0 = off (default). */
    int    vacf_interval;
    int    vacf_lags;
    int    vacf_start;
    int    vacf_frame;          /* 1 species (default), 0 lab */

    /* hb1 (docs/BFIELD.txt): uniform magnetic field along z.
     *   bfield      : B in code units = gyrofrequency of a Z=1, m=1 particle (Omega_i = Z_i B / m_i).
     *   bfield_beta : if > 0, sets B = beta * omega_p, omega_p^2 = 4 pi n gamma Z0^2 / m0
     *                 (species 0, n = N / L^3); resolved once N and L are known (resolve_bfield).
     * The integrator is R(dt/2) KDK(dt) R(dt/2): an exact rotation of every velocity about z by
     * Omega_i dt/2 before the first kick and after the second. |v_perp| and v_z are untouched by R.
     *   bmom=on     : <data dir>/bmom.csv at every output step (A, M_par, M_perp, Mq, T_par, T_perp, ...)
     *   bmom_vt     : fixed velocity scale for c = w / v_T in bmom.csv; <= 0: measured at the first
     *                 output step of the run and written into restart.in so continuations keep it. */
    double bfield;
    double bfield_beta;
    int    bmom;
    double bmom_vt;
    /* md-sim-72 (docs/POSOPT.txt, include/posopt.h): initial position optimization before step 0.
     *   posopt            : 0 off, 1 two_temp (hold each species at its own T), 2 one_temp (one common T)
     *   posopt_temperature: one_temp hold T (reported convention); <= 0: count-weighted mean of the species T
     *   posopt_window     : stage 1 slope window (plasma periods t_p of species 0)
     *   posopt_z          : stop when |slope| (stage 1) or |mean dT/T| (stage 2) < posopt_z standard errors
     *   posopt_scale_min / _max : stage 1 at least / at most this long (t_p)
     *   posopt_sample     : stage 1 U sample spacing (t_p)
     *   posopt_cycle      : stage 2 reassignment cycle (t_p)
     *   posopt_cycles_min / _max : stage 2 cycles (the test uses the last _min cycles); both 0 = no stage 2 */
    int    posopt;
    double posopt_temperature;
    double posopt_window;
    double posopt_z;
    double posopt_scale_min;
    double posopt_scale_max;
    double posopt_sample;
    double posopt_cycle;
    int    posopt_cycles_min;
    int    posopt_cycles_max;
    double posopt_kmax_ratio;  /* md-sim-74 (default 20 since md-sim-75): stage 1 ends when the fastest particle's KE share exceeds this x its Maxwell value */
} SimParams;

#endif /* PARAMS_H */
