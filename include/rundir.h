#ifndef RUNDIR_H
#define RUNDIR_H

#include "params.h"

/* Creates this run's folder and points output_file / dump_dir into it
 * (see SimParams.run_dir in params.h for the layout). Copies the input file
 * in as setup.in. No-op when run_dir is off. Returns 0 on success.
 *
 * The folder name is run_name if given, else "D=YYYYMMDD+T=HHMMSS" in local
 * time. YYYYMMDD (not the old Fortran MMDDYYYY) so that folders sort by date
 * across years. An existing folder is never reused or overwritten. */
int setup_run_dir(SimParams *p, const char *input_file);

/* Writes <data dir>/run_info.txt with the parameters as actually resolved
 * (box length from N, gamma coefficient, initial-state source, ...), so a
 * run folder is self-describing even if the input file is later edited.
 * No-op when run_dir is off. */
void write_run_info(const SimParams *p, const char *input_file, int n_particles);

/* md-sim-46: appends a printf-formatted note to run_info.txt (no-op without
 * run_dir or before write_run_info). Used for values decided after the header
 * was written, e.g. the tuned FMM leaf level. */
void run_info_note(const char *fmt, ...);

/* Chained runs (docs/CHAIN_RUNS.txt). write_status writes "<data dir>/status"
 * ("done" / "incomplete ..."). write_restart_input writes "<data dir>/restart.in":
 * the input file with init/step/drift keys replaced so that it continues from
 * checkpoint ckpt at global_step for the remaining steps into the same folder.
 * The path is returned in out. Returns 0 on success. */
void write_status(const SimParams *p, const char *text);
int  write_restart_input(const SimParams *p, const char *input_file, const char *ckpt,
                         int global_step, int remaining, double energy_ref, char *out, size_t outlen);

/* continue_run (md-sim-39): in the data dir, every *.csv whose header starts with
 * "step," loses the rows whose step is > last_step. Those rows were written after
 * the checkpoint the continuation starts from, by a segment that did not stop
 * cleanly (node failure after a periodic checkpoint). Returns the number of rows
 * removed, -1 on an I/O error. */
int  truncate_csvs_after(const SimParams *p, int last_step);

#endif /* RUNDIR_H */
