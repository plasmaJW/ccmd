#!/usr/bin/env python3
"""
md_check.py -- pre-flight checker for md-sim input files and run scripts.

Checks, BEFORE anything runs, everything that would otherwise make a run
fail (or silently do the wrong thing) hours into an unattended script:

  * input syntax exactly as md_sim / vel_dist parse it (unknown keys,
    "key = value" with spaces, invalid enum values, "1e5" read by atoi as 1, ...)
  * parameter consistency (dt, intervals, species, gamma mode, force method,
    rmax, Ewald, GPU backend vs binary, moment list, ...)
  * files: init_file (native checkpoint), Fortran dump pairs, vel_dist output --
    existence, format, particle count, ids, NaN/Inf, positions vs box,
    start_step vs the checkpoint's step, drift added twice, ...
  * script flow: the checkpoint a later run restarts from must be produced by
    an earlier run (right folder, right step, dumps switched on); run folders
    that already exist get "_2" appended so later paths would break; jobs
    started with '&' must be waited for; two GPU jobs sharing a GPU; stale
    binaries; CRLF line endings; output overwrites
  * disk space (estimated output size vs free space) and, with --ref, run time

Usage
    python3 tools/check_inputs/md_check.py run_all.sh        # a run script
    python3 tools/check_inputs/md_check.py a.in b.in c.in    # inputs, in run order
    options: --strict (warnings also fail), --ref N:ms (e.g. 8192:27, GPU ms/step
             at N for the allpairs ETA estimate), --quiet (only problems)

    Self-check at the top of a script (stops the script before any run):
        python3 tools/check_inputs/md_check.py "$0" || exit 1

Exit code: 0 = no errors (warnings allowed unless --strict), 1 = errors, 2 = usage.

Only the Python standard library is used. The parsing rules mirror
src/io_input.c, src/init.c, src/dump.c, src/hmoments.c, src/rundir.c and
tools/vel_dist/vel_dist.c of md-sim-20; keep them in sync when those change.
"""
import math
import os
import re
import shlex
import shutil
import sys
import time

MAX_SPECIES = 8
HM_LMAX, HM_KMAX, HM_MAXFILES = 3, 9, 64
NO_CUTOFF = 1e17           # rmax2 >= this means "no cutoff" in main.c
SOURCE_DIRS = ("src", "include")

# ----------------------------------------------------------------- report ----
ERR, WARN, INFO = "ERROR", "WARN", "INFO"


class Report:
    def __init__(self, quiet=False):
        self.items = []          # (level, section, message)
        self.section = "general"
        self.quiet = quiet

    def add(self, level, msg):
        self.items.append((level, self.section, msg))

    def err(self, msg):
        self.add(ERR, msg)

    def warn(self, msg):
        self.add(WARN, msg)

    def info(self, msg):
        self.add(INFO, msg)

    def count(self, level):
        return sum(1 for l, _, _ in self.items if l == level)

    def render(self):
        out, last = [], None
        for level, sec, msg in self.items:
            if self.quiet and level == INFO:
                continue
            if sec != last:
                out.append("")
                out.append("== " + sec)
                last = sec
            tag = {ERR: "[ERROR]", WARN: "[WARN ]", INFO: "[info ]"}[level]
            lines = msg.split("\n")
            out.append(f"  {tag} {lines[0]}")
            for l in lines[1:]:
                out.append("          " + l)
        return "\n".join(out)


# ------------------------------------------------- C number-parsing emulation
_INT_PREFIX = re.compile(r"\s*([+-]?\d+)")
_FLT_PREFIX = re.compile(r"\s*([+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan))",
                         re.IGNORECASE)
_INT_FULL = re.compile(r"\s*[+-]?\d+\s*$")
_FLT_FULL = re.compile(r"\s*[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*$")


def c_atoi(s):
    m = _INT_PREFIX.match(s)
    return int(m.group(1)) if m else 0


def c_atof(s):
    m = _FLT_PREFIX.match(s)
    if not m:
        return 0.0
    try:
        return float(m.group(1))
    except ValueError:
        return 0.0


# ------------------------------------------------------------ md_sim input --
INT_KEYS = {"num_steps", "output_interval", "energy_interval", "random_seed", "num_species", "gpu_block_size", "gpu_count",
            "dump_interval", "start_step", "moment_interval", "ewald_nmax",
            "fmm_p", "fmm_ws", "fmm_level", "fmm_leaf",
            "gr_bins", "thermostat_steps", "thermostat_interval", "thermostat_nhc_chain",
            "vacf_interval", "vacf_lags", "vacf_start", "posopt_cycles_min", "posopt_cycles_max",
            "entropy_interval", "species_power_interval", "box_aspect", "kmodes_m", "kmodes_interval"}
FLT_KEYS = {"dt", "box_length", "rmin2", "rmin2_attract", "rmax2", "gamma", "coupling_gamma", "progress_seconds",
            "ewald_tol", "ewald_alpha", "ewald_rc", "rmax_box", "energy_ref",
            "gr_rmax", "legacy_pe_factor", "bfield", "bfield_beta", "bmom_vt", "yukawa_kappa",
            "posopt_temperature", "posopt_window", "posopt_z", "posopt_scale_min", "posopt_scale_max",
            "posopt_sample", "posopt_cycle", "posopt_kmax_ratio", "thermostat_tau"}
STR_KEYS = {"output_file", "init_file", "fortran_pos_file", "fortran_vel_file", "dump_dir",
            "run_root", "run_name", "moments", "wall_limit", "checkpoint_seconds", "gr_steps",
            "thermostat_nhc_state", "entropy_moments", "species_power_pairs"}
ENUM_KEYS = {
    "init_mode": ("random", "file", "fortran_dump"),
    "run_mode": ("conventional", "gamma"),
    "backend": ("cpu", "gpu"),
    "dump_format": ("native", "fortran", "both"),
    "run_dir": ("on", "off"),
    "moment_frame": ("random", "total"),
    "force_method": ("allpairs", "ewald", "images", "fmm"),
    "pair_precision": ("fp64", "mixed"),
    "continue_run": ("on", "off"),
    "fmm_level_select": ("tune", "leaf"),
    "fmm_smallbox": ("auto", "image", "fp64"),
    "species_energy": ("on", "off"),                       # md-sim-41 (species diagnostics)
    "entropy": ("on", "off"),                              # md-sim-80
    "species_power": ("on", "off"),                        # md-sim-83 (species_power.csv, docs/SPECIES_POWER.txt)
    "kmodes": ("on", "off"),                               # md-sim-84 (kmodes.csv, docs/KMODES.txt)
    "entropy_pair": ("on", "off"),
    "stress": ("on", "off"),                               # md-sim-47 (stress.csv: kinetic + virial)
    "bmom": ("on", "off"),                                 # md-sim-50 (bmom.csv, docs/BFIELD.txt)
    "legacy_rescale": ("off", "sum", "massweighted"),
    "vacf_frame": ("species", "lab"),                      # md-sim-42 (equilibrium VACF)
    "posopt": ("off", "two_temp", "one_temp"),             # md-sim-72 (docs/POSOPT.txt)
    "thermostat_type": ("rescale", "andersen", "langevin", "nhc"),   # md-sim-76 (docs/THERMOSTAT.txt)
    "thermostat_frame": ("species", "lab"),
}
SPECIES_FIELDS = {"count": "int", "mass": "flt", "charge": "flt", "temperature": "flt", "drift": "vec"}
ALL_KEYS = INT_KEYS | FLT_KEYS | STR_KEYS | set(ENUM_KEYS)


def md_defaults():
    return dict(
        num_steps=1000, dt=0.001, box_length=100.0, rmin2=0.01, rmin2_attract=0.0, species_power="off", species_power_interval=0, species_power_pairs="0-1", rmax2=1.0e18, gamma=1.0,
        box_aspect=1, kmodes="off", kmodes_m=10, kmodes_interval=0,
        output_interval=10, energy_interval=0, output_file="output/trajectory.csv",
        init_mode="random", random_seed=12345, init_file="", num_species=1,
        species=[dict(count=0, mass=1.0, charge=1.0, temperature=0.0, drift=[0.0, 0.0, 0.0])
                 for _ in range(MAX_SPECIES)],
        run_mode="conventional", coupling_gamma=1.0, backend="cpu", gpu_block_size=256, gpu_count=1,
        fortran_pos_file="", fortran_vel_file="", dump_interval=0, dump_dir="output/dumps",
        dump_format="native", start_step=0, run_dir="on", run_root="output", run_name="",
        output_file_set=False, dump_dir_set=False,
        moments="M02 M03 M04 M11 M12 M13 M20 M21 M22 M30 M31 M32", moment_interval=0,
        moment_frame="random", progress_seconds=10.0, force_method="allpairs", pair_precision="fp64",
        wall_limit="", checkpoint_seconds="", continue_run="off", energy_ref=0.0,
        ewald_tol=1e-6, ewald_alpha=0.0, ewald_rc=0.0, ewald_nmax=0, rmax_box=0.0, yukawa_kappa=0.0,
        fmm_p=8, fmm_ws=2, fmm_level=-1, fmm_leaf=64, fmm_level_select="tune", fmm_smallbox="auto",
        species_energy="off", entropy="off", entropy_pair="on", entropy_interval=0, entropy_moments="M02 M03 M04 M11 M20", stress="off", bmom="off", bfield=0.0, bfield_beta=0.0, bmom_vt=0.0, gr_steps="", gr_rmax=5.0, gr_bins=250, legacy_rescale="off", legacy_pe_factor=2.0,
        thermostat_steps=0, thermostat_interval=10, thermostat_type="rescale", thermostat_tau=1.0,
        thermostat_frame="species", thermostat_nhc_chain=3, thermostat_nhc_state="",
        vacf_interval=0, vacf_lags=200, vacf_start=0, vacf_frame="species",
        posopt="off", posopt_temperature=0.0, posopt_window=3.0, posopt_z=2.0, posopt_scale_min=5.0,
        posopt_scale_max=20.0, posopt_kmax_ratio=20.0, posopt_sample=0.05, posopt_cycle=1.0, posopt_cycles_min=10, posopt_cycles_max=100,
        _given=set(),
    )


def _strip_value(raw_value):
    """value handling of io_input.c: cut at a '#' preceded by blank, strip trailing ws."""
    v = raw_value
    for i in range(1, len(v)):
        if v[i] == "#" and v[i - 1] in " \t":
            v = v[:i]
            break
    return v.rstrip("\n\r \t")


def parse_md_input(path, rep):
    """Parse like read_params(); report every way the C parser would silently
    misread the file. Returns the params dict (C semantics) or None."""
    P = md_defaults()
    P["species"][0]["count"] = 2
    P["species"][0]["temperature"] = 1.0
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        rep.err(f"입력 파일을 열 수 없음: {path} ({e.strerror})")
        return None
    # "# md_check: new_experiment" in an input = starting a NEW experiment from a
    # checkpoint on purpose (time restarts at 0, drifts are set relative to the
    # state's flows) -- the restart-consistency errors become notes
    P["_new_experiment"] = b"md_check: new_experiment" in data
    if data.startswith(b"\xef\xbb\xbf"):
        rep.err("파일 맨 앞에 UTF-8 BOM이 있음: 첫 줄의 key가 인식되지 않음 (BOM 없이 저장할 것)")
    text = data.decode("utf-8", errors="replace")
    seen = {}
    for lineno, raw in enumerate(text.splitlines(keepends=True), 1):
        if len(raw.encode()) >= 1023:
            rep.err(f"line {lineno}: 줄이 1023 byte를 넘음 -- md_sim은 1024 byte 버퍼로 읽으므로 잘림")
        line = raw.lstrip(" \t")
        if not line or line[0] in "#\n\r":
            continue
        eq = line.find("=")
        if eq <= 0 or eq >= 128:
            if line.strip():
                rep.warn(f"line {lineno}: '='가 없거나 key가 비어 있어 무시되는 줄: {line.strip()[:60]}")
            continue
        key = line[:eq]
        value = _strip_value(line[eq + 1:])
        loc = f"line {lineno}"
        if key != key.rstrip(" \t"):
            rep.err(f"{loc}: key '{key}' 끝에 공백이 있음 -- md_sim은 key를 trim하지 않으므로 "
                    f"알 수 없는 key로 무시되고 기본값이 쓰임. '{key.strip()}={value.strip()}' 로 쓸 것")
            continue
        if value != value.lstrip(" \t") and key in STR_KEYS:
            rep.err(f"{loc}: '{key}=' 뒤 값 앞에 공백이 있음 -- 문자열/선택 값은 공백까지 포함해 비교되므로 "
                    f"'{value}' 는 인식되지 않음 (경로라면 앞 공백이 경로 일부가 됨)")
        if key in seen:
            rep.warn(f"{loc}: '{key}' 가 line {seen[key]} 에서 이미 지정됨 -- 마지막 값({value})이 쓰임")
        seen[key] = lineno
        P["_given"].add(key)

        if key in INT_KEYS:
            if not _INT_FULL.match(value):
                got = c_atoi(value)
                rep.err(f"{loc}: {key}={value} 는 정수가 아님 -- atoi로 {got} 로 읽힘"
                        + (" (지수 표기 1e5 등은 정수 key에 쓸 수 없음)" if re.search(r"[eE.]", value) else ""))
            P[key] = c_atoi(value)
        elif key in FLT_KEYS:
            if not _FLT_FULL.match(value):
                rep.err(f"{loc}: {key}={value} 는 숫자가 아님 -- atof로 {c_atof(value)} 로 읽힘")
            P[key] = c_atof(value)
        elif key in STR_KEYS:
            lim = 255 if key in ("output_file", "init_file", "dump_dir", "run_root", "moments", "entropy_moments") else \
                  127 if key == "run_name" else 511
            if len(value) > lim:
                rep.err(f"{loc}: {key} 값이 {lim}자를 넘어 잘림")
            P[key] = value[:lim]
            if key == "output_file":
                P["output_file_set"] = True
            if key == "dump_dir":
                P["dump_dir_set"] = True
        elif key in ENUM_KEYS:
            if value not in ENUM_KEYS[key]:
                rep.err(f"{loc}: {key}={value} 는 허용되지 않는 값 ({' | '.join(ENUM_KEYS[key])}) -- "
                        f"md_sim은 경고만 찍고 기본값 '{P[key]}' 로 계속 실행함")
            else:
                P[key] = value
        elif key.startswith("species"):
            m = re.match(r"species(-?\d+)_(\S{1,31})", key)
            if not m:
                rep.err(f"{loc}: species key '{key}' 를 해석할 수 없음 (species<k>_<field>)")
                continue
            idx, field = int(m.group(1)), m.group(2)
            if not (0 <= idx < MAX_SPECIES):
                rep.err(f"{loc}: '{key}': species 번호는 0..{MAX_SPECIES - 1} -- 무시됨")
                continue
            if field not in SPECIES_FIELDS:
                rep.err(f"{loc}: '{key}': 알 수 없는 species 항목 '{field}' "
                        f"({', '.join(SPECIES_FIELDS)}) -- 무시됨")
                continue
            sp = P["species"][idx]
            kind = SPECIES_FIELDS[field]
            if kind == "int":
                if not _INT_FULL.match(value):
                    rep.err(f"{loc}: {key}={value} 는 정수가 아님 -- {c_atoi(value)} 로 읽힘")
                sp[field] = c_atoi(value)
            elif kind == "flt":
                if not _FLT_FULL.match(value):
                    rep.err(f"{loc}: {key}={value} 는 숫자가 아님 -- {c_atof(value)} 로 읽힘")
                sp[field] = c_atof(value)
            else:
                parts = value.split(",")
                if len(parts) != 3 or not all(_FLT_FULL.match(p) for p in parts):
                    rep.err(f"{loc}: {key}={value}: ux,uy,uz 세 숫자여야 함 -- 무시됨 (drift 0)")
                else:
                    sp["drift"] = [float(p) for p in parts]
            P["_given"].add(f"species{idx}_{field}")
        else:
            close = [k for k in ALL_KEYS if _similar(k, key)]
            hint = f" (혹시 '{close[0]}'?)" if close else ""
            rep.err(f"{loc}: 알 수 없는 key '{key}'{hint} -- md_sim은 경고만 찍고 무시함")
    return P


def _similar(a, b):
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    if abs(len(a) - len(b)) > 2:
        return False
    # Levenshtein distance <= 2
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] <= 2


# ------------------------------------------ close collisions (md-sim-88) -----
# Pair Monte Carlo of the code's KDK step and soft core, like charges, thermal relative speeds (docs/TIME_STEP.txt).
# x = dt w / b0, y = rmin / b0; h = energy gain per particle and per n b0^2 w t in units of 2T (one species),
# j = rate of collisions with |dE| > 3T, same scaling. Rows: y; columns: x.
CC_X = (0.05, 0.1, 0.16, 0.32, 0.64)
CC_Y = (0.03, 0.1, 0.3, 1.0, 1.6)
CC_H = ((4.2e-7, 1.6e-4, 6.1e-3, 4.1e-1, 8.6),
        (3.8e-7, 1.1e-4, 2.5e-3, 1.3e-1, 2.4),
        (3.8e-7, 1.2e-5, 3.8e-4, 3.2e-2, 6.5e-1),
        (3.8e-7, 2.6e-6, 1.4e-5, 5.8e-4, 2.5e-2),
        (3.8e-7, 1.7e-6, 1.0e-5, 3.2e-4, 2.9e-3))
CC_J = ((4.9e-8, 1.3e-5, 2.2e-4, 5.5e-3, 5.8e-2),
        (4.9e-8, 1.3e-5, 2.2e-4, 5.5e-3, 5.8e-2),
        (3.8e-11, 6.2e-9, 3.2e-5, 5.5e-3, 5.8e-2),
        (1e-12, 1e-12, 1e-12, 9.1e-10, 8.7e-4),
        (1e-12, 1e-12, 1e-12, 1e-12, 8.9e-11))


def _cc_interp(tab, x, y):
    """bilinear in (log x, log y, log value), clamped to the table"""
    lx, ly = math.log(min(max(x, CC_X[0]), CC_X[-1])), math.log(min(max(y, CC_Y[0]), CC_Y[-1]))
    def cell(g, v):
        i = 0
        while i < len(g) - 2 and v > math.log(g[i + 1]):
            i += 1
        return i, (v - math.log(g[i])) / (math.log(g[i + 1]) - math.log(g[i]))
    i, fx = cell(CC_X, lx)
    j, fy = cell(CC_Y, ly)
    v = lambda jj, ii: math.log(tab[jj][ii])
    return math.exp((1 - fy) * ((1 - fx) * v(j, i) + fx * v(j, i + 1))
                    + fy * ((1 - fx) * v(j + 1, i) + fx * v(j + 1, i + 1)))


def collision_heating(species, g_code, rmin, dt, time, volume):
    """Expected heating (fraction of the kinetic energy) by unresolved like-charge pair collisions in an NVE run.

    species: dicts n (count), m, q, T (code units, T = m <w^2> per component). For each like-charge pair:
    w^2 = T_a/m_a + T_b/m_b, T_ab = mu w^2, b0 = g_code q_a q_b / (2 T_ab). Returns None when nothing applies, else
    heat, jumps (expected number of |dE| > 3T), and x, y, a, b, dt20 of the pair with the largest heating."""
    kin = 1.5 * sum(s["n"] * s["T"] for s in species)
    if not (kin > 0 and volume > 0 and dt > 0 and time > 0 and rmin > 0):
        return None
    heat = jumps = 0.0
    best = None
    for a, A in enumerate(species):
        for b in range(a, len(species)):
            B = species[b]
            if not (A["n"] > 0 and B["n"] > 0 and A["m"] > 0 and B["m"] > 0 and A["q"] * B["q"] > 0):
                continue
            w2 = A["T"] / A["m"] + B["T"] / B["m"]
            if not w2 > 0:
                continue
            w = math.sqrt(w2)
            T = A["m"] * B["m"] / (A["m"] + B["m"]) * w2
            b0 = g_code * A["q"] * B["q"] / (2.0 * T)
            x, y = dt * w / b0, rmin / b0
            pairs = A["n"] * B["n"] / volume * (1.0 if a == b else 2.0) * b0 * b0 * w * time
            h = pairs * _cc_interp(CC_H, x, y) * 2.0 * T / kin
            heat += h
            jumps += pairs * _cc_interp(CC_J, x, y)
            if best is None or h > best[0]:
                best = (h, x, y, a, b, b0 / (20.0 * w))
    if best is None:
        return None
    return dict(heat=heat, jumps=jumps, x=best[1], y=best[2], a=best[3], b=best[4], dt20=best[5], over=best[1] > CC_X[-1])


# ------------------------------------------------------- particle files -----
class Particles:
    """What a particle file holds (from disk or predicted from a producer)."""
    def __init__(self, n, sid_counts=None, masses=None, charges=None, origin="disk",
                 step=None, t=None, flow=None, vth=None):
        self.n = n
        self.sid_counts = sid_counts or {}
        self.masses = masses or {}
        self.charges = charges or {}
        self.origin = origin
        self.step = step
        self.t = t
        self.flow = flow or {}       # species -> mean velocity (from a scan)
        self.vth = vth or {}         # species -> velocity spread per component


def scan_native(path, rep):
    """init_mode=file reader (init.c) emulation."""
    try:
        f = open(path, "r", errors="replace")
    except OSError as e:
        rep.err(f"init_file 을 열 수 없음: {path} ({e.strerror})")
        return None
    with f:
        first = f.readline()
        m = re.match(r"\s*([+-]?\d+)", first)
        if not m or int(m.group(1)) <= 0:
            rep.err(f"{path}: 첫 줄이 양의 입자 수가 아님 ('{first.strip()[:40]}')")
            return None
        n = int(m.group(1))
        i, lineno = 0, 1
        cnt, msum, qsum, vs, vss = {}, {}, {}, {}, {}
        bad_shown = 0
        nonfinite = 0
        for raw in f:
            lineno += 1
            if i >= n:
                if raw.strip():
                    rep.warn(f"{path}: 선언된 N={n} 뒤에 데이터가 더 있음 (line {lineno}~) -- "
                             f"무시되므로 다른 N의 파일일 수 있음")
                break
            if raw[0] in "#\n\r":
                continue
            if len(raw) >= 511:
                rep.err(f"{path} line {lineno}: 511자 초과 -- md_sim의 512 byte 버퍼에서 잘림")
            tok = raw.split()
            ok = len(tok) in (8, 9) and all(_FLT_FULL.match(t) or t.lower() in ("nan", "inf", "-inf")
                                             for t in tok[:8])
            if ok and len(tok) == 9 and not _INT_FULL.match(tok[8]):
                ok = False
            if not ok:
                if bad_shown < 3:
                    rep.err(f"{path} line {lineno}: 형식 오류 (x y z vx vy vz mass charge [species_id] 기대): "
                            f"'{raw.strip()[:70]}'")
                bad_shown += 1
                i += 1
                continue
            vals = [float(t) for t in tok[:8]]
            if not all(math.isfinite(v) for v in vals):
                nonfinite += 1
            sid = int(tok[8]) if len(tok) == 9 else 0
            if not (0 <= sid < MAX_SPECIES):
                rep.err(f"{path} line {lineno}: species_id {sid} 가 [0,{MAX_SPECIES}) 밖")
            cnt[sid] = cnt.get(sid, 0) + 1
            msum.setdefault(sid, set()).add(vals[6])
            qsum.setdefault(sid, set()).add(vals[7])
            v = vals[3:6]
            a = vs.setdefault(sid, [0.0, 0.0, 0.0])
            b = vss.setdefault(sid, [0.0, 0.0, 0.0])
            for k in range(3):
                a[k] += v[k]
                b[k] += v[k] * v[k]
            i += 1
        if bad_shown > 3:
            rep.err(f"{path}: 형식 오류 줄이 총 {bad_shown}개")
        if i < n:
            rep.err(f"{path}: N={n} 으로 선언됐지만 {i}개 줄만 있음 (파일이 잘렸거나 쓰는 중이었음)")
        if nonfinite:
            rep.err(f"{path}: NaN/Inf 값이 있는 입자 {nonfinite}개 -- 이전 런이 발산한 상태로 보임")
        if bad_shown or i < n:
            return None
    flow, vth = {}, {}
    for s, c in cnt.items():
        mean = [vs[s][k] / c for k in range(3)]
        var = sum(vss[s][k] / c - mean[k] ** 2 for k in range(3)) / 3
        flow[s], vth[s] = mean, math.sqrt(max(var, 0.0))
    p = Particles(n, cnt, {s: sorted(v) for s, v in msum.items()},
                  {s: sorted(v) for s, v in qsum.items()}, origin="disk", flow=flow, vth=vth)
    m = re.search(r"state_step(\d+)\.in$", path)
    if m:
        p.step = int(m.group(1))
    return p


def _parse_dump_line(line):
    m = re.match(r"([+-]?\d+),", line)
    if not m:
        return None
    rest = line[m.end():]
    out = []
    for k in range(3):
        mm = _FLT_PREFIX.match(rest)
        if not mm or mm.group(1) == "":
            return None
        out.append(float(mm.group(1)))
        rest = rest[mm.end():]
        if k < 2:
            if not rest.startswith(","):
                return None
            rest = rest[1:]
    return int(m.group(1)), out


def scan_fortran_file(path, rep, what):
    try:
        f = open(path, "r", errors="replace")
    except OSError as e:
        rep.err(f"Fortran {what} dump 를 열 수 없음: {path} ({e.strerror})")
        return None
    rows = []
    with f:
        for lineno, raw in enumerate(f, 1):
            if len(raw) >= 255:
                rep.err(f"{path} line {lineno}: 255자 초과 -- md_sim의 256 byte 버퍼에서 잘림")
                return None
            if not raw.strip():
                continue
            r = _parse_dump_line(raw)
            if r is None:
                rep.err(f"{path} line {lineno}: 형식 오류 (id,a,b,c 기대): '{raw.strip()[:60]}'")
                return None
            rows.append(r)
    return rows


def check_fortran_pair(pos_path, vel_path, n_expected, box_L, rep, label_counts):
    pos = scan_fortran_file(pos_path, rep, "position")
    vel = scan_fortran_file(vel_path, rep, "velocity")
    if pos is None or vel is None:
        return None
    ok = True
    for name, rows in (("pos", pos), ("vel", vel)):
        if len(rows) != n_expected:
            rep.err(f"Fortran {name} dump 줄 수 {len(rows)} ≠ species count 합 {n_expected} "
                    f"({label_counts}) -- Na/Nb 를 덤프를 쓴 런과 맞출 것")
            ok = False
        for i, (idx, _) in enumerate(rows[:n_expected]):
            if idx != i + 1:
                rep.err(f"Fortran {name} dump {i + 1}번째 줄의 id 가 {idx} (1..N 순서여야 함)")
                ok = False
                break
    bad = sum(1 for _, v in pos + vel if not all(math.isfinite(x) for x in v))
    if bad:
        rep.err(f"Fortran dump 에 NaN/Inf 가 있는 줄 {bad}개")
        ok = False
    if pos:
        lo = min(min(v) for _, v in pos)
        hi = max(max(v) for _, v in pos)
        tol = 1e-4 * box_L
        if lo < -tol or hi > box_L + tol:
            rep.err(f"Fortran 위치가 [{lo:.4f}, {hi:.4f}] 인데 상자는 [0, {box_L:.4f}] -- "
                    f"입자 수가 덤프를 쓴 런과 다름 (위치 최대값으로 보면 N ≈ {hi ** 3:.0f})")
            ok = False
    return vel if ok else None


# ------------------------------------------------------------- vel_dist -----
VD_KEYS = {"output", "report", "seed", "smax", "grid", "tries", "check_kmax", "correct_iter",
           "pilot", "num_species", "fix_low_moments", "temperature_convention"}
_COMP = {"x": 0, "y": 1, "z": 2}


def parse_vel_dist(path, rep):
    try:
        text = open(path, "r", errors="replace").read()
    except OSError as e:
        rep.err(f"vel_dist 입력을 열 수 없음: {path} ({e.strerror})")
        return None
    V = dict(output="vel.csv", nsp=1, counts=[0] * MAX_SPECIES, has_T=[False] * MAX_SPECIES)
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.lstrip(" \t")
        if not line or line[0] == "#" or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = _strip_value(value).strip()
        loc = f"line {lineno}"
        if key in VD_KEYS:
            if key == "output":
                V["output"] = value
            elif key == "num_species":
                V["nsp"] = c_atoi(value)
            elif key == "temperature_convention" and value not in ("physical", "gamma"):
                rep.err(f"{loc}: temperature_convention 은 physical 또는 gamma")
            elif key == "fix_low_moments" and value not in ("on", "off"):
                rep.warn(f"{loc}: fix_low_moments={value} 는 'on' 이 아니므로 off 로 처리됨")
            continue
        m = re.match(r"species(\d+)_(\S+)$", key)
        if not m or int(m.group(1)) >= MAX_SPECIES:
            rep.err(f"{loc}: vel_dist 가 모르는 key '{key}' (vel_dist 는 여기서 오류로 멈춤)")
            continue
        idx, field = int(m.group(1)), m.group(2)
        if field == "count":
            V["counts"][idx] = c_atoi(value)
        elif field in ("vT", "temperature"):
            V["has_T"][idx] = True
        elif field in ("mass", "drift"):
            pass
        elif re.match(r"M[0-3]\d$", field):
            l, k = int(field[1]), int(field[2])
            if (l == 0 and k <= 1) or (l == 1 and k == 0):
                rep.err(f"{loc}: {key}: M00/M01/M10 은 count/temperature/drift 로 정해짐")
                continue
            msg = _check_moment_value(l, value)
            if msg:
                rep.err(f"{loc}: {key}={value}: {msg}")
        else:
            rep.err(f"{loc}: vel_dist 가 모르는 key '{key}'")
    if not 1 <= V["nsp"] <= MAX_SPECIES:
        rep.err(f"vel_dist num_species={V['nsp']} (1..{MAX_SPECIES})")
        return None
    for s in range(V["nsp"]):
        if V["counts"][s] <= 0:
            rep.err(f"vel_dist species{s}_count 가 없거나 0")
        if not V["has_T"][s]:
            rep.err(f"vel_dist species{s} 에 _vT 또는 _temperature 가 없음")
    return V


def _check_moment_value(l, value):
    if l == 0:
        return None if _FLT_FULL.match(value) else "숫자 하나여야 함"
    if l == 1:
        p = value.split(",")
        return None if len(p) == 3 and all(_FLT_FULL.match(x) for x in p) else "x,y,z 세 숫자여야 함"
    comps = {}
    for item in value.split(","):
        if not item.strip():
            continue
        if ":" not in item:
            return f"'{item.strip()}': comp:value 형식이어야 함"
        c, v = item.split(":", 1)
        c = c.strip()
        if len(c) != l or any(ch not in _COMP for ch in c) or not _FLT_FULL.match(v):
            return f"'{item.strip()}': 성분 이름/값을 읽을 수 없음"
        comps[tuple(sorted(_COMP[ch] for ch in c))] = float(v)
    # tracelessness: l=2: sum_i T_ii; l=3: sum_j T_ijj for each i
    if l == 2:
        tr = [sum(comps.get((i, i), 0.0) for i in range(3))]
    else:
        tr = [sum(comps.get(tuple(sorted((i, j, j))), 0.0) for j in range(3)) for i in range(3)]
    if any(abs(t) > 1e-12 for t in tr):
        return f"traceless 가 아님 (trace = {', '.join(f'{t:g}' for t in tr)}); 적지 않은 성분은 0"
    return None


# ------------------------------------------------------------ the run model --
class World:
    """Files and folders as they will be when each command starts."""
    def __init__(self):
        self.products = {}        # abs path -> (Particles or 'opaque', producer label, job id)
        self.claimed_dirs = set() # run folders created by earlier runs in this script
        self.nominal_run = {}     # nominal (requested) run folder -> actual folder
        self.outputs = {}         # abs output file -> producer label
        self.pending_jobs = {}    # job id -> (label, uses_gpu, gpu_env)
        self.job_counter = 0
        self.disk = {}            # mount/ancestor -> bytes

    def exists(self, path):
        return os.path.exists(path) or path in self.products or path in self.claimed_dirs or \
            any(p.startswith(path.rstrip("/") + "/") for p in self.products) or \
            any(d.startswith(path.rstrip("/") + "/") for d in self.claimed_dirs)


def _abs(cwd, p):
    return os.path.normpath(os.path.join(cwd, os.path.expanduser(p)))


def _nearest_existing(path):
    p = path
    while p and not os.path.exists(p):
        np_ = os.path.dirname(p)
        if np_ == p:
            break
        p = np_
    return p or "/"


def _fmt_bytes(b):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if b < 1024 or unit == "TB":
            return f"{b:.0f} {unit}" if unit == "B" else f"{b:.1f} {unit}"
        b /= 1024.0


def _fmt_time(sec):
    if sec >= 86400:
        return f"{sec / 86400:.1f} d"
    if sec >= 3600:
        return f"{sec / 3600:.1f} h"
    return f"{sec / 60:.0f} min"


def dump_steps(P):
    """Global steps at which main.c's dump_due() fires."""
    s0, n, di = P["start_step"], P["num_steps"], P["dump_interval"]
    if di <= 0 or n < 0:
        return []
    steps = []
    if s0 == 0:
        steps.append(0)
    first = (s0 // di + 1) * di
    steps.extend(range(first, s0 + n, di))
    steps.append(s0 + n)
    return sorted(set(steps))


def resolve_lookup(world, path):
    """Return (Particles|None, producer, job, note) for a file needed by a run."""
    if path in world.products:
        prod = world.products[path]
        return prod[0], prod[1], prod[2], None
    # a path inside a run folder whose real name got a _2 suffix
    for nominal, actual in world.nominal_run.items():
        if actual != nominal and path.startswith(nominal + "/"):
            alt = actual + path[len(nominal):]
            return None, None, None, (nominal, actual, alt)
    return None, None, None, None


def check_md_run(cmd, rep, world, ctx):
    """One md_sim / md_sim_gpu invocation. ctx: cwd, binary, input, gpu_env, background, label."""
    cwd, inp = ctx["cwd"], ctx["input"]
    P = parse_md_input(inp, rep)
    if P is None:
        return
    given = P["_given"]
    label = ctx["label"]

    # ---- binary / backend
    binary = ctx.get("binary")
    if binary:
        bname = os.path.basename(binary)
        if P["backend"] == "gpu" and bname == "md_sim":
            rep.err("backend=gpu 인데 CPU 전용 md_sim 으로 실행함 -- md_sim 이 즉시 종료함 "
                    "(./md_sim_gpu 로 실행할 것)")
        if bname == "md_sim_gpu" and P["backend"] == "cpu":
            rep.warn("md_sim_gpu 로 실행하지만 backend=cpu (기본값) -- GPU 를 쓰지 않음. "
                     "의도라면 무시, 아니면 backend=gpu 추가")

    # ---- basic numbers
    ns = P["num_species"]
    if P["num_steps"] < 0:
        rep.err(f"num_steps={P['num_steps']} < 0")
    elif P["num_steps"] == 0:
        rep.warn("num_steps=0: 초기 상태만 기록하고 끝남")
    if "num_steps" not in given:
        rep.warn("num_steps 가 없음 -- 기본값 1000 이 쓰임")
    if not P["dt"] > 0:
        rep.err(f"dt={P['dt']} 는 양수여야 함")
    if "dt" not in given:
        rep.warn("dt 가 없음 -- 기본값 0.001 이 쓰임")
    if P["thermostat_type"] != "rescale":   # md-sim-76
        if not P["thermostat_tau"] > 0:
            rep.err("thermostat_tau 는 양수여야 함 (t_p 단위)")
        if not 1 <= P["thermostat_nhc_chain"] <= 8:
            rep.err("thermostat_nhc_chain 은 1..8")
        if P["thermostat_type"] == "nhc" and P["thermostat_nhc_chain"] >= 2:   # md-sim-78
            ts = [P["species"][k]["temperature"] for k in range(P["num_species"]) if P["species"][k]["temperature"] > 0]
            if ts and max(ts) > min(ts) * (1 + 1e-12):
                rep.warn(f"thermostat_nhc_chain={P['thermostat_nhc_chain']} 과 서로 다른 종 온도: 두 온도 정상 상태에서 chain 변수가 "
                         "끝없이 자라 종 온도가 서로 쪽으로 밀리고, N 이 크면 확장 에너지도 보존되지 않음. "
                         "thermostat_nhc_chain=1 을 쓴다 (docs/THERMOSTAT.txt 9)")
        if P["legacy_rescale"] != "off":
            rep.err(f"thermostat_type={P['thermostat_type']} 와 legacy_rescale 을 함께 쓸 수 없음")
        if P["thermostat_steps"] <= 0:
            rep.warn(f"thermostat_type={P['thermostat_type']} 인데 thermostat_steps=0 -- thermostat 이 켜지지 않음")
        if "thermostat_interval" in given:
            rep.warn("thermostat_interval 은 rescale 에만 쓰임 (andersen, langevin, nhc 는 매 step)")
        rep.info(f"thermostat={P['thermostat_type']} ({P['thermostat_frame']} frame), tau {P['thermostat_tau']} t_p, "
                 f"GLOBAL step <= {P['thermostat_steps']}; docs/THERMOSTAT.txt")
    if P["thermostat_nhc_state"] and P["thermostat_type"] != "nhc":
        rep.err("thermostat_nhc_state 는 thermostat_type=nhc 에만 (restart.in 이 씀)")
    if P["posopt"] != "off":   # md-sim-72
        if P["continue_run"] == "on":
            rep.err("posopt 와 continue_run=on 을 함께 쓸 수 없음 (이어 돌리기는 최적화된 상태에서 시작; restart.in 이 posopt=off)")
        if P["thermostat_steps"] > 0:
            rep.err("posopt 와 thermostat_steps 를 함께 쓸 수 없음 (posopt 가 준비 단계)")
        if P["legacy_rescale"] != "off":
            rep.err("posopt 와 legacy_rescale 을 함께 쓸 수 없음")
        if not (P["posopt_window"] > 0 and 0 <= P["posopt_scale_min"] <= P["posopt_scale_max"]
                and P["posopt_scale_max"] >= P["posopt_window"] and 0 < 3 * P["posopt_sample"] <= P["posopt_window"]
                and P["posopt_cycle"] > 0 and P["posopt_z"] > 0
                and ((P["posopt_cycles_min"] == 0 and P["posopt_cycles_max"] == 0) or 2 <= P["posopt_cycles_min"] <= P["posopt_cycles_max"])):
            rep.err("posopt 설정: posopt_window > 0, 0 <= posopt_scale_min <= posopt_scale_max, posopt_scale_max >= posopt_window, "
                    "0 < 3 posopt_sample <= posopt_window, posopt_cycle > 0, posopt_z > 0, 2 <= posopt_cycles_min <= posopt_cycles_max (둘 다 0 = stage 2 없음)")
        rep.info(f"posopt={P['posopt']}: step 0 전에 위치 최적화 (t_p 단위 {P['posopt_scale_min']}-{P['posopt_scale_max']} + 재배정 "
                 f"{P['posopt_cycles_min']}-{P['posopt_cycles_max']} cycle); 시간은 run 에 따라 다름, docs/POSOPT.txt")
    if P["yukawa_kappa"] < 0:   # md-sim-71
        rep.err(f"yukawa_kappa={P['yukawa_kappa']}: 0 이상 (kappa r0; 0 = Coulomb)")
    elif P["yukawa_kappa"] > 0:
        if P["force_method"] not in ("allpairs", "ewald"):
            rep.err(f"yukawa_kappa > 0 은 force_method=allpairs 또는 ewald 만 (지금 {P['force_method']})")
        if P["stress"] == "on":
            rep.err("yukawa_kappa > 0 과 stress=on 은 함께 쓸 수 없음 (Yukawa virial 없음)")
        rep.info(f"Yukawa: kappa r0 = {P['yukawa_kappa']} (에너지에 중성화 배경 -2 pi gamma Q^2/(kappa^2 V) 포함, docs/YUKAWA.txt)")
    if P["energy_interval"] < 0 or (P["energy_interval"] > 0 and P["output_interval"] > 0
                                     and P["energy_interval"] % P["output_interval"] != 0):   # md-sim-69
        rep.err(f"energy_interval={P['energy_interval']}: 0 또는 output_interval={P['output_interval']} 의 배수여야 함")
    elif P["energy_interval"] > P["output_interval"] > 0:
        rep.info(f"energy_interval={P['energy_interval']}: 사이의 출력 줄은 energy, energy_health 가 nan "
                 "(species_energy 도 이 간격). 궤적은 같음")
    if P["backend"] == "gpu" and P["force_method"] == "fmm" and P["pair_precision"] == "mixed":   # md-sim-86
        ns_ = P["num_species"]
        calls = 1 + ns_ + (ns_ * (ns_ - 1) // 2 if ns_ >= 3 else 0) if (P["species_energy"] == "on" and ns_ >= 2) else 1
        ei = P["energy_interval"] if P["energy_interval"] > 0 else P["output_interval"]
        if ei > 0 and 6.0 * calls / ei > 0.2:
            rep.warn(f"GPU FMM mixed: energy 줄마다 FP64 FMM 퍼텐셜 계산 {calls} 번 (한 번에 mixed 힘 약 6 step) -> {ei} step 마다면 "
                     f"stepping 시간의 약 {600.0 * calls / ei:.0f} % 추가. 긴 run 은 energy_interval (output_interval 의 배수) 을 "
                     "늘릴 것 (docs/BOX_ASPECT.txt, Cost)")
    if P["output_interval"] <= 0:
        rep.err(f"output_interval={P['output_interval']}: 0 이하이면 'step % output_interval' 에서 "
                f"0 으로 나누어 md_sim 이 바로 죽음")
    if P["dump_interval"] < 0:
        rep.warn("dump_interval < 0 은 0(덤프 끔)과 같음")
    if P["moment_interval"] < 0:
        rep.warn("moment_interval < 0 은 0(output_interval 사용)과 같음")
    if P["start_step"] < 0:
        rep.err("start_step < 0")
    if not 1 <= ns <= MAX_SPECIES:
        rep.err(f"num_species={ns}: 1..{MAX_SPECIES} 이어야 함")
        return
    for k in range(ns, MAX_SPECIES):
        extra = [f for f in SPECIES_FIELDS if f"species{k}_{f}" in given]
        if extra:
            rep.warn(f"species{k}_* 가 있지만 num_species={ns} 이므로 무시됨")
    sp = P["species"][:ns]

    # ---- moments
    toks = [t for t in re.split(r"[ ,\t]+", P["moments"].strip()) if t] if P["moments"].strip() != "none" else []
    if len(toks) > HM_MAXFILES:
        rep.err(f"moments: {len(toks)}개 (최대 {HM_MAXFILES})")
    for t in toks:
        if not re.match(r"[Mm][0-3][0-9]$", t):
            rep.err(f"moments: '{t}' 를 읽을 수 없음 (M<l><k>, l=0..3, k=0..9) -- md_sim 은 런 폴더를 "
                    f"만든 뒤 여기서 실패함")

    # ---- gamma / conventional
    gamma_mode = P["run_mode"] == "gamma"
    if gamma_mode:
        if not P["coupling_gamma"] > 0:
            rep.err(f"coupling_gamma={P['coupling_gamma']} 는 양수여야 함")
        for k in ("box_length", "gamma"):
            if k in given:
                rep.warn(f"run_mode=gamma 에서는 {k} 가 자동으로 정해지므로 입력값은 무시됨")
    else:
        if "coupling_gamma" in given:
            rep.warn("run_mode=conventional 에서는 coupling_gamma 가 무시됨 (gamma 를 씀). "
                     "run_mode=gamma 를 빠뜨린 것은 아닌지 확인")
        if not P["box_length"] > 0:
            rep.err(f"box_length={P['box_length']} 는 양수여야 함")
    tscale = 0.5 if gamma_mode else 1.0

    # ---- initial state
    parts = None
    im = P["init_mode"]
    n_keys = sum(s["count"] for s in sp)
    if im in ("random", "fortran_dump"):
        for k, s in enumerate(sp):
            if s["count"] <= 0:
                rep.err(f"species{k}_count={s['count']}: init_mode={im} 에서는 양수여야 함")
            if not s["mass"] > 0:
                rep.err(f"species{k}_mass={s['mass']} 는 양수여야 함")
            if s["charge"] == 0:
                rep.warn(f"species{k}_charge=0: 이 species 는 힘을 받지 않음")
            if im == "random" and not s["temperature"] > 0:
                rep.err(f"species{k}_temperature={s['temperature']}: random 초기화에서 0 이면 속도가 전부 0 "
                        f"(sqrt(T/m)); 음수면 NaN")
    if im == "random":
        parts = Particles(n_keys, {k: s["count"] for k, s in enumerate(sp)},
                          {k: [s["mass"]] for k, s in enumerate(sp)},
                          {k: [s["charge"]] for k, s in enumerate(sp)}, origin="random")
        for k in ("init_file", "fortran_pos_file", "fortran_vel_file"):
            if k in given:
                rep.warn(f"init_mode=random 인데 {k} 가 있음 -- 파일은 쓰이지 않음 (init_mode 를 빠뜨렸는지 확인)")
        if P["start_step"] > 0:
            rep.warn(f"init_mode=random 인데 start_step={P['start_step']} -- 새 런인데 step/time 열이 "
                     f"{P['start_step']} 부터 시작함")
    elif im == "file":
        path = _abs(cwd, P["init_file"]) if P["init_file"] else ""
        if not P["init_file"]:
            rep.err("init_mode=file 인데 init_file 이 없음")
        else:
            parts = _need_particles(path, "init_file", rep, world, ctx, native=True)
        if parts is not None:
            if parts.step is not None and parts.step != P["start_step"]:
                lvl = rep.info if P.get("_new_experiment") else (rep.err if P["start_step"] == 0 else rep.warn)
                lvl(f"체크포인트는 step {parts.step} 인데 start_step={P['start_step']} -- step/time 열과 덤프 "
                    f"번호가 이어지지 않음 (이어 돌리기라면 start_step={parts.step})")
            ids = sorted(parts.sid_counts)
            if ids and ids[-1] >= ns:
                rep.err(f"파일에 species id {ids[-1]} 가 있지만 num_species={ns} -- 그 입자들은 species "
                        f"온도/유속/모멘트 출력에서 빠짐")
            for k, s in enumerate(sp):
                c = parts.sid_counts.get(k, 0)
                if f"species{k}_count" in given and c != s["count"]:
                    rep.warn(f"species{k}_count={s['count']} 이지만 파일에는 species {k} 입자가 {c}개 "
                             f"(파일 값이 쓰임; count 키는 이름표 역할만 함)")
                if f"species{k}_mass" in given and parts.masses.get(k) and \
                        any(abs(m - s["mass"]) > 1e-12 * max(1, abs(m)) for m in parts.masses[k]):
                    rep.warn(f"species{k}_mass={s['mass']} 이지만 파일의 질량은 {parts.masses[k][:3]} "
                             f"-- 파일 값이 쓰임")
                if f"species{k}_charge" in given and parts.charges.get(k) and \
                        any(abs(q - s["charge"]) > 1e-12 * max(1, abs(q)) for q in parts.charges[k]):
                    rep.warn(f"species{k}_charge={s['charge']} 이지만 파일의 전하는 {parts.charges[k][:3]} "
                             f"-- 파일 값이 쓰임")
    elif im == "fortran_dump":
        if not P["fortran_pos_file"] or not P["fortran_vel_file"]:
            rep.err("init_mode=fortran_dump 인데 fortran_pos_file / fortran_vel_file 이 없음")
        else:
            pp, vp = _abs(cwd, P["fortran_pos_file"]), _abs(cwd, P["fortran_vel_file"])
            L = (n_keys / max(P["box_aspect"], 1)) ** (1 / 3) if gamma_mode else P["box_length"]
            parts = _need_fortran(pp, vp, n_keys, L, sp, rep, world, ctx)
            m = re.search(r"t=\s*([0-9.]+)_pos\.csv$", pp)
            if m and P["dt"] > 0:
                t = float(m.group(1))
                step_t = t / P["dt"]
                if abs(step_t - round(step_t)) < 1e-6 and int(round(step_t)) != P["start_step"]:
                    rep.warn(f"덤프 시각 t={t:g} = step {int(round(step_t))} (dt={P['dt']:g}) 인데 "
                             f"start_step={P['start_step']} -- 시간 열이 덤프와 어긋남")
            if re.search(r"^t=.*_pos\.csv$", os.path.basename(pp)) and \
                    re.search(r"^t=.*_vel\.csv$", os.path.basename(vp)) and \
                    os.path.basename(pp).replace("_pos", "") != os.path.basename(vp).replace("_vel", ""):
                rep.warn(f"pos/vel 파일 이름의 시각이 다름: '{os.path.basename(pp)}' / '{os.path.basename(vp)}'")

    # ---- drift
    drifts = [s["drift"] for s in sp]
    if any(any(d) for d in drifts):
        if parts is not None and parts.flow:
            for k, d in enumerate(drifts):
                if any(d) and k in parts.flow:
                    u, v = parts.flow[k], parts.vth.get(k, 0.0) or 1e-300
                    if math.sqrt(sum(x * x for x in u)) > max(0.2 * math.sqrt(sum(x * x for x in d)), 5 * v
                                                              / math.sqrt(max(parts.sid_counts.get(k, 1), 1))):
                        (rep.info if P.get("_new_experiment") else rep.err)(f"species{k}: 초기 파일에 이미 유속 ({u[0]:+.3f},{u[1]:+.3f},{u[2]:+.3f}) 이 있는데 "
                                f"species{k}_drift={d} 를 또 더함 (두 번 더해짐)")
        if im == "file" and not P.get("_new_experiment"):
            rep.warn("init_mode=file 에 species drift 를 더함 -- 체크포인트에서 이어 돌리는 경우 유속이 "
                     "이미 속도에 있으므로 drift 키를 지워야 함 (의도된 것이면 무시)")
        masses = [s["mass"] for s in sp]
        counts = [(parts.sid_counts.get(k, s["count"]) if parts else s["count"]) for k, s in enumerate(sp)]
        ptot = [sum(c * m * d[a] for c, m, d in zip(counts, masses, drifts)) for a in range(3)]
        if any(abs(x) > 1e-9 * max(1, sum(counts)) for x in ptot):
            rep.info(f"drift 로 더해지는 총 운동량 = ({ptot[0]:+.4g},{ptot[1]:+.4g},{ptot[2]:+.4g}) (0 이 아님)")

    n_total = parts.n if parts else n_keys
    K = P["box_aspect"]   # md-sim-84: L = L_x = L_y, L_z = K L
    L = ((n_total / max(K, 1)) ** (1 / 3) if n_total > 0 else 0.0) if gamma_mode else P["box_length"]

    # ---- force method / cutoffs
    if not P["rmin2"] > 0:
        rep.err(f"rmin2={P['rmin2']}: 0 이하이면 soft core 가 없어져 가까운 쌍에서 힘이 발산")
    if P["species_power"] == "on":   # md-sim-83
        if P["species_power_interval"] <= 0:
            rep.err("species_power=on 에는 species_power_interval > 0 (step) 이 필요 -- md_sim 이 즉시 종료함")
        prs = []
        for tok in str(P["species_power_pairs"]).split(","):
            m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", tok)
            if not m:
                rep.err(f"species_power_pairs={P['species_power_pairs']}: 0-1 또는 0-1,0-2 꼴이어야 함"); prs = []; break
            prs.append((int(m.group(1)), int(m.group(2))))
        for a_, b_ in prs:
            if a_ == b_ or a_ >= P["num_species"] or b_ >= P["num_species"]:
                rep.err(f"species_power_pairs: {a_}-{b_} 는 num_species={P['num_species']} 아래의 서로 다른 두 종이어야 함")
        if len(prs) > 4:
            rep.err("species_power_pairs: 쌍은 4 개까지")
        if P["backend"] == "gpu" and P["gpu_count"] > 1:
            rep.err("species_power=on 은 gpu_count=1 에서만 -- md_sim_gpu 가 즉시 종료함")
        sps = set(x for pr in prs for x in pr)
        nmask = len(sps) + len(prs)
        if P["species_power_interval"] > 0:
            rep.info(f"species_power: 표본마다 힘 {nmask} 번 (stepping 과 같은 방법·정밀도), {P['species_power_interval']} step 마다 "
                     f"-> stepping 비용의 약 {100.0 * nmask / P['species_power_interval']:.1f} % 추가")
    if not (1 <= K <= 4096):   # md-sim-84 (docs/BOX_ASPECT.txt)
        rep.err(f"box_aspect={K}: 1..4096 의 정수 (L_z / L_x) -- md_sim 이 즉시 종료함")
    elif K > 1:
        why = None
        if str(P.get("gr_steps", "")).strip(): why = "gr_steps"
        elif P.get("entropy") == "on": why = "entropy=on"
        elif P.get("posopt", "off") != "off": why = "posopt"
        elif P.get("dump_interval", 0) > 0 and P.get("dump_format") in ("fortran", "both"): why = "dump_format=fortran/both"
        elif P["init_mode"] == "fortran_dump": why = "init_mode=fortran_dump"
        elif P["gpu_count"] > 1: why = "gpu_count > 1"
        elif P["backend"] == "gpu" and P["force_method"] not in ("ewald", "fmm"): why = "backend=gpu 의 allpairs/images (GPU 에서는 ewald, fmm 만)"
        if why:
            rep.err(f"box_aspect={K} > 1 은 {why} 와 함께 쓸 수 없음 (md-sim-84) -- md_sim 이 즉시 종료함")
        if P["init_mode"] == "random" and not (P.get("thermostat_steps", 0) > 0 and P.get("thermostat_type") in ("langevin", "andersen")):   # md-sim-85
            rep.warn(f"box_aspect={K} 에 init_mode=random: 차폐되지 않은 긴 파장 z 모드가 플라즈마 진동을 크게 들뜨게 함 "
                     "(압력 비등방, kmodes 잡음). 평형 시작을 권함: 정육면체 평형 dump 를 tools/tile_state.py 로 이어 붙이거나, "
                     "thermostat_type=langevin 구간을 둠 (docs/BOX_ASPECT.txt)")
        if L > 0:
            rep.info(f"box_aspect={K}: L_x = L_y = {L:.6g}, L_z = {K * L:.6g} (N/V 는 정육면체와 같음)")
            if P["force_method"] == "ewald":
                rep.info(f"box_aspect={K}: Ewald k 벡터 수가 같은 L_x 의 정육면체의 약 {K} 배 (L_z 에 비례) -- 큰 K 에서는 FMM (cpu) 이 쌈")
            if P["force_method"] == "fmm" and n_total > 0:
                per_root = n_total / K
                rep.info(f"box_aspect={K}: FMM 은 정육면체 뿌리 {K} 개, 뿌리당 입자 {per_root:.0f}")
    if P.get("kmodes") == "on":   # md-sim-84
        if P["kmodes_interval"] <= 0:
            rep.err("kmodes=on 에는 kmodes_interval > 0 (step) 이 필요 -- md_sim 이 즉시 종료함")
        if not (1 <= P["kmodes_m"] <= 4096):
            rep.err(f"kmodes_m={P['kmodes_m']}: 1..4096")
        if L > 0 and P["kmodes_m"] >= 1:
            import math as _m
            rep.info(f"kmodes: k = 2 pi m / L_z, m = 1..{P['kmodes_m']} (k_min = {2 * _m.pi / (max(K, 1) * L):.4g}), "
                     f"표본마다 O(N x {P['kmodes_m']}), {P['kmodes_interval']} step 마다")
    if P["rmin2_attract"] < 0:   # md-sim-82
        rep.err(f"rmin2_attract={P['rmin2_attract']}: 0 이상이어야 함 (0 = 끌리는 쌍도 rmin2)")
    rmax2 = P["rmax2"]
    if P["rmax_box"] > 0 and L > 0:
        rmax2 = (P["rmax_box"] * L) ** 2
    fm = P["force_method"]
    if fm == "images" and P["rmax2"] >= NO_CUTOFF and P["rmax_box"] <= 0:
        rep.err("force_method=images 에는 rmax_box (예: 1.5) 또는 rmax2 가 필요 -- md_sim 이 즉시 종료함")
    if fm == "ewald":
        if "rmax2" in given or P["rmax_box"] > 0:
            rep.warn("force_method=ewald 는 rmax2/rmax_box 를 쓰지 않음")
        if not 0 < P["ewald_tol"] < 1:
            rep.err(f"ewald_tol={P['ewald_tol']} 는 0 과 1 사이여야 함")
        if P["ewald_rc"] > 0.5 * L > 0:
            rep.warn(f"ewald_rc={P['ewald_rc']:g} > L/2={0.5 * L:.4g}: L/2 로 줄어듦")
    elif any(k in given for k in ("ewald_tol", "ewald_alpha", "ewald_rc", "ewald_nmax")) and not (fm == "fmm" and P["stress"] == "on"):
        rep.warn(f"force_method={fm} 인데 ewald_* 키가 있음 -- 무시됨 (force_method=ewald 를 빠뜨렸는지 확인)")
    if P["bfield"] != 0 and P["bfield_beta"] > 0:   # md-sim-50 (docs/BFIELD.txt)
        rep.err("bfield 와 bfield_beta 를 함께 줌 -- 하나만 (md_sim 이 멈춤)")
    if P["bfield_beta"] < 0:
        rep.err("bfield_beta < 0")
    if P["bfield"] != 0 or P["bfield_beta"] > 0:
        rep.info("자기장 (z 방향): 실행 로그의 Omega dt 를 확인 (> 0.1 이면 경고). 에너지는 B = 0 과 같은 수준으로 보존된다")
    if P["stress"] == "on":   # md-sim-47
        if fm not in ("ewald", "fmm"):
            rep.err(f"stress=on 은 force_method=ewald 또는 fmm 에서만 됨 (지금 {fm}) -- md_sim 이 입력 오류로 멈춤")
        elif fm == "fmm":
            rep.info("stress=on, force_method=fmm: virial 은 출력 step 마다 FP64 Ewald (ewald_tol) 로 따로 계산한다. "
                     "GPU 에서 N 1e5 이면 한 번에 FMM step 수 개 분량이므로 output_interval 을 그에 맞게 (docs/STRESS.txt)")
    if fm == "fmm":
        if "rmax2" in given or P["rmax_box"] > 0:
            rep.warn("force_method=fmm 는 rmax2/rmax_box 를 쓰지 않음")
        if not (1 <= P["fmm_p"] <= 16 and P["fmm_ws"] in (1, 2) and P["fmm_level"] <= 7):
            rep.err(f"force_method=fmm 는 1 <= fmm_p <= 16, fmm_ws = 1 또는 2, fmm_level <= 7 이어야 함 "
                    f"(fmm_p={P['fmm_p']} fmm_ws={P['fmm_ws']} fmm_level={P['fmm_level']}) -- md_sim 이 즉시 종료함")
        else:
            rep.info(f"force_method=fmm: p={P['fmm_p']} ws={P['fmm_ws']} (기본 p=8 ws=2: N=40960 평형 상태에서 "
                     f"Ewald 대비 상대 RMS 힘 오차 ~4e-7, docs/FMM.txt). pair_precision=mixed 이면 GPU 에서 혼합 정밀도")
    elif any(k in given for k in ("fmm_p", "fmm_ws", "fmm_level", "fmm_leaf", "fmm_level_select", "fmm_smallbox")):
        rep.warn(f"force_method={fm} 인데 fmm_* 키가 있음 -- 무시됨 (force_method=fmm 를 빠뜨렸는지 확인)")
    wl = P.get("wall_limit", "")
    if wl:
        if not re.fullmatch(r"\d+:\d+:\d+|[0-9.eE+-]+", wl):
            rep.err(f"wall_limit={wl}: 초(예: 84600) 또는 HH:MM:SS 로 적을 것")
        else:
            rep.info(f"wall_limit={wl}: 시간이 되면 체크포인트와 <data>/restart.in 을 쓰고 종료(코드 3) -- docs/CHAIN_RUNS.txt")
    cs = P.get("checkpoint_seconds", "")
    if cs:
        if not re.fullmatch(r"\d+:\d+:\d+|[0-9.eE+-]+", cs):
            rep.err(f"checkpoint_seconds={cs}: 초(예: 1800) 또는 HH:MM:SS 로 적을 것")
        else:
            rep.info(f"checkpoint_seconds={cs}: 이 간격으로 체크포인트와 <data>/restart.in 을 갱신 (노드 장애 대비) -- docs/CHAIN_RUNS.txt")
    if P.get("continue_run") == "on" and P["init_mode"] != "file":
        rep.warn("continue_run=on 은 체크포인트(init_mode=file)에서 이어 돌릴 때만 의미가 있음")
    if P["pair_precision"] == "mixed":
        if P["backend"] != "gpu":
            rep.warn("pair_precision=mixed 는 GPU backend 에서만 쓰임 -- backend=cpu 는 fp64 로 계산")
        elif fm == "images":
            rep.warn("pair_precision=mixed 는 force_method=images 에 구현되지 않음 -- fp64 로 계산")
        elif fm == "fmm":
            rep.info("pair_precision=mixed + fmm: 근거리 FP32 (고정소수점 변위), M2L 보정 FP32. FP64 대비 상대 RMS ~3e-7 "
                     "(N=40960 덤프, CPU 에뮬레이션). 에너지 진단은 FP64")
        else:
            rep.info("pair_precision=mixed: 힘은 FP32 쌍 계산(상대 RMS ~3e-7), 에너지 진단은 FP64. "
                     "연구 런 전에 같은 입력을 fp64 로 짧게 돌려 energy drift 와 rate 를 비교할 것")
    if fm == "allpairs" and rmax2 < NO_CUTOFF and L > 0:
        rmax = math.sqrt(rmax2)
        if rmax > 0.5 * L * (1 + 1e-9):
            rep.warn(f"allpairs 에서 rmax={rmax:.4g} > L/2={0.5 * L:.4g}: 최소 이미지 거리가 √3 L/2 까지라 "
                     f"모서리 방향만 일부 쌍이 남는 비등방 컷오프가 됨 (Fortran 과 같게 하려면 rmax ≤ 0.5 L, "
                     f"더 긴 범위는 force_method=images)")
        rep.info("rmax 컷오프 사용: README 대로 energy_health 는 dt 를 줄여도 줄지 않는 drift 를 보임")
    if L > 0 and n_total > 0 and P["rmin2"] > 0:
        a = L / n_total ** (1 / 3)
        rmin = math.sqrt(P["rmin2"])
        if rmin > 0.2 * a:
            rep.warn(f"rmin={rmin:.4g} 이 평균 입자 간격 {a:.4g} 의 {rmin / a:.0%} -- soft core 가 너무 큼")
        if rmin >= 0.5 * L:
            rep.err(f"rmin={rmin:.4g} ≥ L/2")

    # ---- dt heuristic: fastest particle vs soft core
    if P["dt"] > 0 and P["rmin2"] > 0 and im == "random":
        vmax = 0.0
        for s in sp:
            if s["mass"] > 0 and s["temperature"] > 0:
                vmax = max(vmax, 5 * math.sqrt(tscale * s["temperature"] / s["mass"])
                           + math.sqrt(sum(x * x for x in s["drift"])))
        r = P["dt"] * vmax / math.sqrt(P["rmin2"])
        if r > 1:
            rep.warn(f"5σ 속도 입자가 한 step 에 soft core 반지름의 {r:.1f}배를 이동 (dt·v/rmin) -- "
                     f"근접 충돌이 해상되지 않을 수 있음 (경험적 기준)")

    # ---- md-sim-82: dt for attractive pairs (docs/RMIN_ATTRACT.txt): dt <= tau_core / 16,
    #      tau_core = sqrt(rmin^3 mu / (4 gamma_code |q_s q_t|)), mu = reduced mass (code units)
    g_code = (P["coupling_gamma"] / 2.0) if gamma_mode else P["gamma"]
    rmin2_a = P["rmin2_attract"] if P["rmin2_attract"] > 0 else P["rmin2"]
    if P["dt"] > 0 and rmin2_a > 0 and g_code > 0:
        for a in range(len(sp)):
            for b in range(a, len(sp)):
                qa, qb, ma, mb = sp[a]["charge"], sp[b]["charge"], sp[a]["mass"], sp[b]["mass"]
                if qa * qb < 0 and ma > 0 and mb > 0 and sp[a]["count"] > 0 and sp[b]["count"] > 0:
                    mu = ma * mb / (ma + mb)
                    tau = math.sqrt(rmin2_a ** 1.5 * mu / (4.0 * g_code * abs(qa * qb)))
                    if P["dt"] > tau / 8.0:
                        rep.warn(f"종 {a}-{b} 는 끌리는 쌍: soft core 를 지나는 시간 tau_core = {tau:.3g}, "
                                 f"dt = {P['dt']:.3g} > tau_core/8 -- 에너지 보존이 깨질 수 있음 "
                                 f"(권장 dt <= tau_core/16 = {tau / 16:.3g}; docs/RMIN_ATTRACT.txt)")

    # ---- md-sim-88: heating by unresolved close collisions of like charges (docs/TIME_STEP.txt)
    if P["dt"] > 0 and P["rmin2"] > 0 and g_code > 0 and L > 0 and n_total > 0 and P["num_steps"] > 0:
        T_c = []      # code temperature (m <w^2> per component) of each species
        for k, s in enumerate(sp):
            t_ = tscale * s["temperature"]
            if im == "file" and parts and parts.vth.get(k, 0.0) > 0:
                t_ = s["mass"] * parts.vth[k] ** 2
            T_c.append(t_)
        nk = [(parts.sid_counts.get(k, s["count"]) if parts else s["count"]) for k, s in enumerate(sp)]
        est = collision_heating([dict(n=nk[k], m=s["mass"], q=s["charge"], T=T_c[k]) for k, s in enumerate(sp)],
                                g_code, math.sqrt(P["rmin2"]), P["dt"], P["num_steps"] * P["dt"], max(K, 1) * L ** 3)
        if est:
            msg = (f"같은 부호 쌍의 근접 충돌: dt = b0/w 의 {est['x']:.2g} 배, rmin = {est['y']:.2g} b0 (종 {est['a']}-{est['b']}). "
                   f"예상 수치 가열은 {P['num_steps']} step 동안 운동 에너지의 약 {100 * est['heat']:.2g} %"
                   + (" 이상" if est["over"] else ""))
            if est["heat"] > 1e-3:
                rep.warn(msg + f" -- dt 를 줄일 것 (권장 dt <= b0/(20 w) = {est['dt20']:.3g}; docs/TIME_STEP.txt)")
            elif est["heat"] > 1e-4 or est["jumps"] >= 1:
                rep.info(msg + f", 한 번에 3T 넘게 뛰는 충돌의 기대 수 {est['jumps']:.2g} (docs/TIME_STEP.txt)")

    # ---- GPU
    if P["backend"] == "gpu":
        b = P["gpu_block_size"]
        if b > 1024 or b < 0:
            rep.err(f"gpu_block_size={b}: CUDA 블록당 스레드는 최대 1024")
        elif b and (b & (b - 1) or b < 32):
            rep.warn(f"gpu_block_size={b}: 32 이상 2의 거듭제곱이 안전 (tile 크기로 쓰임)")
    elif "gpu_block_size" in given:
        rep.warn("backend=cpu 인데 gpu_block_size 가 있음 -- backend=gpu 를 빠뜨렸는지 확인")
    gc = P["gpu_count"]   # md-sim-55 (docs/MULTI_GPU.txt)
    if gc < 1 or gc > 8:
        rep.err(f"gpu_count={gc}: 1 에서 8 까지")
    elif gc > 1:
        if P["backend"] != "gpu":
            rep.err(f"gpu_count={gc} 는 backend=gpu 에서만 됨 -- md_sim 이 입력 오류로 멈춤")
        elif P["force_method"] == "ewald":
            rep.err(f"gpu_count={gc} 는 force_method=fmm, allpairs, images 에서만 됨 -- Ewald 는 GPU 한 장으로 돈다")
        else:
            rep.info(f"gpu_count={gc}: 한 런을 GPU {gc} 장에 나눈다 (복제 방식, {P['force_method']}). 결과는 gpu_count=1 과 "
                     "byte 단위로 같다. job 이 GPU 를 그만큼 받아야 한다 (CUDA_VISIBLE_DEVICES).")

    # ---- output locations
    products_here = []
    if P["run_dir"] == "on":
        root = _abs(cwd, P["run_root"])
        name = P["run_name"].replace("/", "_") if P["run_name"] else None
        if P["run_name"] and "/" in P["run_name"]:
            rep.warn(f"run_name 의 '/' 는 '_' 로 바뀜 -> '{name}'")
        if name and re.search(r'[<>:"\\|?*]', name):
            rep.warn(f"run_name '{name}' 에 Windows/Dropbox 에서 쓸 수 없는 문자가 있음 (동기화 실패 가능)")
        if name:
            nominal = os.path.join(root, name)
            actual, k = nominal, 2
            if P.get("continue_run") == "on" and int(P["start_step"]) > 0:
                if not os.path.exists(nominal):
                    rep.info(f"continue_run=on 인데 런 폴더 '{os.path.relpath(nominal, cwd)}' 가 아직 없음 -- 새로 만듦")
                k = None
            while k is not None and (os.path.exists(actual) or actual in world.claimed_dirs):
                actual = f"{nominal}_{k}"
                k += 1
            if actual != nominal:
                why = "이미 존재" if os.path.exists(nominal) else "이 스크립트의 앞선 런이 같은 이름을 씀"
                rep.warn(f"런 폴더 '{os.path.relpath(nominal, cwd)}' 가 {why} -> 실제로는 "
                         f"'{os.path.basename(actual)}' 에 기록됨. 이 경로를 참조하는 뒤 런은 엉뚱한 파일을 읽게 됨")
            world.nominal_run[nominal] = actual
        else:
            actual = os.path.join(root, time.strftime("D=%Y%m%d+T=%H%M%S") + "(시각)")
        world.claimed_dirs.add(actual)
        base = os.path.basename(actual)
        out_file = os.path.join(actual, base + "Data", "timeseries.csv")
        dump_dir = os.path.join(actual, "dump")
        rel_len = len(os.path.join(P["run_root"], (name or "D=YYYYMMDD+T=HHMMSS_9"),
                                   (name or "D=YYYYMMDD+T=HHMMSS_9") + "Data", "timeseries.csv"))
        if rel_len >= 256:
            rep.err(f"런 폴더 경로가 너무 김 ({rel_len}자 ≥ 256): md_sim 이 시작 시 거부함")
        anc = _nearest_existing(root)
        if not os.access(anc, os.W_OK):
            rep.err(f"run_root '{P['run_root']}' 를 만들 수 없음 ({anc} 에 쓰기 권한 없음)")
        for k in ("output_file", "dump_dir"):
            if k in given:
                rep.info(f"run_dir=on 이라 {k} 는 무시됨")
        rep.info(f"출력: {os.path.relpath(actual, cwd)}/")
    else:
        out_file = _abs(cwd, P["output_file"])
        dump_dir = _abs(cwd, P["dump_dir"])
        d = os.path.dirname(out_file)
        if not (os.path.isdir(d) or d in world.claimed_dirs or
                any(x.startswith(d + "/") for x in world.claimed_dirs)):
            rep.err(f"run_dir=off 인데 output_file 의 폴더 '{os.path.relpath(d, cwd)}' 가 없음 -- md_sim 은 "
                    f"이 폴더를 만들지 않으므로 시작 시 실패 (mkdir -p 를 먼저 할 것)")
        if os.path.exists(out_file):
            rep.warn(f"output_file '{os.path.relpath(out_file, cwd)}' 가 이미 있음 -- 덮어씀")
        if out_file in world.outputs:
            rep.warn(f"output_file 이 앞선 {world.outputs[out_file]} 과 같음 -- 덮어씀")
        world.outputs[out_file] = label
        if P["dump_interval"] > 0 and os.path.isdir(dump_dir):
            rep.info(f"dump_dir '{os.path.relpath(dump_dir, cwd)}' 가 이미 있음 -- 같은 step 의 덤프는 덮어씀")

    # ---- products of this run
    steps = dump_steps(P)
    if P["dump_interval"] <= 0:
        rep.info("dump_interval=0: 체크포인트가 전혀 남지 않음 (이 런에서 이어 돌릴 수 없음)")
    last_parts = Particles(n_total, parts.sid_counts if parts else {}, parts.masses if parts else {},
                           parts.charges if parts else {}, origin=label)
    for st in steps:
        if P["dump_format"] in ("native", "both"):
            path = os.path.join(dump_dir, f"state_step{st:010d}.in")
            pr = Particles(last_parts.n, last_parts.sid_counts, last_parts.masses, last_parts.charges,
                           origin=label, step=st)
            world.products[path] = (pr, label, ctx.get("job"))
            products_here.append(path)
        if P["dump_format"] in ("fortran", "both"):
            t = st * P["dt"]
            for suf in ("pos", "vel"):
                path = os.path.join(dump_dir, f"t={t:8.4f}_{suf}.csv")
                pr = Particles(last_parts.n, last_parts.sid_counts, origin=label, step=st, t=t)
                world.products[path] = (pr, label, ctx.get("job"))
            if t >= 1e4:
                rep.warn(f"t={t:g}: Fortran 덤프 이름 형식 F8.4 를 넘어 파일 이름 폭이 달라짐")
    if steps:
        rep.info(f"체크포인트 step: {_steps_str(steps)}  (마지막: {steps[-1]})")

    # ---- size / time estimates
    N = max(n_total, 0)
    nsteps = max(P["num_steps"], 0)
    oi = P["output_interval"] if P["output_interval"] > 0 else 1
    rows = nsteps // oi + 2
    size = rows * (90 + ns * 70)
    mi = P["moment_interval"] if P["moment_interval"] > 0 else oi
    groups = ns + (1 if ns > 1 else 0)
    ncomp = {0: 1, 1: 3, 2: 5, 3: 7}
    size += (nsteps // mi + 2) * sum(20 + groups * ncomp.get(int(t[1]), 1) * 18 for t in toks
                                     if re.match(r"[Mm][0-3][0-9]$", t))
    per_dump = (N * 215 if P["dump_format"] in ("native", "both") else 0) + \
               (N * 170 if P["dump_format"] in ("fortran", "both") else 0)
    size += per_dump * len(steps)
    anc = _nearest_existing(dump_dir if P["dump_interval"] > 0 else os.path.dirname(out_file))
    world.disk[anc] = world.disk.get(anc, 0) + size
    msg = f"N={N}, {nsteps} steps (step {P['start_step']}→{P['start_step'] + nsteps}, " \
          f"t={P['start_step'] * P['dt']:g}→{(P['start_step'] + nsteps) * P['dt']:g}), 예상 출력 {_fmt_bytes(size)}"
    if ctx.get("ref") and P["backend"] == "gpu" and N > 0:
        n0, ms0 = ctx["ref"]
        fac = {"allpairs": 1.0}.get(fm)
        if fac:
            sec = ms0 * 1e-3 * (N / n0) ** 2 * nsteps * (1 + 1.0 / oi)
            world.eta = getattr(world, "eta", 0.0) + sec
            msg += f", 예상 시간 ~{_fmt_time(sec)} (--ref, N² 환산)"
    rep.info(msg)
    if ctx.get("background"):
        world.pending_jobs[ctx["job"]] = (label, P["backend"] == "gpu", ctx.get("gpu_env"))


def _steps_str(steps):
    if len(steps) <= 6:
        return ", ".join(map(str, steps))
    return f"{steps[0]}, {steps[1]}, ..., {steps[-2]}, {steps[-1]} ({len(steps)}개)"


def _wait_hint(rep, prod_label, prod_job, world):
    if prod_job is not None and prod_job in world.pending_jobs:
        rep.err(f"이 파일을 만드는 {prod_label} 이 '&' 로 백그라운드 실행 중이고 아직 'wait' 가 없음 -- "
                f"이 런이 시작할 때 파일이 아직 없음")


def _need_particles(path, what, rep, world, ctx, native):
    parts, prod, job, redirect = resolve_lookup(world, path)
    rel = os.path.relpath(path, ctx["cwd"])
    if parts is not None:
        rep.info(f"{what} '{rel}' 는 앞선 {prod} 이 만들 예정 (N={parts.n}, step {parts.step})")
        _wait_hint(rep, prod, job, world)
        return parts
    if redirect:
        nominal, actual, alt = redirect
        if os.path.exists(path):
            rep.err(f"{what} '{rel}' 는 '{os.path.relpath(nominal, ctx['cwd'])}' 폴더의 기존(옛) 파일임 -- "
                    f"이 스크립트의 앞선 런은 '{os.path.basename(actual)}' 폴더에 쓰므로 옛 상태에서 시작하게 됨")
        else:
            rep.err(f"{what} '{rel}' 가 생기지 않음 -- 앞선 런의 폴더 이름이 '{os.path.basename(actual)}' 로 "
                    f"바뀌어 실제 파일은 '{os.path.relpath(alt, ctx['cwd'])}'")
        return None
    if os.path.exists(path):
        return scan_native(path, rep) if native else None
    # inside a folder some earlier run writes, but no such step
    sib = sorted(p for p in world.products if os.path.dirname(p) == os.path.dirname(path)
                 and p.endswith(".in"))
    if sib:
        avail = [world.products[p][0].step for p in sib]
        rep.err(f"{what} '{rel}' 는 생기지 않음 -- 그 폴더에 앞선 {world.products[sib[0]][1]} 이 쓰는 "
                f"체크포인트 step 은 {_steps_str(avail)}")
        return None
    hint = ""
    d = os.path.dirname(path)
    if os.path.isdir(d):
        cand = sorted(f for f in os.listdir(d) if f.startswith("state_step"))
        if cand:
            hint = f"\n그 폴더에 있는 체크포인트: {', '.join(cand[-4:])}"
    elif any(c.startswith(d) or d.startswith(c) for c in world.claimed_dirs):
        hint = "\n(앞선 런이 그 근처 폴더에 쓰지만 이 파일 이름은 만들지 않음; dump_interval/dump_format 확인)"
    rep.err(f"{what} '{rel}' 가 없고, 스크립트의 앞선 어떤 런도 만들지 않음{hint}")
    return None


def _need_fortran(pp, vp, n_keys, L, sp, rep, world, ctx):
    found = []
    counts = "+".join(str(s["count"]) for s in sp)
    for path, what in ((pp, "fortran_pos_file"), (vp, "fortran_vel_file")):
        parts, prod, job, redirect = resolve_lookup(world, path)
        rel = os.path.relpath(path, ctx["cwd"])
        if parts is not None:
            rep.info(f"{what} '{rel}' 는 앞선 {prod} 이 만들 예정 (N={parts.n})")
            _wait_hint(rep, prod, job, world)
            if parts.n and parts.n != n_keys:
                rep.err(f"{what}: {prod} 이 만드는 파일은 N={parts.n} 인데 species count 합은 {n_keys} ({counts})")
            if getattr(parts, "vd_counts", None):
                vc = parts.vd_counts
                mine = [s["count"] for s in sp]
                if vc != mine[:len(vc)] or len(vc) != len(mine):
                    rep.err(f"{what}: vel_dist 의 species 순서/개수 {vc} 가 이 런의 {mine} 와 다름")
            found.append("pred")
        elif redirect:
            nominal, actual, alt = redirect
            rep.err(f"{what} '{rel}': 앞선 런의 폴더가 '{os.path.basename(actual)}' 로 바뀌어 "
                    f"이 경로의 파일은 {'옛 런의 것' if os.path.exists(path) else '생기지 않음'}")
            found.append(None)
        elif os.path.exists(path):
            found.append("disk")
        else:
            rep.err(f"{what} '{rel}' 가 없고, 앞선 어떤 단계도 만들지 않음")
            found.append(None)
    if found == ["disk", "disk"]:
        vel = check_fortran_pair(pp, vp, n_keys, L, rep, counts)
        if vel is None:
            return None
        cnt, flow, vth = {}, {}, {}
        i = 0
        for k, s in enumerate(sp):
            seg = [v for _, v in vel[i:i + s["count"]]]
            i += s["count"]
            if seg:
                c = len(seg)
                mean = [sum(v[a] for v in seg) / c for a in range(3)]
                var = sum(sum(v[a] ** 2 for v in seg) / c - mean[a] ** 2 for a in range(3)) / 3
                cnt[k], flow[k], vth[k] = c, mean, math.sqrt(max(var, 0))
        rep.info(f"Fortran dump 확인: N={n_keys}, 위치 범위 OK (L={L:.4f})")
        return Particles(n_keys, cnt, origin="disk", flow=flow, vth=vth)
    if found.count(None):
        return None
    if "disk" in found and "pred" in found:
        rep.info("pos/vel 중 하나는 디스크, 하나는 앞선 단계 산출물 (내용 검사는 존재하는 쪽만)")
        disk = pp if found[0] == "disk" else vp
        rows = scan_fortran_file(disk, rep, "position" if disk == pp else "velocity")
        if rows is not None and len(rows) != n_keys:
            rep.err(f"'{os.path.relpath(disk, ctx['cwd'])}' 줄 수 {len(rows)} ≠ species count 합 {n_keys}")
        if rows is not None and disk == pp:
            hi = max(max(v) for _, v in rows) if rows else 0
            lo = min(min(v) for _, v in rows) if rows else 0
            if lo < -1e-4 * L or hi > L * (1 + 1e-4):
                rep.err(f"위치 범위 [{lo:.4f},{hi:.4f}] 가 상자 [0,{L:.4f}] 밖 (N 불일치)")
    return Particles(n_keys, {k: s["count"] for k, s in enumerate(sp)}, origin="mixed")


def check_vel_dist_run(rep, world, ctx):
    V = parse_vel_dist(ctx["input"], rep)
    if V is None:
        return
    out = _abs(ctx["cwd"], V["output"])
    n = sum(V["counts"][:V["nsp"]])
    p = Particles(n, origin=ctx["label"])
    p.vd_counts = V["counts"][:V["nsp"]]
    world.products[out] = (p, ctx["label"], ctx.get("job"))
    rep.info(f"출력 '{os.path.relpath(out, ctx['cwd'])}' (Fortran 속도 형식, N={n}, species {p.vd_counts})")
    if not os.access(_nearest_existing(os.path.dirname(out)), os.W_OK):
        rep.err(f"vel_dist 출력 폴더에 쓸 수 없음: {os.path.dirname(out)}")
    elif not os.path.isdir(os.path.dirname(out)) and \
            not any(d.startswith(os.path.dirname(out)) for d in world.claimed_dirs):
        rep.err(f"vel_dist 출력 폴더 '{os.path.relpath(os.path.dirname(out), ctx['cwd'])}' 가 없음 "
                f"(vel_dist 는 폴더를 만들지 않음)")
    if ctx.get("background"):
        world.pending_jobs[ctx["job"]] = (ctx["label"], False, None)


# ------------------------------------------------------------ the script ----
PROGRAMS = {"md_sim": "md", "md_sim_gpu": "md", "vel_dist": "vd"}
PREFIX_CMDS = {"nohup", "time", "nice", "stdbuf", "env", "exec", "command", "taskset", "numactl"}


def check_binary(path, rep):
    if not os.path.exists(path):
        rep.err(f"실행 파일 '{path}' 가 없음 (make 를 먼저 할 것)")
        return
    if not os.access(path, os.X_OK):
        rep.err(f"'{path}' 에 실행 권한이 없음")
        return
    root = os.path.dirname(os.path.abspath(path))
    newest, nf = 0.0, None
    for d in SOURCE_DIRS + ("tools/vel_dist",):
        dd = os.path.join(root, d)
        if os.path.isdir(dd):
            for f in os.listdir(dd):
                if f.endswith((".c", ".cu", ".h")):
                    t = os.path.getmtime(os.path.join(dd, f))
                    if t > newest:
                        newest, nf = t, os.path.join(d, f)
    if nf and newest > os.path.getmtime(path) + 1:
        rep.warn(f"'{os.path.basename(path)}' 가 소스보다 오래됨 ({nf} 가 더 최신) -- make 를 다시 할 것")


class ScriptRunner:
    def __init__(self, script, rep, world, ref):
        self.script = os.path.abspath(script)
        self.rep, self.world, self.ref = rep, world, ref
        self.vars = {"0": self.script, "HOME": os.path.expanduser("~")}
        self.cwd = os.getcwd()
        self.nrun = 0
        self.checked_bins = set()
        self.gpu_env = os.environ.get("CUDA_VISIBLE_DEVICES")

    # -- small bash subset --------------------------------------------------
    def expand(self, s):
        s = re.sub(r"\$\(\s*dirname\s+\"?\$0\"?\s*\)", lambda m: os.path.dirname(self.script), s)
        s = re.sub(r"\$\(\s*pwd\s*\)", lambda m: self.cwd, s)

        def rep_var(m):
            name = m.group(1) or m.group(2)
            if name in self.vars:
                return self.vars[name]
            if name in os.environ:
                return os.environ[name]
            raise KeyError(name)
        return re.sub(r"\$\{(\w+)\}|\$(\w+|0)", rep_var, s)

    def run(self):
        rep = self.rep
        rep.section = f"script {os.path.relpath(self.script)}"
        try:
            raw = open(self.script, "rb").read()
        except OSError as e:
            rep.err(f"스크립트를 열 수 없음: {e.strerror}")
            return
        if b"\r\n" in raw:
            rep.err("스크립트에 Windows 줄바꿈(CRLF)이 있음 -- bash 가 '$'\\r': command not found' 로 실패함. "
                    "dos2unix 또는 편집기에서 LF 로 저장")
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
        text = re.sub(r"\\\n", " ", text)
        lines = text.split("\n")
        if not re.search(r"^\s*set\s+-[a-z]*e", text, re.M):
            rep.info("'set -e' 가 없음: 한 런이 실패해도 다음 런이 계속 실행됨 (실패한 런의 체크포인트를 "
                     "기다리는 뒤 런도 연달아 실패). 맨 위에 set -e 를 권장")
        self.exec_block(lines, 1)
        rep.section = "script 끝"
        if self.world.pending_jobs:
            rep.info(f"'wait' 없이 끝나는 백그라운드 작업: {', '.join(v[0] for v in self.world.pending_jobs.values())}")

    def exec_block(self, lines, base_lineno):
        i = 0
        while i < len(lines):
            line = lines[i]
            lineno = base_lineno + i
            stripped = self._strip_comment(line).strip()
            if not stripped:
                i += 1
                continue
            m1 = re.match(r"for\s+(\w+)\s+in\s+(.*?)\s*;\s*do\s+(.*?)\s*;?\s*done\s*$", stripped)
            if m1:      # one-line loop:  for x in a b; do cmd; done
                words = self.expand_words(m1.group(2), lineno)
                if words is None:
                    self.rep.section = f"script line {lineno}"
                    self.rep.warn(f"for 목록 '{m1.group(2)}' 를 펼칠 수 없음 -- 이 루프 안의 런은 검사하지 못함")
                else:
                    for w in words:
                        self.vars[m1.group(1)] = w
                        self.exec_block([m1.group(3)], lineno)
                i += 1
                continue
            m = re.match(r"for\s+(\w+)\s+in\s+(.*?)\s*;?\s*(do)?\s*$", stripped)
            if m:
                var, words_s, has_do = m.group(1), m.group(2), m.group(3)
                body, depth, j = [], 1, i + 1
                if not has_do:
                    while j < len(lines) and self._strip_comment(lines[j]).strip() != "do":
                        j += 1
                    j += 1
                while j < len(lines):
                    s = self._strip_comment(lines[j]).strip()
                    if re.match(r"(for|while|until)\b", s):
                        depth += 1
                    if re.match(r"done\b", s):
                        depth -= 1
                        if depth == 0:
                            break
                    body.append(lines[j])
                    j += 1
                words = self.expand_words(words_s, lineno)
                if words is None:
                    self.rep.section = f"script line {lineno}"
                    self.rep.warn(f"for 목록 '{words_s}' 를 펼칠 수 없음 -- 이 루프 안의 런은 검사하지 못함")
                else:
                    for w in words:
                        self.vars[var] = w
                        self.exec_block(body, lineno + 1)
                i = j + 1
                continue
            if re.match(r"(if|while|until|case|function)\b|\w+\s*\(\)\s*\{", stripped):
                self.rep.section = f"script line {lineno}"
                self.rep.info(f"'{stripped[:40]}' 구문은 해석하지 않음 -- 안쪽 명령은 순서대로 한 번씩 검사함")
            for cmd, sep in self._split_commands(stripped):
                self.exec_cmd(cmd, sep, lineno)
            i += 1

    def expand_words(self, s, lineno):
        try:
            s = self.expand(s)
        except KeyError:
            return None
        m = re.fullmatch(r"\$\(\s*seq\s+([-\d.]+)(?:\s+([-\d.]+))?(?:\s+([-\d.]+))?\s*\)", s.strip())
        if m:
            a = [x for x in m.groups() if x is not None]
            nums = [float(x) for x in a]
            if len(nums) == 1:
                lo, st, hi = 1, 1, nums[0]
            elif len(nums) == 2:
                lo, st, hi = nums[0], 1, nums[1]
            else:
                lo, st, hi = nums
            out, x = [], lo
            while x <= hi + 1e-9:
                out.append(str(int(x)) if float(x).is_integer() and all(float(v).is_integer() for v in nums)
                           else f"{x:g}")
                x += st
            return out
        if "$(" in s or "`" in s:
            return None
        try:
            words = shlex.split(s)
        except ValueError:
            return None
        out = []
        for w in words:
            bm = re.fullmatch(r"(.*)\{(\d+)\.\.(\d+)\}(.*)", w)
            if bm:
                out += [f"{bm.group(1)}{k}{bm.group(4)}" for k in range(int(bm.group(2)), int(bm.group(3)) + 1)]
                continue
            bm = re.fullmatch(r"(.*)\{([^{}]*,[^{}]*)\}(.*)", w)
            if bm:
                out += [f"{bm.group(1)}{x}{bm.group(3)}" for x in bm.group(2).split(",")]
                continue
            out.append(w)
        return out

    @staticmethod
    def _strip_comment(line):
        q, out = None, []
        for k, ch in enumerate(line):
            if q:
                if ch == q:
                    q = None
            elif ch in "'\"":
                q = ch
            elif ch == "#" and (k == 0 or line[k - 1] in " \t;"):
                break
            out.append(ch)
        return "".join(out)

    @staticmethod
    def _split_commands(s):
        """split on ; && || & | (outside quotes); returns [(cmd, separator_after)]"""
        out, cur, q, k = [], [], None, 0
        while k < len(s):
            ch = s[k]
            if q:
                cur.append(ch)
                if ch == q:
                    q = None
                k += 1
                continue
            if ch in "'\"":
                q = ch
                cur.append(ch)
                k += 1
                continue
            two = s[k:k + 2]
            if two in ("&&", "||"):
                out.append(("".join(cur), two))
                cur, k = [], k + 2
                continue
            if ch == "&" and not (k > 0 and s[k - 1] in ">") and not s[k + 1:k + 2] == ">":
                out.append(("".join(cur), "&"))
                cur, k = [], k + 1
                continue
            if ch in ";|":
                out.append(("".join(cur), ch))
                cur, k = [], k + 1
                continue
            cur.append(ch)
            k += 1
        if "".join(cur).strip():
            out.append(("".join(cur), ""))
        return [(c.strip(), sep) for c, sep in out if c.strip()]

    def exec_cmd(self, cmd, sep, lineno):
        rep, world = self.rep, self.world
        rep.section = f"script line {lineno}"
        if cmd in ("do", "done", "then", "fi", "else", "esac", "{", "}"):
            return
        if "md_check" in cmd:
            return
        try:
            expanded = self.expand(cmd)
        except KeyError as e:
            if re.search(r"md_sim|vel_dist", cmd):
                rep.warn(f"변수 ${e.args[0]} 를 알 수 없어 이 명령을 검사하지 못함: {cmd[:70]}")
            return
        try:
            toks = shlex.split(expanded)
        except ValueError:
            rep.warn(f"따옴표가 맞지 않아 해석하지 못함: {cmd[:70]}")
            return
        if not toks:
            return
        # assignments
        env = {}
        while toks and re.match(r"^\w+=", toks[0]):
            k, v = toks[0].split("=", 1)
            env[k] = v
            toks = toks[1:]
        if not toks:
            self.vars.update(env)
            if "CUDA_VISIBLE_DEVICES" in env:
                self.gpu_env = env["CUDA_VISIBLE_DEVICES"]
            return
        if toks[0] == "export":
            for t in toks[1:]:
                if "=" in t:
                    k, v = t.split("=", 1)
                    self.vars[k] = v
                    if k == "CUDA_VISIBLE_DEVICES":
                        self.gpu_env = v
            return
        if toks[0] == "cd":
            target = toks[1] if len(toks) > 1 else os.path.expanduser("~")
            newd = _abs(self.cwd, target)
            if not os.path.isdir(newd) and newd not in world.claimed_dirs:
                rep.err(f"cd '{target}': 폴더가 없음")
            self.cwd = newd
            return
        if toks[0] == "wait":
            world.pending_jobs.clear()
            return
        if toks[0] in ("mkdir",):
            for t in toks[1:]:
                if not t.startswith("-"):
                    world.claimed_dirs.add(_abs(self.cwd, t))
            return
        if toks[0] == "cp" and len(toks) >= 3:
            src, dst = _abs(self.cwd, toks[-2]), _abs(self.cwd, toks[-1])
            if src in world.products:
                world.products[dst if not os.path.isdir(dst) else os.path.join(dst, os.path.basename(src))] = \
                    world.products[src]
            elif not os.path.exists(src) and not any(t.startswith("-") and "r" in t for t in toks[1:-2]):
                rep.err(f"cp: '{toks[-2]}' 가 없음")
            return
        # strip prefixes (nohup, env, CUDA_VISIBLE_DEVICES=.. after env, ...)
        while toks and (os.path.basename(toks[0]) in PREFIX_CMDS or re.match(r"^\w+=", toks[0])):
            if re.match(r"^\w+=", toks[0]):
                k, v = toks[0].split("=", 1)
                env[k] = v
            elif os.path.basename(toks[0]) in ("taskset", "nice", "numactl", "stdbuf"):
                toks = toks[1:]
                while toks and toks[0].startswith("-"):
                    toks = toks[1:]
                if toks and re.match(r"^[\d,x-]+$", toks[0]):
                    toks = toks[1:]
                continue
            toks = toks[1:]
        if not toks:
            return
        prog = os.path.basename(toks[0])
        # redirect targets create files, otherwise ignore other commands
        if prog not in PROGRAMS:
            for k, t in enumerate(toks):
                if t in (">", ">>") and k + 1 < len(toks):
                    world.products.setdefault(_abs(self.cwd, toks[k + 1]), ("opaque", f"line {lineno}", None))
            return
        args = []
        k = 1
        while k < len(toks):
            t = toks[k]
            if re.match(r"^\d*(>>?|<)&?$", t) or t in ("2>&1", "&>"):
                k += 2 if not t.endswith("&1") else 1
                continue
            if re.match(r"^\d*>>?\S", t) or t.startswith("<"):
                k += 1
                continue
            args.append(t)
            k += 1
        self.nrun += 1
        label = f"run #{self.nrun} ({prog} {args[0] if args else ''}, line {lineno})"
        rep.section = label
        binpath = _abs(self.cwd, toks[0]) if "/" in toks[0] else shutil.which(toks[0])
        if binpath and binpath not in self.checked_bins:
            self.checked_bins.add(binpath)
            check_binary(binpath, rep)
        elif not binpath:
            rep.err(f"'{toks[0]}' 를 PATH 에서 찾을 수 없음 (./{toks[0]} 로 실행해야 할 수 있음)")
        inp = args[0] if args else ("input/params.in" if PROGRAMS[prog] == "md" else None)
        if inp is None:
            rep.err("vel_dist 에 입력 파일 인자가 없음")
            return
        inpath = _abs(self.cwd, inp)
        if not os.path.exists(inpath):
            if inpath in world.products:
                rep.warn(f"입력 '{inp}' 는 스크립트가 실행 중에 만드는 파일 -- 내용을 미리 검사할 수 없음")
            else:
                rep.err(f"입력 파일 '{inp}' 가 없음 (현재 폴더: {self.cwd})")
            return
        gpu_env = env.get("CUDA_VISIBLE_DEVICES", self.gpu_env)
        background = sep == "&"
        world.job_counter += 1
        job = world.job_counter
        ctx = dict(cwd=self.cwd, input=inpath, binary=binpath or toks[0], label=label, job=job,
                   background=background, gpu_env=gpu_env, ref=self.ref)
        if background:
            gpus = [v for v in world.pending_jobs.values() if v[1]]
            if prog == "md_sim_gpu" and gpus:
                same = [v[0] for v in gpus if v[2] == gpu_env]
                if same:
                    rep.warn(f"GPU 런을 백그라운드로 동시에 실행: {', '.join(same)} 과 같은 GPU "
                             f"(CUDA_VISIBLE_DEVICES={gpu_env if gpu_env is not None else '미지정 = GPU 0'}) 를 나눠 써서 둘 다 느려짐")
        if PROGRAMS[prog] == "md":
            check_md_run(None, rep, world, ctx)
        else:
            check_vel_dist_run(rep, world, ctx)


# ------------------------------------------------------------------- main ---
def main(argv):
    args, strict, ref, quiet = [], False, None, False
    it = iter(argv[1:])
    for a in it:
        if a == "--strict":
            strict = True
        elif a == "--quiet":
            quiet = True
        elif a == "--ref":
            v = next(it, "")
            m = re.fullmatch(r"(\d+):([\d.]+)", v)
            if not m:
                print("--ref 는 N:ms 형식 (예: 8192:27)")
                return 2
            ref = (int(m.group(1)), float(m.group(2)))
        elif a.startswith("--ref="):
            m = re.fullmatch(r"(\d+):([\d.]+)", a[6:])
            ref = (int(m.group(1)), float(m.group(2))) if m else None
        elif a in ("-h", "--help"):
            print(__doc__)
            return 0
        else:
            args.append(a)
    if not args:
        print(__doc__)
        return 2

    rep = Report(quiet)
    world = World()
    for a in args:
        if a.endswith(".sh") or (os.path.isfile(a) and open(a, "rb").read(2) == b"#!"):
            ScriptRunner(a, rep, world, ref).run()
        else:
            # plain input files, in the given order, from the current directory
            kind = "vd" if _looks_like_vel_dist(a) else "md"
            if _looks_like_particle_file(a):
                rep.section = f"input {a}"
                rep.info("입자 파일(init_file 형식)로 보임 -- 입력 파일이 아니므로 건너뜀")
                continue
            world.job_counter += 1
            label = f"{'vel_dist' if kind == 'vd' else 'input'} {a}"
            rep.section = label
            ctx = dict(cwd=os.getcwd(), input=os.path.abspath(a), binary=None, label=label,
                       job=world.job_counter, background=False, gpu_env=None, ref=ref)
            if kind == "md":
                check_md_run(None, rep, world, ctx)
            else:
                check_vel_dist_run(rep, world, ctx)

    rep.section = "디스크 / 시간"
    for anc, b in world.disk.items():
        try:
            free = shutil.disk_usage(anc).free
        except OSError:
            continue
        msg = f"'{anc}' 에 예상 출력 합계 {_fmt_bytes(b)}, 남은 공간 {_fmt_bytes(free)}"
        if b > free:
            rep.err(msg + " -- 공간 부족")
        elif b > 0.8 * free:
            rep.warn(msg + " -- 80% 이상 사용")
        else:
            rep.info(msg)
    if getattr(world, "eta", 0):
        rep.info(f"GPU allpairs 런 예상 시간 합계 ~{_fmt_time(world.eta)} (--ref 기준 N² 환산, 순차 실행 가정)")

    print(rep.render())
    ne, nw = rep.count(ERR), rep.count(WARN)
    print()
    if ne:
        print(f"결과: ERROR {ne}개, WARN {nw}개 -- 실행하지 말고 고칠 것")
        return 1
    if nw and strict:
        print(f"결과: WARN {nw}개 (--strict) -- 확인 후 실행")
        return 1
    print(f"결과: 통과 (WARN {nw}개)" if nw else "결과: 통과")
    return 0


def _looks_like_particle_file(path):
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                if line.strip() and not line.lstrip().startswith("#"):
                    return bool(re.fullmatch(r"\s*\d+\s*", line)) and "=" not in f.read(4096)
    except OSError:
        pass
    return False


def _looks_like_vel_dist(path):
    try:
        text = open(path, "r", errors="replace").read()
    except OSError:
        return False
    return bool(re.search(r"^\s*(output|pilot|correct_iter|fix_low_moments|smax)\s*=", text, re.M)) and \
        not re.search(r"^\s*(num_steps|dt|run_mode|init_mode)\s*=", text, re.M)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
