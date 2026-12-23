#!/usr/bin/env python3
"""md-sim-88: the close-collision estimate of tools/check_inputs/md_check.py (docs/TIME_STEP.txt). No numpy, no md_sim."""
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools", "check_inputs"))
import md_check as mc

fails = 0


def check(ok, msg):
    global fails
    print(("PASS " if ok else "FAIL ") + msg)
    fails += 0 if ok else 1


one = lambda n=40960, m=1.0, q=1.0, T=0.5: dict(n=n, m=m, q=q, T=T)
H = lambda sp, G, rm, dt, t, V: mc.collision_heating(sp, G / 2, rm, dt, t, V)

# 1. a measured run: Gamma 0.00625, rmin 0.003, dt 0.0020, 2119 t0 -> Delta E / K = 7.2e-4 (docs/TIME_STEP.txt)
r = H([one()], 0.00625, 0.003, 0.0020, 2119.0, 40960.0)
check(0.5 < r["heat"] / 7.2e-4 < 2.0, "measured run: heating %.2e against 7.2e-4 (within a factor 2)" % r["heat"])
# 2. one species split into two labels gives the same number
r2 = H([one(20480), one(20480)], 0.00625, 0.003, 0.0020, 2119.0, 40960.0)
check(abs(r2["heat"] / r["heat"] - 1) < 1e-12 and abs(r2["jumps"] / r["jumps"] - 1) < 1e-12,
      "two labels of one species = one species")
# 3. scaling: charge x 2 with gamma / 4; mass x 4 with time and dt x 2
b = H([one()], 0.1, 0.005, 0.01, 100.0, 40960.0)
c = H([one(q=2.0)], 0.025, 0.005, 0.01, 100.0, 40960.0)
d = H([one(m=4.0)], 0.1, 0.005, 0.02, 200.0, 40960.0)
check(abs(c["heat"] / b["heat"] - 1) < 1e-12, "q -> 2q, gamma -> gamma/4: unchanged")
check(abs(d["heat"] / b["heat"] - 1) < 1e-12, "m -> 4m, dt and time x 2: unchanged")
# 4. a light species sets the time step
e = H([one(), one(m=0.01)], 0.1, 0.005, 0.0025, 100.0, 81920.0)
check((e["a"], e["b"]) == (1, 1) and abs(e["dt20"] - 0.05 / 20 / 10) < 1e-15,
      "mass 0.01: the light pair 1-1 leads, dt20 = b0/(20 w) = %.3g" % e["dt20"])
# 5. opposite charges are left to the attractive-pair rule
check(mc.collision_heating([one(q=1.0, n=10), one(q=-1.0, n=0)], 0.05, 0.005, 0.01, 1.0, 10.0)["b"] == 0
      and mc.collision_heating([dict(n=0, m=1, q=1, T=.5)], 0.05, 0.005, 0.01, 1.0, 10.0) is None, "no like pair: no estimate")
# 6. monotonic in dt
v = [H([one()], 0.1, 0.005, x, 100.0, 40960.0)["heat"] for x in (0.0025, 0.004, 0.006, 0.01, 0.02, 0.03)]
check(all(p < q for p, q in zip(v, v[1:])), "heating grows with dt: " + " ".join("%.1e" % x for x in v))

# 7. through the command line
TMPL = """run_mode=gamma
coupling_gamma=0.1
num_species=2
species0_count=5000
species0_mass=1
species0_charge=1
species0_temperature=1
species1_count=5000
species1_mass=%g
species1_charge=%g
species1_temperature=1
init_mode=random
force_method=ewald
rmin2=2.5e-5
dt=%g
num_steps=%d
output_interval=100
"""


def warned(m1, q1, dt, t=1000.0):
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "p.in")
        open(f, "w").write(TMPL % (m1, q1, dt, round(t / dt)))
        o = subprocess.run([sys.executable, mc.__file__, f], capture_output=True, text=True)
        o = o.stdout + o.stderr
        lines = [l for l in o.splitlines() if "근접 충돌: dt" in l]
        return any("dt 를 줄일 것" in l for l in lines), o


for m1, q1, dt, want, why in ((1, 1, 0.0025, False, "dt = b0/20"), (1, 1, 0.02, True, "dt = 0.4 b0"),
                              (0.01, 1, 0.0025, True, "mass 0.01 with the heavy species' dt"),
                              (0.01, 1, 0.00025, False, "mass 0.01, dt = b0/(20 w)"),
                              (1, 4, 0.01, False, "dt = 0.2 b0 of the unit charges, but only 1 t0: a short run")):
    t = 1000.0 if why[-3:] != "run" else 1.0
    got, out = warned(m1, q1, dt, t)
    check(got == want, "md_check %s: %s" % ("warns" if want else "is quiet", why))
    if got != want:
        print(out)

# 8. init_mode=file: the temperature comes from the state file, not from species0_temperature
import random
rng = random.Random(88)
with tempfile.TemporaryDirectory() as td:
    for T, want in ((1.0, True), (0.02, False)):     # reported T; b0 ~ 1/T: the cold state needs no small dt
        st = os.path.join(td, "s.in")
        sig = math.sqrt(T / 2)
        with open(st, "w") as f:
            f.write("4000\n")
            for i in range(4000):
                f.write("%g %g %g %g %g %g 1 1 0\n" % (tuple(rng.uniform(0, 4000 ** (1 / 3)) for _ in range(3))
                                                    + tuple(rng.gauss(0, sig) for _ in range(3))))
        f = os.path.join(td, "p.in")
        open(f, "w").write("run_mode=gamma\ncoupling_gamma=0.1\nnum_species=1\nspecies0_count=4000\nspecies0_mass=1\n"
                           "species0_charge=1\nspecies0_temperature=1\ninit_mode=file\ninit_file=%s\nforce_method=ewald\n"
                           "rmin2=2.5e-5\ndt=0.02\nnum_steps=50000\noutput_interval=100\n" % st)
        o = subprocess.run([sys.executable, mc.__file__, f], capture_output=True, text=True).stdout
        got = any("근접 충돌: dt" in l and "dt 를 줄일 것" in l for l in o.splitlines())
        check(got == want, "init_mode=file, state at T = %g: %s" % (T, "warns" if want else "is quiet"))
        if got != want:
            print(o)

print("test_md_check_dt: %s" % ("all PASS" if fails == 0 else "%d FAIL" % fails))
sys.exit(1 if fails else 0)
