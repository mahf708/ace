"""Build the pool tasks of the split coupled CO2 runs (eval/make_suite_split.py) and of the 1979-2014 prescribed-SST runs, walltime guard as
tools/swap_tasks.py. Configs must be committed. Coupled tasks go to eval/pending-tasks/split-hold: halves b may only be queued once the
halves a they continue are DONE (tools/split_watch.sh).
    python -I tools/split_tasks.py [--hist | --long | --inrange | --corr | --vert]"""
import glob
import os
import subprocess
import sys

EXP = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
C = f"{EXP}/eval/configs"
guard = open(f"{EXP}/pool/tasks-retired/50-diag-le-rc3.sh.ran-as-shared-done").read()
guard = guard[guard.index("MIN_LEFT_H=11"):guard.index("\nE=/pscratch") + 1]


def build(prio, name, cs, nodes, left, hours, out):
    t = f"{out}/{prio}-{name}.sh"
    if any(os.path.exists(f"{d}/{prio}-{name}.sh") for d in (out, f"{EXP}/eval/pending-tasks/suite-hold", f"{EXP}/pool/tasks")):
        return print("exists, kept:", name)
    assert (len(cs) <= 4 * nodes or prio == "33") and all(os.path.exists(c) for c in cs), (name, len(cs))
    subprocess.run([sys.executable, "-I", f"{EXP}/eval/make_task.py", prio, name, *cs, "--nodes", str(nodes), "--out-dir", out], check=True)
    s = open(t).read()
    assert s.count("\nset -u\n") == 1
    s = s.replace("\nset -u\n", "\nset -u\n# walltime guard: fme inference does not resume\n" + guard.replace("MIN_LEFT_H=11", f"MIN_LEFT_H={left}"))
    open(t, "w").write(s.replace("#!/bin/bash\n", f"#!/bin/bash\n#SUITE_HOURS {hours}\n", 1))
    subprocess.run(["bash", "-n", t], check=True)


if "--long" in sys.argv:  # quarters of 35 years of the 140-year runs, about 2.9 h, one node each; also queued by tools/hist3_watch.py
    runs = [f"suite-{e}140-rc3-m{m}" for m in (11, 12, 13, 14) for e in ("ctl", "x4", "pct1")]
    runs += [f"suite-{e}140-rc3-m{m}" for m in (11, 12, 13, 14) for e in ("x2p2", "lin")]
    for s in "abcd":
        for g in range(5):
            build("31", f"suite-long4-{s}{g + 1}", [f"{C}/{r}-seg{s}.yaml" for r in runs[4 * g:4 * g + 4]], 1, 3.2, 4, f"{EXP}/eval/pending-tasks/hist3-hold")
    sys.exit()
if "--inrange" in sys.argv:  # eval/make_inrange.py: 3 x 12 short runs, one node each (notes/INRANGE.md)
    for k, arms, left in (("a", ("base", "all", "co2"), 2.7), ("b", ("sstice", "sst", "uni"), 2.7)):
        build("33", f"inrange-{k}", [f"{C}/inr-{e}-arc3-s{s}.yaml" for e in arms for s in range(1, 5)], 1, left, 3, f"{EXP}/eval/pending-tasks")
    build("33", "pattern4k", [f"{C}/pat-{e}-arc3-s{s}.yaml" for e in ("tr4", "ex4", "cap4") for s in range(1, 5)], 1, 1.5, 2, f"{EXP}/eval/pending-tasks")
    sys.exit()
if "--corr" in sys.argv:  # eval/make_corr.py: heat correction changed in the coupled model (notes/CORRECTION.md)
    for m in (5, 6, 7, 8):
        build("36", f"corr-pi-{m}", [f"{C}/corr-{t}-{e}-rc3-m{m}.yaml" for e in ("e1000", "off") for t in ("x2", "ctl")], 1, 3.2, 4, f"{EXP}/eval/pending-tasks")
    for e in ("e250", "e1000", "off"):
        build("36", f"corr-hist-{e}", [f"{C}/corr-hist-{e}-rc3-m{m}.yaml" for m in (1, 2, 3, 4)], 1, 3.7, 4, f"{EXP}/eval/pending-tasks")
    sys.exit()
if "--vert" in sys.argv:  # eval/make_vert.py: 4 five-year and 4 thirty-day runs per node, about 35 min (notes/VERTICAL.md)
    for g, (two, f) in enumerate(((("x1", "x4"), "x1"), (("x2", "p4"), "x2"), (("x1p65", "p1"), "x4"), (("p2", "p4x4"), "p4")), 1):
        build("33", f"vert-{g}", [f"{C}/vert-{e}-arc3-s{s}.yaml" for e in two for s in (1, 2)] + [f"{C}/vertf-{f}-arc3-s{s}.yaml" for s in (1, 2, 3, 4)],
              1, 1.2, 2, f"{EXP}/eval/pending-tasks")
    sys.exit()
if "--hist" in sys.argv:  # thirds of 38 years of the runs from 1950, about 3.2 h; queued by tools/hist3_watch.sh
    H = lambda e, *ms: [f"suite-{e}-rc3-m{m}" for m in ms]  # noqa: E731
    G = {1: H("co2held1950", *range(1, 7)) + H("histctl", 1, 2), 2: H("histctl", 3, 4, 5, 6) + H("co2step473", 1, 2, 3, 4),
         3: H("co2step473", 5, 6) + H("co2rev", *range(1, 7)), 4: H("co2held1950-n0", 1, 2, 3) + H("co2held1950-n05", 1, 2, 3)}
    for s in "abc":
        for g, runs in G.items():
            build("31", f"suite-hist3-{s}{g}", [f"{C}/{r}-seg{s}.yaml" for r in runs], 2, 3.4, 4, f"{EXP}/eval/pending-tasks/hist3-hold")
    build("31", "suite-fxlong", [f"{C}/suite-{e}-arc3-s{k}.yaml" for e in ("fx1pct", "amiphist") for k in (1, 2)], 1, 11, 11, f"{EXP}/pool-long/tasks")
    sys.exit()
# 35 coupled years take 2.8 h (pi-rc3-m5: 70 years in 5.6 h); the first 4 nodes hold everything ECS and TCR need
core = [f"suite-{e}-rc3-m{m}" for m in (5, 6, 7, 8) for e in ("x4", "pct1")] + ["suite-ctl-rc3-m7", "suite-ctl-rc3-m8"]
core += [f"suite-x2-rc3-m{m}" for m in (5, 6, 7, 8)] + ["suite-x1p65-rc3-m5", "suite-x1p65-rc3-m6"]
rest = ["suite-x1p65-rc3-m7", "suite-x1p65-rc3-m8"] + [f"suite-x0p5-rc3-m{m}" for m in (5, 6, 7, 8)]
for tag, runs, n in (("core", core, 4), ("rest", rest, 2)):
    for s in "ab":
        build("31", f"suite-split-{tag}-{s}", [f"{C}/{r}-seg{s}.yaml" for r in runs], n, 3.2, 3, f"{EXP}/eval/pending-tasks/split-hold")
build("31", "suite-cess79", sorted(glob.glob(f"{C}/suite-aimip79-*.yaml")), 3, 2.7, 3, f"{EXP}/eval/pending-tasks/suite-hold")
