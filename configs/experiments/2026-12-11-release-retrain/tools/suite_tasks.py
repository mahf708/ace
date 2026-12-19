"""Build the pool tasks of the rc3 suite (notes/RC3-SUITE.md) in eval/pending-tasks/suite-hold, with a walltime guard.
    python -I tools/suite_tasks.py        (configs must be committed; refuses to overwrite)
Header `#SUITE_HOURS h`: tools/suite_watch.sh queues the task only once a running pool has at least h hours left."""
import glob
import os
import subprocess
import sys

EXP = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
CF, OUT = f"{EXP}/eval/configs", f"{EXP}/eval/pending-tasks/suite-hold"


def g(*pats):
    fs = [f for p in pats for f in sorted(glob.glob(f"{CF}/{p}.yaml"))]
    assert fs, pats
    return fs


cpl = [f for m in (5, 6, 7, 8) for t in ("x4", "pct1", "x2", "x0p5", "x1p65", "ctl") for f in glob.glob(f"{CF}/suite-{t}-rc3-m{m}.yaml")]
c140 = [f for m in (11, 12, 13, 14) for t in ("x4140", "pct1140", "ctl140") for f in g(f"suite-{t}-rc3-m{m}")]
ext = g("suite-ext1980-rc3-*")
sst0 = g("suite-amip-p0-*", "suite-amip-p2-*", "suite-amip-p4-*")
sst = [f for f in g("suite-amip-*") if f not in sst0 and not any(k in f for k in ("-c313-", "-c473-", "-p0p5-", "-p1p5-", "-enso"))]
# name: (hours needed, nodes, configs). Measured: coupled ~290 s/yr, atmosphere alone ~230 s/yr, 4 per node.
TASKS = {
    "31-suite-cpl70-a": (7, 2, cpl[:8]), "31-suite-cpl70-b": (7, 2, cpl[8:16]), "31-suite-cpl70-c": (7, 2, cpl[16:]),
    "31-suite-cpl140-a": (13, 2, c140[:8]), "31-suite-cpl140-b": (13, 1, c140[8:]),
    "31-suite-held": (11, 2, g("suite-co2held1950-rc3-*", "suite-fx1pct-*")),
    "31-suite-step": (11, 2, g("suite-co2step473-*", "suite-amiphist-*")),
    "32-suite-ext-a": (3, 2, ext[:8]), "32-suite-ext-b": (3, 2, ext[8:16]), "32-suite-ext-c": (3, 2, ext[16:24]),
    "32-suite-mjo": (3, 2, ext[24:] + g("suite-mjofree-*")),
    "32-suite-sst-a": (0.5, 2, sst[::2]), "32-suite-sst-b": (0.5, 2, sst[1::2]),
    "31-suite-rev": (11, 2, g("suite-co2rev-*")),
    "31-suite-histctl": (11, 2, g("suite-histctl-*")), "32-suite-sst0": (0.5, 2, sst0),
    "31-suite-cpl140eq": (13, 2, g("suite-x2p2140-*", "suite-lin140-*")), "31-suite-onoise": (11, 2, g("suite-co2held1950-n0*")),
    "32-suite-sst2": (0.5, 2, g("suite-amip-c[34]*", "suite-amip-p0p5-*", "suite-amip-p1p5-*")),
    "32-suite-enso": (0.5, 2, g("suite-amip-enso*")),
    "32-suite-ocn": (2, 3, g("suite-ocn-*")),
    "32-suite-pisst": (1, 2, g("suite-pisst-*", "suite-erf-*")),
    "32-suite-s2s": (0.5, 2, g("suite-s2s-*")),
}
allc = [c for *_, cs in TASKS.values() for c in cs]
assert sorted(allc) == g("suite-*") and len(set(allc)) == 294, len(allc)
guard = open(f"{EXP}/pool/tasks-retired/50-diag-le-rc3.sh.ran-as-shared-done").read()
guard = guard[guard.index("MIN_LEFT_H=11"):guard.index("\nE=/pscratch") + 1]
for t, (h, n, cs) in TASKS.items():
    if any(os.path.exists(f"{d}/{t}.sh") for d in (OUT, f"{EXP}/pool/tasks")):
        print("exists, kept:", t)
        continue
    pr, nm = t.split("-", 1)
    subprocess.run([sys.executable, "-I", f"{EXP}/eval/make_task.py", pr, nm, *cs, "--nodes", str(n), "--out-dir", OUT], check=True)
    p = f"{OUT}/{t}.sh"
    s = open(p).read()
    assert s.count("\nset -u\n") == 1
    s = s.replace("\nset -u\n", "\nset -u\n# walltime guard: fme inference does not resume\n" + guard.replace("MIN_LEFT_H=11", f"MIN_LEFT_H={h}"))
    s = s.replace("#!/bin/bash\n", f"#!/bin/bash\n#SUITE_HOURS {int(h)}\n", 1)
    open(p, "w").write(s)
    subprocess.run(["bash", "-n", p], check=True)
