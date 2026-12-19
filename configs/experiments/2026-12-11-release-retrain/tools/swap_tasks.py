"""Build the pool tasks of the swapped-ocean forecasts (eval/s2d/make_swap.py) in eval/pending-tasks/suite-hold, walltime guard as tools/suite_tasks.py.
    python -I tools/swap_tasks.py        (configs must be committed; existing tasks are kept)
One arm per task, 2 nodes, 16 runs of ~0.6 h on 8 GPUs = two rounds."""
import glob
import os
import subprocess
import sys

EXP = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
OUT = f"{EXP}/eval/pending-tasks/suite-hold"
H, N = 1.5, 5
guard = open(f"{EXP}/pool/tasks-retired/50-diag-le-rc3.sh.ran-as-shared-done").read()
guard = guard[guard.index("MIN_LEFT_H=11"):guard.index("\nE=/pscratch") + 1]
for arm in ("sub", "top"):
    cs = sorted(glob.glob(f"{EXP}/eval/s2d/configs/swap-{arm}-rc3/*.yaml"))
    assert len(cs) == 78
    for k in range(N):
        t = f"32-suite-swap{k + 1}-{arm}"
        if any(os.path.exists(f"{d}/{t}.sh") for d in (OUT, f"{EXP}/pool/tasks")):
            print("exists, kept:", t)
            continue
        subprocess.run([sys.executable, "-I", f"{EXP}/eval/make_task.py", "32", t[3:], *cs[k::N], "--nodes", "2", "--out-dir", OUT], check=True)
        p = f"{OUT}/{t}.sh"
        s = open(p).read()
        assert s.count("\nset -u\n") == 1
        s = s.replace("\nset -u\n", "\nset -u\n# walltime guard: fme inference does not resume\n" + guard.replace("MIN_LEFT_H=11", f"MIN_LEFT_H={H}"))
        s = s.replace("#!/bin/bash\n", "#!/bin/bash\n#SUITE_HOURS 2\n", 1)
        open(p, "w").write(s)
        subprocess.run(["bash", "-n", p], check=True)
