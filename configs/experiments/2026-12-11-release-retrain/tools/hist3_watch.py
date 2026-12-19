"""Queue the thirds of the 114-year runs (tools/split_tasks.py --hist). A task moves from eval/pending-tasks/hist3-hold to pool/tasks when the
pieces it continues are DONE and a running pool of 6 nodes or more has free nodes and at least HOURS left, while no such pool with less
time has free nodes (it would take the task and hand it back). Stop: touch pool/STOP-HIST3-WATCH
    python -I tools/hist3_watch.py [--once]"""
import datetime
import glob
import os
import re
import subprocess
import sys
import threading

EXP = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
HOLD, POOL, HOURS, NEED = f"{EXP}/eval/pending-tasks/hist3-hold", f"{EXP}/pool", 3.5, 2


def hours(s):
    d, s = s.split("-") if "-" in s else (0, s)
    q = [int(x) for x in s.split(":")]
    return int(d) * 24 + sum(x / 60 ** i for i, x in enumerate([0] * (3 - len(q)) + q))


def pools():
    out = []
    q = subprocess.run(["squeue", "-h", "-u", os.environ["USER"], "-t", "R", "-o", "%i %D %L"], capture_output=True, text=True, timeout=60)
    for line in q.stdout.splitlines():
        j, n, left = line.split()
        h = f"{POOL}/state/{j}/heartbeat"
        if int(n) >= 6 and os.path.exists(h):
            out.append((j, int(re.search(r" free (\d+)", open(h).read())[1]), hours(left)))
    return out


def ready(t):
    for c in re.findall(r"/\S+-seg[abc]\.yaml", open(t).read()):
        d, s = re.search(r"^experiment_dir: (\S+)/segment_(\w)", open(c).read(), re.M).groups()
        if s != "a" and not os.path.exists(f"{d}/segment_{chr(ord(s) - 1)}/DONE"):
            return False
    return True


def step():
    waiting = [t for t in glob.glob(f"{POOL}/tasks/31-suite-hist3-*.sh") if not any(os.path.exists(f"{POOL}/{d}/{os.path.basename(t)}") for d in ("claims", "done"))]
    p = pools()
    if any(f >= NEED and h < HOURS for _, f, h in p):
        return
    room = max([f // NEED for _, f, h in p if h >= HOURS], default=0) - len(waiting)
    for t in sorted(glob.glob(f"{HOLD}/*.sh")):
        if room <= 0:
            return
        if ready(t):
            os.rename(t, f"{POOL}/tasks/{os.path.basename(t)}")
            room -= 1
            print(datetime.datetime.now().isoformat(timespec="seconds"), "queued", os.path.basename(t), flush=True)


while glob.glob(f"{HOLD}/*.sh") and not os.path.exists(f"{POOL}/STOP-HIST3-WATCH"):
    try:
        step()
    except Exception as e:  # squeue hiccup: next round
        print("skipped a round:", repr(e), flush=True)
    if "--once" in sys.argv:
        break
    threading.Event().wait(60)
