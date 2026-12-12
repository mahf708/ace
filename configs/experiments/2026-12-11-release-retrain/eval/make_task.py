"""Wrap eval configs into ONE pool task script (N/pool format), written to eval/pending-tasks/ for review.

    python -I eval/make_task.py <prio> <task name> CONFIG.yaml [...] [--nodes N] [--no-backfill] [--allow-dirty]
    python -I eval/make_task.py 30 rc3-ens configs/ens-rc3-*.yaml --nodes 7
Queue after review:  mv eval/pending-tasks/<prio>-<name>.sh pool/tasks/

The task runs each config on one GPU (4 per node, eval/node-eval.sh), in list order, skipping configs whose run
has a DONE marker, so it is idempotent: re-running it (pool walltime, re-queue) only runs what is unfinished.
Nodes default to ceil(#configs / 4), capped at 8 (more configs than GPUs simply queue behind each other).
Code is frozen as in tools/make_task.sh: the task records the current commit; its first start writes
`git archive <commit> fme` + tools/env.sh to eval/code/<commit>/ (shared by every task of that commit), and every
run uses that copy. The eval code and the configs must be committed (checked; --allow-dirty skips the check).
Cost guide (old campaign, 4 per node): a coupled member ~0.077 GPU-h per simulated year (40 yr ~3.1 h on one GPU).
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402


def git(*a) -> str:
    return subprocess.run(["git", "-C", C.REPO, *a], check=True, capture_output=True, text=True).stdout.strip()


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prio")
    ap.add_argument("name")
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--nodes", type=int, default=None)
    ap.add_argument("--gpus-per-node", type=int, default=4)
    ap.add_argument("--no-backfill", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out-dir", default=C.TASKS)
    a = ap.parse_args(argv)
    cfgs = [os.path.realpath(p) for p in a.configs]
    for p in cfgs:
        if not os.path.exists(p):
            sys.exit(f"no config {p}")
    commit = git("rev-parse", "HEAD")
    if not a.allow_dirty:
        rel = [os.path.relpath(p, C.REPO) for p in cfgs] + [os.path.relpath(C.EVAL, C.REPO) + "/" + f
                                                             for f in ("node-eval.sh", "common.py")]
        dirty = subprocess.run(["git", "-C", C.REPO, "diff", "--quiet", "HEAD", "--", *rel]).returncode
        untracked = git("ls-files", "--others", "--", *rel)
        if dirty or untracked:
            sys.exit("commit the configs and eval/ first (or pass --allow-dirty)")
    nodes = a.nodes or min(8, math.ceil(len(cfgs) / a.gpus_per_node))
    os.makedirs(a.out_dir, exist_ok=True)
    task = f"{a.out_dir}/{a.prio}-{a.name}.sh"
    if os.path.exists(task):
        sys.exit(f"exists: {task}")
    tools = f"{C.EXP}/tools"
    lst = "\n".join(cfgs)
    body = f"""#!/bin/bash
#POOL nodes={nodes}
{'' if a.no_backfill else '#POOL backfill=yes'}
# GENERATED {datetime.now().isoformat(timespec='seconds')} by eval/make_task.py: {len(cfgs)} eval config(s) on {nodes} node(s),
# one per GPU, code {commit}. Idempotent: configs whose run has DONE are skipped (eval/README.md).
set -u
E={C.EVAL}; REPO={C.REPO}; COMMIT={commit}; NAME={a.prio}-{a.name}
CODE=$E/code/$COMMIT
mkdir -p "$E/code" "$E/logs/tasks"
(
  flock 9
  if [ ! -f "$CODE/COMMIT" ]; then
    rm -rf "$CODE"; mkdir -p "$CODE/src"
    git -C "$REPO" archive "$COMMIT" fme | tar -x -C "$CODE/src" && cp {tools}/env.sh "$CODE/env.sh" \\
      && cp "$E/node-eval.sh" "$CODE/node-eval.sh" && echo "$COMMIT" > "$CODE/COMMIT"
  fi
) 9> "$E/code/.lock"
[ -f "$CODE/COMMIT" ] || {{ echo "code freeze failed"; exit 1; }}
LIST=$E/logs/tasks/$NAME.list
cat > "$LIST" <<'LIST_EOF'
{lst}
LIST_EOF
# claims left by a pool job that is gone (walltime, node failure) would block their configs forever
while read -r cfg; do
  run=$(awk -F': ' '/^experiment_dir:/ {{print $2; exit}}' "$cfg")
  [ -f "$run/.claim/owner" ] || continue
  owner=$(sed -n 's/^job=\\([0-9]*\\).*/\\1/p' "$run/.claim/owner")
  if [ -z "$owner" ] || [ -z "$(squeue -h -j "$owner" 2>/dev/null)" ] || [ "$owner" = "${{POOL_JOBID:-}}" ]; then
    rm -rf "$run/.claim"
  fi
done < "$LIST"
echo "task $NAME $(date -Is) pool=${{POOL_JOBID:-}} nodes=${{POOL_NODES:-}} commit=$COMMIT" >> "$E/logs/tasks/$NAME.starts"
srun -J "$NAME" -N "$POOL_NNODES" -w "$POOL_NODES" --ntasks-per-node=1 --gpus-per-node={a.gpus_per_node} --cpus-per-task=128 \\
     bash "$CODE/node-eval.sh" "$CODE" "$LIST" {a.gpus_per_node}
rc=$?
left=0
while read -r cfg; do
  run=$(awk -F': ' '/^experiment_dir:/ {{print $2; exit}}' "$cfg"); [ -e "$run/DONE" ] || left=$((left + 1))
done < "$LIST"
echo "end rc=$rc unfinished=$left $(date -Is)" >> "$E/logs/tasks/$NAME.starts"
[ "$left" = 0 ] || exit 1
exit $rc
"""
    fd, tmp = tempfile.mkstemp(dir=a.out_dir, prefix=".task.")
    with os.fdopen(fd, "w") as f:
        f.write(body)
    os.chmod(tmp, 0o755)
    os.rename(tmp, task)
    print(f"wrote {task} ({len(cfgs)} configs, {nodes} nodes, commit {commit[:9]})")
    return task


if __name__ == "__main__":
    main()
