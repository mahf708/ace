"""Mini-S2D: a cheap, low-footprint per-epoch S2D tracker (EVAL-PLAN amendment 2026-12-12 21:30). Writes the configs
(fme.coupled.inference) of one SYSTEM and, with --task, its pool task (to eval/pending-tasks/ for review).

    python -I eval/s2d/make_mini.py --make-ic                 # once: the 3-member ICs (eval/restore/old-runs/s2d/ic/A3)
    python -I eval/s2d/make_mini.py SYSTEM[,SYSTEM...] [--task PRIO [--task-name NAME]] [--nodes N] [--allow-dirty]
    python -I eval/s2d/make_mini.py rc3 --task 59               # -> mini/configs/rc3/*.yaml + pending-tasks/59-mini-s2d-rc3.sh
    E=3; python -I eval/s2d/make_mini.py a1e$E-orc3,a2e$E-orc3,a3e$E-orc3,a4e$E-orc3,a5e$E-orc3 --task 59 \
        --task-name mini-s2d-e$E                                # per atm epoch: 60 configs, 8 nodes x 2 rounds
    python -I eval/s2d/score_mini.py SYSTEM                    # score, reduce to eval/s2d/mini/<SYSTEM>/nino34.nc, delete raw

SYSTEM: eval/common.py naming (rc3, a<s>e<E>-orc3, arc3-o<s>e<E>, ...). Design (fixed 12-12, do not change without a
new reference set, every system is compared with rc3 on the same subset):
  starts   12 May starts, every 3 years 1982-2015 (STARTS): inside the full set's scored May window (HadISST ends
           2017-12, so the full set scores May 1980-2015) and spanning it; includes 1982, 1997 and 2015 El Ninos and
           1988 La Nina.
  members  the first 3 samples (0, 1, 2) of the variant-A IC of the start (E3SM FOSIRL members 0-2), as 3-sample IC
           copies in eval/restore/old-runs/s2d/ic/A3/<YYYYMM>/ (fme's coupled start_indices needs a sample coordinate,
           which the A ICs lack). 548 MB once for all systems (zlib level 1).
  months   12: 74 coupled 5-day steps (make_s2d.py --months 12), leads 1-12 complete.
  outputs  ocean monthly-mean `sst` only; no atmosphere files (both atmosphere writers off), no global-mean series.
           fme always writes {ocean,atmosphere}/initial_condition.nc and restart.nc and the
           aggregator diagnostics (231 MB per start measured): the task's janitor deletes them once a run has DONE, so a start keeps
           ~10 MB; score_mini.py then reduces the set to one indices file and deletes the run dirs.
Everything else (checkpoints, inference settings, forcing, seed 101, n_ensemble_per_ic 1) = make_s2d.s2d_config.
Note: with 3 members the noise draws differ from the full set's first 3 members (batch of 3 vs 10), so the mini
members are statistically, not bitwise, the full set's members 0-2.
Output: <configs-dir>/<SYSTEM>/<YYYYMM>.yaml (default eval/s2d/mini/configs), runs <runs-dir>/<SYSTEM>/<YYYYMM>
(default eval/s2d/mini/runs, gitignored).
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402
import make_s2d as S  # noqa: E402

MINI = f"{HERE}/mini"
CONFIGS = f"{MINI}/configs"
RUNS = f"{MINI}/runs"
IC3 = f"{S.IC}/A3"
STARTS = [f"{y}05" for y in range(1982, 2016, 3)]  # 1982, 1985, ..., 2015 (12)
N_MEMBERS = 3
MONTHS = 12
N_STEPS = 74  # = make_s2d.py --months 12: ceil(12 * 365 / 12 / 5) + 1
# files fme writes that the score does not need (deleted by the task's janitor once the run has DONE)
JUNK = ["ocean/initial_condition.nc", "ocean/restart.nc", "atmosphere/initial_condition.nc", "atmosphere/restart.nc",
        "ocean/*_diagnostics.nc", "atmosphere/*_diagnostics.nc", "ocean/monthly_mean_target.nc",
        "atmosphere/monthly_mean_target.nc"]
assert len(STARTS) == 12


def make_ic(force=False):
    """3-sample copies of the A ICs (samples 0..2), zlib-compressed, values and encodings otherwise unchanged."""
    import numpy as np
    import xarray as xr
    for ym in STARTS:
        d = f"{IC3}/{ym}"
        os.makedirs(d, exist_ok=True)
        for comp in ("ocean", "atmosphere"):
            out = f"{d}/{comp}_ic.nc"
            if os.path.exists(out) and not force:
                continue
            src = S.remap(f"{S.ic_dir('A', ym)}/{comp}_ic.nc")
            with xr.open_dataset(src, decode_timedelta=False) as ds:
                sub = ds.isel(sample=slice(0, N_MEMBERS)).load()
            enc = {v: {"zlib": True, "complevel": 1} for v in sub.data_vars
                   if sub[v].dtype.kind == "f" and sub[v].ndim >= 2}
            sub.attrs["mini_s2d"] = f"samples 0..{N_MEMBERS - 1} of {src} (eval/s2d/make_mini.py)"
            sub.to_netcdf(out + ".tmp", encoding=enc, format="NETCDF4")
            with xr.open_dataset(out + ".tmp", decode_timedelta=False) as chk, \
                    xr.open_dataset(src, decode_timedelta=False) as ds:
                for v in sub.data_vars:
                    a, b = chk[v].values, ds[v].isel(sample=slice(0, N_MEMBERS)).values
                    assert a.shape == b.shape and (a.dtype.kind not in "fc" or np.array_equal(a, b, equal_nan=True)), v
                assert (chk.time.values == ds.time.values[:N_MEMBERS]).all()
            os.replace(out + ".tmp", out)
        print(ym, {c: f"{os.path.getsize(f'{d}/{c}_ic.nc') / 1e6:.0f} MB" for c in ("ocean", "atmosphere")}, flush=True)


def mini_config(system: dict, ym: str) -> dict:
    cfg = S.s2d_config(system, "A", ym, N_STEPS)
    for comp in ("ocean", "atmosphere"):
        p = f"{IC3}/{ym}/{comp}_ic.nc"
        if not os.path.isfile(p):
            sys.exit(f"no {p}: run make_mini.py --make-ic first")
        cfg["initial_condition"][comp]["path"] = p
    cfg["data_writer"] = {"atmosphere": {"save_prediction_files": False, "save_monthly_files": False},
                          "ocean": {"save_prediction_files": False, "save_monthly_files": True, "names": ["sst"]}}
    cfg["aggregator"] = {"log_global_mean_time_series": False}
    return cfg


JANITOR = r'''# mini-S2D janitor (eval/s2d/make_mini.py): delete what fme writes but the score does not need, once a run is DONE
janitor() {
  while :; do
    while read -r cfg; do
      run=$(awk -F': ' '/^experiment_dir:/ {print $2; exit}' "$cfg")
      case "$run" in */s2d/mini/runs/*) ;; *) continue ;; esac
      [ -e "$run/DONE" ] && [ ! -e "$run/CLEANED" ] || continue
      du -sb "$run" | cut -f1 > "$run/BYTES_BEFORE_CLEAN"
      (cd "$run" && rm -f JUNK_FILES) && date -Is > "$run/CLEANED"
    done < "$LIST"
    [ -e "$E/logs/tasks/$NAME.janitor-stop" ] && break
    sleep 20
  done
}
rm -f "$E/logs/tasks/$NAME.janitor-stop"
janitor &
JPID=$!
'''
JANITOR_STOP = r'''touch "$E/logs/tasks/$NAME.janitor-stop"; wait $JPID; rm -f "$E/logs/tasks/$NAME.janitor-stop"
'''


def write_task(prio, name, cfgs, nodes=None, allow_dirty=False, out_dir=None):
    """make_task.py's task + the janitor around its srun."""
    sys.path.insert(0, C.EVAL)
    import make_task
    argv = [prio, name, *cfgs] + (["--nodes", str(nodes)] if nodes else []) \
        + (["--allow-dirty"] if allow_dirty else []) + (["--out-dir", out_dir] if out_dir else [])
    task = make_task.main(argv)
    body = open(task).read()
    jan = JANITOR.replace("JUNK_FILES", " ".join(JUNK))
    body, n1 = re.subn(r"(?m)^(srun -J )", lambda m: jan + m[1], body, count=1)
    body, n2 = re.subn(r"(?m)^(rc=\$\?\n)", lambda m: m[1] + JANITOR_STOP, body, count=1)
    assert n1 == n2 == 1, "make_task.py body changed: update make_mini.write_task"
    body = body.replace("by eval/make_task.py:", "by eval/s2d/make_mini.py (eval/make_task.py + janitor):", 1)
    with open(task + ".tmp", "w") as f:
        f.write(body)
    os.chmod(task + ".tmp", 0o755)
    os.replace(task + ".tmp", task)
    return task


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("systems", nargs="?", help="SYSTEM or a comma list (one task for all)")
    ap.add_argument("--make-ic", action="store_true")
    ap.add_argument("--task", default=None, metavar="PRIO", help="also write eval/pending-tasks/PRIO-NAME.sh")
    ap.add_argument("--task-name", default=None, help="task name (default mini-s2d-SYSTEM; required for a list)")
    ap.add_argument("--nodes", type=int, default=None, help="task nodes (default ceil(configs / 4), max 8)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--task-dir", default=None, help="task output dir (default eval/pending-tasks)")
    ap.add_argument("--configs-dir", default=CONFIGS)
    ap.add_argument("--runs-dir", default=RUNS)
    a = ap.parse_args(argv)
    if a.make_ic:
        make_ic()
        if not a.systems:
            return
    if not a.systems:
        ap.error("SYSTEM required")
    names = a.systems.split(",")
    if a.task and len(names) > 1 and not a.task_name:
        ap.error("--task-name required for a list of systems")
    cfgs = []
    for name in names:
        system = C.parse_system(name)
        cdir, rdir = os.path.abspath(f"{a.configs_dir}/{name}"), os.path.abspath(f"{a.runs_dir}/{name}")
        if "/s2d/mini/runs/" not in rdir + "/":
            sys.exit("runs dir must be under .../s2d/mini/runs (the janitor and score_mini.py delete only there)")
        hdr = f"s2d/make_mini.py {name}: mini-S2D (12 May starts, 3 members, 12 months, ocean monthly sst only)"
        cfgs += [C.write_config(ym, mini_config(system, ym), hdr, configs_dir=cdir, runs_dir=rdir) for ym in STARTS]
        print(f"{cdir}: {len(STARTS)} configs ({N_STEPS} coupled steps, {N_MEMBERS} members), runs in {rdir}")
    if a.task:
        write_task(a.task, a.task_name or f"mini-s2d-{names[0]}", cfgs, a.nodes, a.allow_dirty, a.task_dir)
    return cfgs


if __name__ == "__main__":
    main()
