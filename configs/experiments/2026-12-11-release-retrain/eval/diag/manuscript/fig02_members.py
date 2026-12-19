#!/usr/bin/env python3
"""Figure 2 against six E3SMv3 simulations: the same e3sm_diags scoring as fig02_mean_climate.py (1979-2014, 14 rows), for every E3SMv3 simulation,
their mean climatology (E3SM-mean6), each of the eight rc3 runs, and the rc3 mean climatology of the first six runs
(rc3-mean6, m1-m6: the same number as for E3SMv3; used in the figure) and of all eight (rc3-roll8, sensitivity only).
Stages: climo (one node) | mean6 (rc3-mean6 only) | diags (one srun task per node) | one NAME CFG NPROC | table -> fig02_members_1979-2014.json. See tools/fig02_members.sbatch."""
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

os.environ["MS_WIN"] = "1979-2014"
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import fig02_mean_climate as F  # noqa: E402

OLDW = F.WORK
F.WORK = F.S.OUT / "e3sm_diags_members"
MON = str(F.S.EVAL / "diag" / "cache" / "e3sm-monthly")
MEM = ("0101", "0201", "0051c", "0151c", "0251c", "0301c")
NAMES = [f"E3SM-{m}" for m in MEM] + ["E3SM-mean6", "rc3-mean6", "rc3-roll8"] + [f"rc3-m{k}" for k in range(1, 9)]


def climo():
    mc, rd = F.old_modules()
    eam, lat = mc.eamh0_climo(32)
    eam["lat"] = lat
    eam.update(dict(zip(("PHIS", "ak", "bk"), mc.eamh0_static())))
    jobs = [(f"E3SM-{m}", f"{MON}/{m}", "target", eam, True, str(F.WORK / "climo")) for m in MEM]
    jobs += [(f"m{k}", f"{MON}/{m}", "target", eam, True, str(F.WORK / "climo-members" / "E3SM-mean6")) for k, m in enumerate(MEM, 1)]
    with Pool(6) as p:
        for n, g in p.imap_unordered(mc.build_one, jobs):
            print(n, {v: round(g[v], 4) for v in ("TREFHT", "PRECT", "RESTOM", "sst", "FLUT", "PSL")}, flush=True)
    F.average("E3SM-mean6", 6)
    for n, src, old in [("rc3-roll8", OLDW / "climo" / "rc3-roll8", "rc3-roll8")] + [(f"rc3-m{k}", OLDW / "climo-members" / "rc3-roll8" / f"m{k}", f"m{k}") for k in range(1, 9)]:
        d = F.WORK / "climo" / n
        d.mkdir(parents=True, exist_ok=True)
        fs = glob.glob(f"{src}/{old}_*_climo.nc")
        assert len(fs) == 17, (n, len(fs))
        for f in fs:
            t = d / os.path.basename(f).replace(old + "_", n + "_", 1)
            if not t.exists():
                t.symlink_to(f)
    mean6()
    rd.build_obs_dir()
    print(F.make_cfg(rd))


def mean6():
    d = F.WORK / "climo-members" / "rc3-mean6"
    d.mkdir(parents=True, exist_ok=True)
    for k in range(1, 7):
        if not (d / f"m{k}").exists():
            (d / f"m{k}").symlink_to(OLDW / "climo-members" / "rc3-roll8" / f"m{k}")
    F.average("rc3-mean6", 6)


def diags():
    i, n = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])

    def go(x):
        log = F.WORK / "results" / f"{x}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as f:
            return x, subprocess.run([sys.executable, "-u", __file__, "one", x, str(F.WORK / "cfg" / "ms_lat_lon_ann.cfg"), "20"], stdout=f, stderr=subprocess.STDOUT).returncode
    with ThreadPoolExecutor(6) as ex:
        for x, rc in ex.map(go, NAMES[i::n]):
            print("diags", x, "rc", rc, flush=True)


def table():
    out = {"definition": __doc__, "rows": {}}
    M = {n: F.metrics(n) for n in NAMES}
    old = json.load(open(F.S.OUT / "fig02_mean_climate_1979-2014.json"))
    for ref, var in F.ROWS:
        k = f"{ref}-{var}"
        r = {n: M[n][k]["rmse"] for n in NAMES}
        e, b = [r[f"E3SM-{m}"] for m in MEM], r["E3SM-mean6"]
        out["rows"][var] = {"ref": ref, "rmse": r, "ratio_mean_climatologies": r["rc3-mean6"] / b, "ratio_rc3_runs": [r[f"rc3-m{j}"] / b for j in range(1, 7)], "ratio_mean8": r["rc3-roll8"] / b,
                            "ratio_E3SM_runs": [x / b for x in e], "ratio_mean_single_runs": sum(r[f"rc3-m{j}"] for j in range(1, 7)) / sum(e),
                            "check_0101_rmse_minus_published": r["E3SM-0101"] - old["E3SM_0101"][k]["rmse"], "ratio_to_0101": r["rc3-mean6"] / r["E3SM-0101"]}
        q = out["rows"][var]
        print(f"{var:7s} mean/mean {q['ratio_mean_climatologies']:.3f} mean8 {q['ratio_mean8']:.3f} single/single {q['ratio_mean_single_runs']:.3f} vs0101 {q['ratio_to_0101']:.3f} rc3 {min(q['ratio_rc3_runs']):.3f}-{max(q['ratio_rc3_runs']):.3f}"
              f" E3SM {min(q['ratio_E3SM_runs']):.3f}-{max(q['ratio_E3SM_runs']):.3f} rmse6 {b:.3f} check {q['check_0101_rmse_minus_published']:+.4f}")
    json.dump(out, open(F.S.OUT / "fig02_members_1979-2014.json", "w"), indent=1)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("fork", force=True)  # as fig02_mean_climate.py: redirected globals must reach the workers
    if sys.argv[1] == "one":
        F.diags_one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        {"climo": climo, "mean6": mean6, "diags": diags, "table": table}[sys.argv[1]]()
