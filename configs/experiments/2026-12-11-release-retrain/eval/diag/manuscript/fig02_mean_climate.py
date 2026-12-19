#!/usr/bin/env python3
"""Fig. 2 analogue (manuscript make_overview_figures.py mean_climate(), evidence runs/e3smv3-gap/diags_vs_obs.tsv):
observational RMSE ratio emulator / E3SM 0101 of the 1990-2014 annual-mean climatology, e3sm_diags lat_lon ANN global
metrics, same 14 (reference, variable) rows, for rc3 and a3e6-orc3, with the E3SM 0101 side recomputed by the same code.

Old pipeline (O = old campaign, read-only): O/scripts/e3smv3_gap/diags_release.py (+ a2_diags_summary.py) on top of
O/scripts/e3sm_diags/{make_climo,run_diags}.py. This script IMPORTS those two modules read-only (no bytecode written)
and only redirects their module-level paths, so the climatology construction (count-weighted monthly climos,
day-weighted ANN, PRECT/PRECST/TREFHT=Tat2m/FSNTOA=SOLIN-FSUTOA/RESTOM/PSL reduction/ICEFRAC/OCNFRAC derivations,
SOLIN/LANDFRAC/PHIS from the 0101 eam.h0 files), the obs directory (1985-2014 climatologies preferred) and the
filtered package cfg are the old ones. Differences from the old run, by necessity:
  * members: the old 4-member mean of ens-Scft-B4-e3-1990-S-m{1..4}-po (1990-start). In N only m1-m2 of the 1990-start
    -po runs keep raw monthly files (collect.py janitor), so three emulator sets per system are built:
      <SYS>-po2    ens-<SYS>-1990-po-m1,m2 (same design as old, 2 members)
      <SYS>-roll4  roll-<SYS>-m1..4, 1990-2014 of the 1940-start uninterrupted runs (4 members, like old)
      <SYS>-roll8  roll-<SYS>-m1..8
    The ensemble-mean RMSE shrinks with member count (noise averaging), so compare like counts.
  * E3SM-0101: the target of ens-rc3-1990-po-m1 (checked identical to ens-a3e6-orc3-1990-po-m1's target), built and
    scored with the same code in the same e3sm_diags version as the emulator sets (old: E3SM-0101 from an old run's
    target, scored in the old pipeline's run).
  * eam.h0 source: /pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run (the old path under
    /pscratch/sd/m/mahf708/v3.LR.historical_0101.aigo/run no longer holds the eam.h0 files; same case).
  * e3sm_diags: E3SM-Unified "latest" at run time (1.14.0, e3sm_diags 3.3.0 on 2026-12-14; load_latest pointed at
    1.14.0 since 11-22, so the old 12-05 run most likely used the same). Only the lat_lon set, ANN season.
Stages (compute node for climo; run under E3SM-Unified for climo and diags):
    source /global/common/software/e3sm/anaconda_envs/load_latest_e3sm_unified_pm-cpu.sh
    python eval/diag/manuscript/fig02_mean_climate.py climo [nproc]     # eam.h0 climo (300 x 2.5 GB files) + sets
    python eval/diag/manuscript/fig02_mean_climate.py diags [nproc]     # e3sm_diags lat_lon ANN on every set
    python eval/diag/manuscript/fig02_mean_climate.py table             # any python with numpy+matplotlib
Work dir: eval/diag/out/manuscript/e3sm_diags/{cache/eamh0,climo-members,climo,obs,cfg,results}
Writes out/manuscript/fig02_mean_climate.{png,pdf}, fig02_mean_climate.json, fig02_mean_climate.tsv
Another period: MS_WIN=1979-2014 uses only the 1940-start rc3 runs (roll4, roll8) and their own 0101 target, works in
e3sm_diags_1979-2014 and adds _1979-2014 to the output names. The observed climatologies do not change with MS_WIN.
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import style as S  # noqa: E402

import numpy as np  # noqa: E402

WORK = S.OUT / "e3sm_diags"
OLD_DIAGS = S.OLD / "scripts" / "e3sm_diags"
EAMH0 = "/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.h0.{y:04d}-{m:02d}.nc"
E3SM = "E3SM-0101"
E3SM_SRC = ["ens-rc3-1990-po-m1", "ens-a3e6-orc3-1990-po-m1"]
SETS = {}
for _s in S.SYSTEMS:
    SETS[f"{_s}-po2"] = [f"ens-{_s}-1990-po-m{k}" for k in (1, 2)]
    SETS[f"{_s}-roll4"] = [f"roll-{_s}-m{k}" for k in range(1, 5)]
    SETS[f"{_s}-roll8"] = [f"roll-{_s}-m{k}" for k in range(1, 9)]
# rows of the old diags_vs_obs.tsv (a2_diags_summary.KEEP restricted to the rows the old table has)
ROWS = [("HadISST_CL", "SST"), ("GPCP_v3.2", "PRECT"), ("ERA5", "TREFHT"), ("ceres_ebaf_toa_v4.1", "FLUT"),
        ("ceres_ebaf_toa_v4.1", "FSNTOA"), ("ceres_ebaf_toa_v4.1", "RESTOM"), ("ceres_ebaf_surface_v4.1", "FLDS"),
        ("ceres_ebaf_surface_v4.1", "FSNS"), ("ceres_ebaf_surface_v4.1", "FLUS"), ("ERA5", "LHFLX"),
        ("ERA5", "SHFLX"), ("ERA5", "PSL"), ("ERA5", "TS"), ("ERA5", "PRECST")]
EXTRA_ROWS = [("ERA5", "TAUXY")]   # in a2_diags_summary.KEEP but not in the old table (reported if produced)


if os.environ.get("MS_SMOKE"):   # development: one year, E3SM + one 1-member set, into a scratch dir
    WORK = S.Path(os.environ["MS_SMOKE"])
    SETS = {"rc3-po1": ["ens-rc3-1990-po-m1"]}


Y0, Y1, TAG = 1990, 2014, ""
EAM_CACHE = WORK / "cache" / "eamh0"
if os.environ.get("MS_WIN"):
    Y0, Y1 = (int(x) for x in os.environ["MS_WIN"].split("-"))
    TAG = f"_{Y0}-{Y1}"
    WORK = S.OUT / f"e3sm_diags{TAG}"
    WORK.mkdir(exist_ok=True)
    E3SM_SRC = ["roll-rc3-m1", "roll-rc3-m2"]
    SETS = {f"rc3-roll{n}": [f"roll-rc3-m{k}" for k in range(1, n + 1)] for n in (4, 8)}


def old_modules():
    sys.path.insert(0, str(OLD_DIAGS))
    import make_climo as mc  # noqa: E402
    import run_diags as rd  # noqa: E402
    if os.environ.get("MS_SMOKE"):
        mc.Y0 = mc.Y1 = 1990
    elif TAG:
        mc.Y0, mc.Y1 = Y0, Y1
    mc.EAMH0 = EAMH0
    mc.CACHE = str(EAM_CACHE)
    mc.RUNS = str(S.RUNS)
    mc.OUT = str(WORK / "climo")
    rd.BASE = str(WORK)
    rd.CLIMO = str(WORK / "climo")
    rd.OBS = str(WORK / "obs")
    rd.CFG = str(WORK / "cfg")
    rd.RESULTS = str(WORK / "results")
    return mc, rd


# ------------------------------------------------------------------------------------------------ climatologies
def climo(nproc):
    from multiprocessing import Pool
    mc, _ = old_modules()
    a, b = (str(S.RUNS / r) for r in E3SM_SRC)
    assert mc._same_target(a, b), "0101 targets differ"
    eam, lat = mc.eamh0_climo(nproc)
    eam["lat"] = lat
    eam.update(dict(zip(("PHIS", "ak", "bk"), mc.eamh0_static())))
    jobs = [(E3SM, a, "target", eam, True, str(WORK / "climo"))]
    for name, runs in SETS.items():
        for k, r in enumerate(runs, 1):
            assert (S.RUNS / r / "DONE").exists(), r
            jobs.append((f"m{k}", str(S.RUNS / r), "predictions", eam, True, str(WORK / "climo-members" / name)))
    with Pool(max(1, min(8, nproc))) as p:
        for name, g in p.imap_unordered(mc.build_one, jobs):
            print("built", name, {v: round(g[v], 4) for v in ("TREFHT", "PRECT", "RESTOM", "sst", "FLUT", "PSL")
                                  if v in g}, flush=True)
    for name, runs in SETS.items():
        average(name, len(runs))


def average(name, n):
    """Equal-weight member mean of every climo file (verbatim logic of the old diags_release.average)."""
    import xarray as xr
    src = WORK / "climo-members" / name
    dst = WORK / "climo" / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(f"{src}/m1/m1_*_climo.nc")):
        tail = os.path.basename(f)[3:]
        ds = [xr.open_dataset(f"{src}/m{k}/m{k}_{tail}", decode_times=False) for k in range(1, n + 1)]
        out = ds[0].copy(deep=True)
        for v in out.data_vars:
            if "lat" in out[v].dims and np.issubdtype(out[v].dtype, np.floating):
                out[v] = sum(d[v] for d in ds) / len(ds)
        out.attrs["title"] = f"{name}: equal-weight mean of {n} members, {Y0}-{Y1} climatology"
        out.to_netcdf(dst / f"{name}_{tail}")
        for d in ds:
            d.close()
    print("averaged", name, len(os.listdir(dst)), "files", flush=True)


# ------------------------------------------------------------------------------------------------ e3sm_diags
def make_cfg(rd):
    """The old filtered model_vs_obs cfg (run_diags.write_cfgs), restricted to the lat_lon blocks of ROWS(+EXTRA),
    global region, ANN season. One block per (ref, variable)."""
    paths = rd.write_cfgs()
    want = set(ROWS + EXTRA_ROWS)
    seen, keep = set(), []
    for d, raw in rd._blocks(paths["model_vs_obs"]):
        v = d.get("variables") or []
        key = (d.get("ref_name"), v[0] if len(v) == 1 else None)
        if d.get("sets") != ["lat_lon"] or key not in want or key in seen:
            continue
        if d.get("regions") and "global" not in d["regions"]:
            continue
        raw = re.sub(r"^regions\s*=.*$", 'regions = ["global"]', raw, flags=re.M)
        raw = re.sub(r"^seasons\s*=.*$", 'seasons = ["ANN"]', raw, flags=re.M)
        seen.add(key)
        keep.append(raw)
    missing = want - seen
    p = WORK / "cfg" / "ms_lat_lon_ann.cfg"
    p.write_text("".join(f"[#]\n{b}\n\n" for b in keep))
    print("cfg blocks", len(keep), "missing", sorted(missing), flush=True)
    return str(p)


def diags_one(name, cfg, nproc):
    """run_diags.run_one, restricted to lat_lon / ANN (in a fresh process)."""
    _, rd = old_modules()
    sys.argv = [sys.argv[0], "-d", cfg]
    from e3sm_diags.parameter.core_parameter import CoreParameter
    from e3sm_diags.run import runner
    p = CoreParameter()
    p.run_type = "model_vs_obs"
    p.test_data_path = f"{rd.CLIMO}/{name}"
    p.test_name = name
    p.short_test_name = name
    p.reference_data_path = rd.OBS
    p.results_dir = f"{rd.RESULTS}/{name}-vs-obs"
    p.multiprocessing = True
    p.num_workers = nproc
    p.seasons = ["ANN"]
    rd._patch_taylor()
    runner.sets_to_run = ["lat_lon"]
    runner.run_diags([p])


def diags(nproc):
    _, rd = old_modules()
    rd.build_obs_dir()
    cfg = make_cfg(rd)
    names = [E3SM] + list(SETS)
    for n in names:
        assert glob.glob(str(WORK / "climo" / n / f"{n}_ANN_*_climo.nc")), f"no climo for {n}"
    per = max(4, nproc // 4)

    def go(n):
        log = WORK / "results" / f"{n}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as f:
            r = subprocess.run([sys.executable, "-u", __file__, "diags-one", n, cfg, str(per)], stdout=f,
                               stderr=subprocess.STDOUT)
        return n, r.returncode
    with ThreadPoolExecutor(4) as ex:
        for n, rc in ex.map(go, names):
            print("diags", n, "rc", rc, flush=True)


# ------------------------------------------------------------------------------------------------ table/figure
def metrics(name):
    out = {}
    for f in glob.glob(str(WORK / "results" / f"{name}-vs-obs" / "lat_lon" / "**" / "*-ANN-global.json"),
                       recursive=True):
        j = json.load(open(f))
        key = os.path.basename(f)[:-len("-ANN-global.json")]
        out[key] = {"mean": j["test_regrid"]["mean"], "obs_mean": j["ref_regrid"]["mean"], "rmse": j["misc"]["rmse"],
                    "corr": j["misc"].get("corr")}
    return out


def table():
    old = {(r["reference"], r["variable"]): r for r in
           csv.DictReader(open(S.EV / "runs/e3smv3-gap/diags_vs_obs.tsv"), delimiter="\t")}
    e = metrics(E3SM)
    M = {n: metrics(n) for n in SETS}
    if not e:
        sys.exit(f"no e3sm_diags results under {WORK}/results: run the climo and diags stages first "
                 "(pool task 56-ms-e3smdiags.sh)")
    res = {"E3SM_0101": {}, "sets": {n: {} for n in SETS}, "old": {}, "notes": __doc__.split("Stages")[0].strip()}
    rows = []
    for ref, var in ROWS + EXTRA_ROWS:
        k = f"{ref}-{var}"
        if k not in e:
            print("missing E3SM metric", k)
            continue
        o = old.get((ref, var))
        res["E3SM_0101"][k] = e[k]
        if o:
            res["old"][k] = {"obs_mean": float(o["obs mean"]), "E3SM_mean": float(o["E3SM 0101 mean"]),
                             "E3SM_rmse": float(o["E3SM RMSE"]), "emu_rmse": float(o["SamudrACE RMSE"]),
                             "ratio": float(o["RMSE ratio"])}
        row = {"ref": ref, "var": var, "obs_mean": e[k]["obs_mean"], "E3SM_mean": e[k]["mean"], "E3SM_rmse": e[k]["rmse"],
               "old_ratio": res["old"].get(k, {}).get("ratio"), "old_E3SM_rmse": res["old"].get(k, {}).get("E3SM_rmse")}
        for n in SETS:
            if k in M[n]:
                res["sets"][n][k] = dict(M[n][k], ratio=M[n][k]["rmse"] / e[k]["rmse"])
                row[f"{n}_rmse"] = M[n][k]["rmse"]
                row[f"{n}_ratio"] = M[n][k]["rmse"] / e[k]["rmse"]
        rows.append(row)
    for n in SETS:
        main = {f"{a}-{b}" for a, b in ROWS}
        r = [v["ratio"] for k, v in res["sets"][n].items() if k in main]
        res["sets"][n]["_summary"] = {"n": len(r), "median_ratio": float(np.median(r)) if r else None,
                                      "min": float(min(r)) if r else None, "max": float(max(r)) if r else None}
    S.dump(res, f"fig02_mean_climate{TAG}.json")
    cols = ["ref", "var", "obs_mean", "E3SM_mean", "old_E3SM_rmse", "E3SM_rmse", "old_ratio"] + \
        [f"{n}_{x}" for n in SETS for x in ("rmse", "ratio")]
    with open(S.OUT / f"fig02_mean_climate{TAG}.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c)) if isinstance(r.get(c), str) else
                              ("" if r.get(c) is None else f"{r[c]:.3f}") for c in cols) + "\n")
    figure(rows)
    for n in SETS:
        print(n, res["sets"][n]["_summary"])


def figure(rows):
    from style import plt, BLUE, GREY
    labels = {"SST": "Sea-surface temperature", "PRECT": "Precipitation",
              "TREFHT": "2-m air temperature", "FLUT": "Outgoing longwave",
              "FSNTOA": "Absorbed shortwave", "RESTOM": "Net TOA radiation",
              "FLDS": "Surface downwelling longwave", "FSNS": "Net surface shortwave",
              "FLUS": "Surface upwelling longwave", "LHFLX": "Latent heat flux",
              "SHFLX": "Sensible heat flux", "PSL": "Sea-level pressure proxy",
              "TS": "Surface temperature", "PRECST": "Frozen precipitation", "TAUXY": "Surface stress"}
    rows = [r for r in rows if (r["ref"], r["var"]) in set(ROWS)]
    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    y = np.arange(len(rows))
    ax.axvline(1, color=GREY, lw=1)
    old = np.array([r["old_ratio"] if r["old_ratio"] is not None else np.nan for r in rows])
    ax.scatter(old, y - .2, color=BLUE, s=30, marker="o", facecolor="none", zorder=3,
               label="Earlier emulator, 4 runs (manuscript)")
    for s, dy in zip(S.SYSTEMS, (0.0, .2)):
        v = np.array([r.get(f"{s}-roll4_ratio", np.nan) for r in rows])
        v2 = np.array([r.get(f"{s}-po2_ratio", np.nan) for r in rows])
        ax.hlines(y + dy, 1, v, color=S.SYSCOL[s], lw=2)
        ax.scatter(v, y + dy, color=S.SYSCOL[s], s=35, zorder=3, label=f"{S.LABEL[s]}, roll m1-4")
        ax.scatter(v2, y + dy, color=S.SYSCOL[s], s=30, marker="x", zorder=3, label=f"{S.LABEL[s]}, 1990-start m1-2")
    ax.set(yticks=y, yticklabels=[labels[r["var"]] for r in rows],
           xlabel="Observational RMSE: emulator / E3SM 0101 (" + f"{Y0}–{Y1})")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.18)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, fontsize=10, ncol=2)
    fig.tight_layout()
    S.save(fig, f"fig02_mean_climate{TAG}")


if __name__ == "__main__":
    import multiprocessing
    # Python >= 3.14 defaults to forkserver: the old modules' redirected globals must reach the workers -> fork
    multiprocessing.set_start_method("fork", force=True)
    step = sys.argv[1] if len(sys.argv) > 1 else "table"
    if step == "climo":
        climo(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    elif step == "diags":
        diags(int(sys.argv[2]) if len(sys.argv) > 2 else 64)
    elif step == "diags-one":
        diags_one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif step == "table":
        table()
    else:
        sys.exit(__doc__)
