#!/usr/bin/env python3
"""rc3 suite: MJO and baroclinic annular mode in the 20-year daily free runs (suite-mjofree-rc3-m1..4, 1990-2009), EXPLORATORY.

December's W9 method, with its own functions (scripts/deep_w9/w9_mjo.py): the same observed RMM EOFs, 1990-2009, emulator layers U_6 and U_3.
Compared with the stored December results for the same weights without the sea-ice limiter (fr_m1..4), three E3SM runs (tapes 0101, 0201, 0301)
and observations. BSISO is left out: its observed EOF pair was not stored.
Known answer, checked before scoring: the Nov-Apr RMM variance recomputed from each stored December RMM series equals the stored value, and, where
December's daily file still exists (--old FILE), the whole calculation is repeated from it.
  python -I eval/suite_mjo.py [--old NAME=FILE ...] [--out eval/results/suite-mjo]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W9 = "/global/cfs/cdirs/m5451/mahf708/hist-v2026.10/runs/deep/w9-s2s/work"
sys.path.insert(0, "/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/scripts/deep_w9")
import w9_mjo as W  # noqa: E402

L = W.L
CUM = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
E3SM, OLD = ("tape_0101", "tape_0201", "tape_0301"), ("fr_m1", "fr_m2", "fr_m3", "fr_m4")
KEYS = ("rmm_var_novapr", "frac_days_amp_ge1", "ew_ratio_olr", "ew_ratio_u850", "phase_speed_ms", "bam_period_days", "bam_eof1_varfrac")
NAMES = ("RMM variance, Nov-Apr", "days with RMM amplitude >= 1", "east/west power ratio, OLR", "east/west power ratio, U850",
         "eastward speed (m/s)", "BAM period (days)", "BAM EOF1 variance fraction")


def reduce_file(path):
    """The fields of w9_prep.emu_file, read a year at a time."""
    parts = []
    with nc.Dataset(path) as d:
        lat, lon = (np.asarray(d[k][:], float) for k in ("lat", "lon"))
        day = np.floor(np.asarray(d["valid_time"][0], float) / 86400e6 + 1e-6).astype(int)
        m40, m20 = (lat >= -20) & (lat <= 40), (lat >= -20) & (lat <= 20)
        for i in range(0, len(day), 365):
            g = {k: np.asarray(d[k][0, i:i + 365], np.float32) for k in ("FLUT", "U_6", "U_3", "U_4", "V_3", "V_4")}
            parts.append({"trop_olr": g["FLUT"][:, m40], "trop_u850": g["U_6"][:, m40], "trop_u200": g["U_3"][:, m20],
                          "eke": L.zonal_eke(L.layer_wind_300(g["U_3"], g["U_4"]), L.layer_wind_300(g["V_3"], g["V_4"])).astype(np.float32)})
    if not (np.diff(day) == 1).all():
        raise SystemExit(f"{path}: days not contiguous")
    doy = day % 365
    mon = np.searchsorted(CUM, doy, side="right")
    r = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    r["ymd"] = np.stack([1970 + day // 365, mon, doy - CUM[mon - 1] + 1], 1)
    keep = r["ymd"][:, 0] <= 2009
    r = {k: v[keep] for k, v in r.items()}
    if not all(np.isfinite(r[k]).all() for k in r):
        raise SystemExit(f"{path}: non-finite values")
    return {**r, "lat": lat, "lon": lon}


def score(job):
    name, path = job
    D = reduce_file(path)
    with np.load(f"{W9}/rmm_eofs.npz", allow_pickle=False) as z:
        E = {k: z[k] for k in z.files}
    r = L.rmm_project(W.continuous_rmm_fields(D)[0], E)
    m = W.years_mask(D["ymd"], 1990, 2009)
    bam = W.bam(D)[1]
    return name, {"rmm_var_novapr": W.rmm_var_novapr(r[m, 0], r[m, 1], D["ymd"][m]),
                  "frac_days_amp_ge1": float(np.nanmean(np.hypot(r[m, 0], r[m, 1]) >= 1)),
                  "ew_ratio_olr": W.wk_ratio(D, "trop_olr")[0], "ew_ratio_u850": W.wk_ratio(D, "trop_u850")[0],
                  "phase_speed_ms": W.propagation(D)[0], "bam_period_days": float(bam["period_days"]),
                  "bam_eof1_varfrac": bam["eof1_varfrac"], "days": int(m.sum())}


def flat(o):
    return {**{k: o[k] for k in KEYS[:5]}, "bam_period_days": o["bam"]["period_days"], "bam_eof1_varfrac": o["bam"]["eof1_varfrac"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", nargs="*", default=[])
    ap.add_argument("--runs-dir", default=f"{HERE}/runs")
    ap.add_argument("--out", default=f"{HERE}/results/suite-mjo")
    a = ap.parse_args()
    with open(f"{W9}/mjo.json") as fh:
        st = {k: flat(v) for k, v in json.load(fh)["free"].items()}
    for n in OLD + E3SM:
        with np.load(f"{W9}/rmm_{n}.npz") as z:
            r, y = z["rmm"], z["ymd"]
        m = W.years_mask(y, 1990, 2009)
        v = W.rmm_var_novapr(r[m, 0], r[m, 1], y[m])
        if abs(v - st[n]["rmm_var_novapr"]) > 1e-6:
            raise SystemExit(f"known answer failed: {n} RMM variance {v} against stored {st[n]['rmm_var_novapr']}")
    print("known answer, stored RMM series: PASS", flush=True)
    runs = [(f"m{i}", f"{a.runs_dir}/suite-mjofree-rc3-m{i}") for i in (1, 2, 3, 4)]
    miss = [d for _, d in runs if not os.path.exists(f"{d}/DONE")]
    if miss:
        raise SystemExit(f"not finished: {miss}")
    old = [tuple(x.split("=", 1)) for x in a.old]
    with Pool(len(runs) + len(old)) as p:
        got = dict(p.map(score, old + [(n, f"{d}/atmosphere/daily.nc") for n, d in runs], chunksize=1))
    for n, _ in old:
        bad = {k: (got[n][k], st[n][k]) for k in KEYS if abs(got[n][k] - st[n][k]) > 1e-3 * max(1, abs(st[n][k]))}
        print(f"known answer, full calculation {n}:", f"FAIL {bad}" if bad else "PASS", flush=True)
        if bad:
            raise SystemExit(1)
    new = {n: got[n] for n, _ in runs}
    fmt = lambda x: f"{np.mean(x):.2f} [{min(x):.2f}, {max(x):.2f}]"  # noqa: E731
    T = ["# MJO and baroclinic annular mode, rc3 free runs 1990-2009", "", "eval/suite_mjo.py; mean [range] over runs. No-limiter column: December, same weights.",
         "Full calculation repeated from December's daily file: " + (", ".join(n for n, _ in old) or "not possible, the files are gone (stored RMM series only)"), "",
         "| metric | rc3 (4) | no limiter (4) | E3SM (3) | rc3/E3SM | observations |", "|---|---|---|---|---|---|"]
    for k, nm in zip(KEYS, NAMES):
        s, o, e = [new[n][k] for n in new], [st[n][k] for n in OLD], [st[n][k] for n in E3SM]
        T.append(f"| {nm} | {fmt(s)} | {fmt(o)} | {fmt(e)} | {np.mean(s) / np.mean(e):.2f} | {st['obs'][k]:.2f} |")
    with open(a.out + ".json", "w") as fh:
        json.dump({"rc3": new, "stored": st, "full_known_answer": [n for n, _ in old]}, fh, indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
