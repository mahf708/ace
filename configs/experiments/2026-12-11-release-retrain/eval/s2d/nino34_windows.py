#!/usr/bin/env python3
"""rc3 Nino3.4 hindcast ACC by lead window with 95% moving-block intervals, in the in-sample convention of the archived
benchmark table (runs/deep/w4-verification/scores_xro.tsv: HadISST, 36 starts 1980-2015, mean of the monthly ACC).
E3SM is recomputed with the same code and must match its archived row (value to 0.001, interval to 0.02).
    python -I eval/s2d/nino34_windows.py   -> eval/results/s2d-rc3-nino34-windows.json
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import lib_w4 as L  # noqa: E402
import scorecard as C  # noqa: E402

XRO = "/pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript/evidence/runs/deep/w4-verification/scores_xro.tsv"
WIN = {"1-3": (1, 3), "4-9": (4, 9), "10-12": (10, 12), "13-24": (13, 24)}
ref = {(r["start"], r["system"]): r for r in csv.DictReader(open(XRO), delimiter="\t") if r["trend"] == "raw" and r["n"] == "36"}
A = C.Arms({"rc3": (f"{HERE}/skill/rc3/hindcast_emu.nc", f"{HERE}/skill/rc3/hindcast_emu_extra.nc"), "E3SM": None})
obs = C.obs_series("hadisst")
out, worst = {}, [0, 0]
for m, mon in ((5, "May"), (11, "Nov")):
    out[mon] = {}
    e = L.select_inits(A.load("E3SM", "nino34"), m)
    yrs = [y for y in L.complete_years(e, obs, C.LEADS, need_pre=True) if 1980 <= y <= 2015]
    assert len(yrs) == 36
    idx = L.block_boot_idx(len(yrs))
    for a in ("rc3", "E3SM"):
        h = L.select_inits(A.load(a, "nino34"), m, yrs)
        fa, oa = L.anomalies(h.values.astype(float), L.verif(h, obs, C.LEADS), yrs, "in", False)
        em = np.nanmean(fa, -1)
        acc, bt = L.corr(em, oa), C.boot_acc(em, oa, idx)
        out[mon][a] = {}
        for w, (i, j) in WIN.items():
            lo, hi = np.percentile(bt[:, i - 1:j].mean(1), [2.5, 97.5])
            out[mon][a][w] = [float(acc[i - 1:j].mean()), float(lo), float(hi)]
            if a == "E3SM":
                q = [float(ref[mon, a][f"{k}_{w}"]) for k in ("acc", "lo", "hi")]
                d = np.abs(np.array(q) - out[mon][a][w])
                worst = [max(worst[0], d[0]), max(worst[1], d[1:].max())]
        print(mon, a, {w: np.round(v, 3).tolist() for w, v in out[mon][a].items()})
print("E3SM against archived table: worst value difference %.4f, worst interval difference %.4f" % tuple(worst))
assert worst[0] < .001 and worst[1] < .02
json.dump({"convention": "in-sample, raw, HadISST, 36 starts 1980-2015, 5-year moving blocks", "check_vs_archive": worst, "acc": out},
          open(f"{HERE}/../results/s2d-rc3-nino34-windows.json", "w"), indent=1)
