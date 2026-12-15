#!/usr/bin/env python3
"""Evidence snapshot for the manuscript's fast-response comparison (rc3 only), against E3SM v3 piClim-histall.

Writes eval/diag/out/manuscript/fast_response_v3.json, copied to the overview manuscript as
evidence/runs/piclim_v3/fast_response_v3.json (scripts/make_overview_figures.py reads it; no NetCDF there).

Contents
  e3sm.<exp>.<mem>: annual land T2m (LANDFRAC >= 0.5 north of 60S, cos-lat) minus the piClim-control mean, 1850-2024,
      from v3.LR.piClim-{histall,histGHG}_{0101,0151,0201} and piClim-histaer_0201 (fig05_fast_ts_v3.npz cache).
  ace_rerun: rc3 atmosphere (shipped checkpoint), AIMIP hist / held CO2 on 0101 SST, seeds s101/s102, 1990-2029
      (eval/co2.py runs, rerun 12-14; the manuscript's own runs are deleted, only their trends survive).
  numerator: published rc3 [hist - held] W35 trend 0.149 K/dec (manuscript evidence runs/aimip/results.json WR.num);
      rerun value reported alongside.
  ratios: numerator / E3SM 3-member-mean trend, 1990-2024, all years and volcanic years dropped, for histall and
      histGHG. 90 % interval as the original WR (iii) bootstrap (O/scripts/aimip/analyze.py): resample the two
      atmosphere seeds (rerun series, shifted to the published numerator) and add the trend of 35 resampled
      piClim-control years, divided by sqrt(3) for the 3-member mean.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig05_fast_ts as F  # noqa: E402
import fig05_fast_ts_v3 as V  # noqa: E402

PUB_NUM = 0.14889859662495059
RNG = np.random.default_rng(20261215)


def tr(y, t):
    return F.ols(y, t)


def main():
    d = V.load()
    ref = dict(np.load(F.V3REF))
    ctl = ref["piClim-control_land"]
    cm = ctl.mean()
    ctl_anom = ctl - cm
    yrs = d["histall_0101_years"]
    E = {e: {m: d[f"{e}_{m}_land"] - cm for m in ms} for e, ms in V.EXPS.items()}
    H, Hd, _ = F.ace("arc3")
    t40 = np.arange(1990, 2030.0)
    t35 = t40[:35]
    diff = (H - Hd)[:, :35]
    num_rerun = tr(diff.mean(0), t35)

    out = {"source": __doc__, "years_e3sm": yrs.tolist(), "years_ace": t40.astype(int).tolist(),
           "e3sm": {e: {m: v.tolist() for m, v in ms.items()} for e, ms in E.items()},
           "ace_rerun": {"hist": H.tolist(), "held": Hd.tolist()},
           "numerator": {"published": PUB_NUM, "rerun": list(map(float, num_rerun))},
           "volcanic_years": V.VOLC, "ratios": {}, "trends": {}}
    for lab, drop in (("1990-2024", []), ("1990-2024 no volcanic", V.VOLC)):
        s = (yrs >= 1990) & (yrs <= 2024) & ~np.isin(yrs, drop)
        keep = ~np.isin(t35, drop)
        for e in ("histall", "histGHG", "histaer"):
            mean = np.mean(list(E[e].values()), 0)
            den = tr(mean[s], yrs[s])
            out["trends"][f"{e} {lab}"] = {"mean": list(map(float, den)),
                                         "members": {m: float(tr(v[s], yrs[s])[0]) for m, v in E[e].items()}}
            if e == "histaer":
                continue
            nmem = len(E[e])
            ty = yrs[s].astype(float)
            boots = []
            for _ in range(10000):
                a = H[RNG.integers(0, 2, 2)].mean(0)[:35]
                b = Hd[RNG.integers(0, 2, 2)].mean(0)[:35]
                nb = tr((a - b)[keep], t35[keep])[0] - num_rerun[0] + PUB_NUM
                db = den[0] + tr(RNG.choice(ctl_anom, len(ty), replace=True), ty)[0] / np.sqrt(nmem)
                boots.append(nb / db)
            lo, hi = np.percentile(boots, [5, 95])
            # numerator over the same years (volcanic-dropped variant uses the same published value: ACE has no
            # volcanic input and hist/held share the SST, so dropping years changes only its sampling)
            out["ratios"][f"{e} {lab}"] = {"R": PUB_NUM / den[0], "ci90": [float(lo), float(hi)],
                                         "den": float(den[0]), "den_se": float(den[1])}
    # the published single-member GHG reference, for the text
    hy = ref["piClim-histGHG_0101_years"]
    hl = ref["piClim-histGHG_0101_land"] - cm
    s = (hy >= 1990) & (hy <= 2024)
    out["published_den_histGHG_0101"] = float(tr(hl[s], hy[s])[0])
    p = f"{F.OUT}/fast_response_v3.json"
    json.dump(out, open(p, "w"), default=float)
    for k, v in out["ratios"].items():
        print(f"{k:28s} R {v['R']:.2f} [{v['ci90'][0]:.2f}, {v['ci90'][1]:.2f}]  den {v['den']:+.3f}+-{v['den_se']:.3f}")
    for k, v in out["trends"].items():
        print(f"{k:28s} {v['mean'][0]:+.3f}  members {v['members']}")
    print("numerator published", PUB_NUM, "rerun", num_rerun, "pub den 0101", out["published_den_histGHG_0101"])
    print("wrote", p)


if __name__ == "__main__":
    main()
