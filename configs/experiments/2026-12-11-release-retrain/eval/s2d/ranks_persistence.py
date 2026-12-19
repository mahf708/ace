"""rc3 hindcasts: ranks of E3SMv3 members within the emulator ensemble (Nino3.4), and persistence of EN4 subpolar 0-300 m temperature.

Ranks: anomalies from each system's own ensemble-mean climatology per start month and lead (in-sample, as in the old W2 test);
each E3SMv3 member is ranked among the 10 emulator members (11 bins); leads 3-12; starts with fewer than 10 members in either
system are dropped. Intervals resample start years in blocks of five, because leads and members of a start are not independent.
Persistence: EN4 anomaly of the month before the start, scored with the scorecard's conventions (leave-3-years-out climatology,
mean of monthly correlations over leads 13-24). Writes eval/results/s2d-rc3-ranks.json."""
import json
import os

import numpy as np

import lib_w4 as L

E = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
EMU = L.load_bench(f"{E}/s2d/skill/rc3/hindcast_emu.nc"); REF = L.load_system("E3SM")
out = {"ranks": {}, "spg_persistence": {}}


def outer(r, nb):
    return float(np.mean((r == 0) | (r == nb - 1)))


for m, nm in ((5, "May"), (11, "Nov")):
    a, b = L.select_inits(EMU, m), L.select_inits(REF, m)
    assert (a.init_year.values == b.init_year.values).all()
    ok = np.isfinite(a.values).all((1, 2)) & np.isfinite(b.values).all((1, 2))
    y = a.init_year.values[ok]; A, B = a.values[ok][:, 2:12].astype(float), b.values[ok][:, 2:12].astype(float)
    fa, fb = (x - x.mean(-1, keepdims=True).mean(0, keepdims=True) for x in (A, B))
    r = (fa[..., None, :] < fb[..., :, None]).sum(-1)                        # start, lead, E3SM member
    raw = ((A - (273.15 if A.mean() > 100 else 0))[..., None, :] < (B - (273.15 if B.mean() > 100 else 0))[..., :, None]).sum(-1)
    idx = L.block_boot_idx(len(y))
    bo = np.array([outer(r[i], 11) for i in idx[:4000]])
    out["ranks"][nm] = dict(n_starts=int(ok.sum()), dropped=[int(v) for v in a.init_year.values[~ok]], hist=(np.bincount(r.ravel(), minlength=11) / r.size).round(4).tolist(),
                            outer=outer(r, 11), outer_ci=np.percentile(bo, [2.5, 97.5]).tolist(), outer_uniform=2 / 11, outer_by_lead={int(l): outer(r[:, l - 3], 11) for l in range(3, 13)},
                            raw_low3=float((raw <= 2).mean()), raw_high3=float((raw >= 8).mean()),
                            sd_ratio_members_L3_12=float(np.sqrt(A.var(-1, ddof=1).mean() / B.var(-1, ddof=1).mean())), corr_ensmean_L3_12=[round(float(v), 3) for v in L.corr(A.mean(-1), B.mean(-1))])
leads = np.arange(1, 25)
obs = L.obs_series("en4_t300_spg"); H = L.load_system("E3SM", "t300_spg")
for m, nm in ((5, "May"), (11, "Nov")):
    h = L.select_inits(H, m)
    for tag, yrs in (("scorecard starts", L.complete_years(h, obs, leads, need_pre=False)), ("1980-2016", list(range(1980, 2017)))):
        s = L.select_inits(H, m, yrs); ob = L.verif(s, obs, leads); p = L.persistence(s, obs, leads)
        pa, oa = L.anomalies(p[..., None], ob, yrs, "cv", False); acc = L.corr(pa[..., 0], oa)
        ea, _ = L.anomalies(s.values.astype(float), ob, yrs, "cv", False)
        out["spg_persistence"][f"{nm} {tag}"] = dict(n=len(yrs), persistence_13_24=float(acc[12:].mean()), persistence_4_9=float(acc[3:9].mean()), e3sm_13_24=float(L.corr(np.nanmean(ea, -1), oa)[12:].mean()))
json.dump(out, open(f"{E}/results/s2d-rc3-ranks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
