#!/usr/bin/env python3
"""Score the ocean-alone suite (suite-ocn-*): the rc3 ocean forced with E3SM 5-day fluxes of 0101, 0201 or the piControl.
Arms: on = released heat-content corrector (additive, e-folding 250 m), e1000 = same with 1000 m, off = no corrector.
Reference: the E3SM target of the same run (identical fluxes), reduced by the same code.

Cells: ocean cells finite in both prediction and target; weights cos(lat) x (1 - LANDFRAC not applied, same for both).
Heat: rho cp sum(T dz) over the cells, per unit Earth area (W m-2), in 0-700, 700-2000 (layer edges 1980 m) and below.
Quantities, 1979-2014 (historical) and the whole run after year 2 (all): trends of SST (K/decade) and heat (W m-2);
Nino3.4 monthly s.d. ratio and correlation with the target (climatology and trend removed); s.d. ratio and correlation of
detrended annual-mean global SST; subpolar North Atlantic (50-65N, 300-350E) T300 annual correlation; September and March ice area.
    python -I eval/suite_ocn.py [--reduce]  -> eval/results/suite-ocn.{json,md}
"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4 as nc
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
CA = f"{HERE}/diag/cache/suite-ocn"
DZ = np.diff([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620, 6380.])
TOP = np.concatenate([[0], np.cumsum(DZ)[:-1]])
W300 = np.clip(np.minimum(TOP + DZ, 300) - TOP, 0, None)
W700 = np.clip(np.minimum(TOP + DZ, 700) - TOP, 0, None)
WMID = np.clip(np.minimum(TOP + DZ, 1980) - np.maximum(TOP, 700), 0, None)
WDEEP = DZ - W700 - WMID
RHOCP, AE = 1026 * 3996., 5.101e14
RUNS = sorted(os.path.basename(p) for p in glob.glob(f"{HERE}/runs/suite-ocn-*"))


def reduce(run):
    d = f"{HERE}/runs/{run}"
    assert os.path.exists(f"{d}/DONE"), run
    P, T = (nc.Dataset(f"{d}/monthly_mean_{s}.nc") for s in ("predictions", "target"))
    t = nc.num2date(P["valid_time"][0, :], P["valid_time"].units, P["valid_time"].calendar)
    ym = np.array([(x.year, x.month) for x in t])
    cnt = np.asarray(P["counts"][0, :], float)
    lat, lon = (np.asarray(P[v][:], float) for v in ("lat", "lon"))
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))
    cell = w / w.sum() * AE
    n34 = (abs(lat)[:, None] <= 5) & (lon >= 190) & (lon <= 240)
    spg = (lat[:, None] >= 50) & (lat[:, None] <= 65) & (lon >= 300) & (lon <= 350)

    def pair(v):
        a, b = (np.ma.filled(D[v][0].astype(np.float32), np.nan) for D in (P, T))
        ok = np.isfinite(a).all(0) & np.isfinite(b).all(0)
        return [np.where(ok, x, 0) for x in (a, b)], ok
    r = {"ym": ym, "counts": cnt}
    (a, b), ok = pair("sst")
    for k, x in (("p", a), ("t", b)):
        for nm, m in (("sst", ok), ("nino34", ok & n34)):
            r[f"{nm}_{k}"] = (x * (w * m)).sum((1, 2), dtype=float) / (w * m).sum()
    (a, b), ok = pair("ocean_sea_ice_fraction")
    for k, x in (("p", a), ("t", b)):
        for nm, m in (("nh", lat > 0), ("sh", lat < 0)):
            r[f"ice_{nm}_{k}"] = (x * cell)[:, m].sum((1, 2), dtype=float) / 1e12
    H = {k: np.zeros((19, len(ym))) for k in "pt"}
    s3 = {k: 0 for k in "pt"}
    den = 0
    for lev in range(19):
        (a, b), ok = pair(f"temperatureCoarsened_{lev}")
        for k, x in (("p", a), ("t", b)):
            H[k][lev] = (x * cell).sum((1, 2), dtype=float) * RHOCP / AE
            s3[k] = s3[k] + (x * (w * spg)).sum((1, 2), dtype=float) * W300[lev]
        den += (w * spg * ok).sum() * W300[lev]
    for k in "pt":
        r[f"heat_{k}"], r[f"spg_{k}"] = H[k], s3[k] / den
    np.savez(f"{CA}/{run}.npz", **r)
    return run, tuple(ym[0]), tuple(ym[-1])


def ols(y):
    t = np.arange(len(y)) - (len(y) - 1) / 2
    return float(t @ (y - y.mean()) / (t @ t))


def det(y):
    t = np.arange(len(y)) - (len(y) - 1) / 2
    return y - y.mean() - ols(y) * t


def score(run):
    z = np.load(f"{CA}/{run}.npz")
    ym = z["ym"]
    i0 = int(np.where(ym[:, 1] == 1)[0][0])   # whole months hold 5-7 five-day samples; only partial months are dropped
    if z["counts"][i0] < .6 * z["counts"].max():
        i0 += 12
    n = (len(ym) - i0) // 12 * 12
    if z["counts"][i0 + n - 1] < .6 * z["counts"].max():
        n -= 12
    Y = ym[i0:i0 + n:12, 0]
    S = lambda k: z[k][..., i0:i0 + n].reshape(*z[k].shape[:-1], -1, 12)  # noqa: E731
    out = {"years": [int(Y[0]), int(Y[-1])]}
    win = {"all": (Y >= Y[0] + 2)}
    if "pi" not in run.split("-")[2]:
        win["1979-2014"] = (Y >= 1979) & (Y <= 2014)
        assert win["1979-2014"].sum() == 36, (run, Y[0], Y[-1])
    for wn, s in win.items():
        q = out[wn] = {}
        for k, nm in (("p", "pred"), ("t", "e3sm")):
            h = S(f"heat_{k}").mean(-1)[:, s]
            f = 1 / (365 * 86400)
            sep, mar = S(f"ice_nh_{k}")[s][:, 8], S(f"ice_sh_{k}")[s][:, 8]
            q[nm] = {"sst_trend": 10 * ols(S(f"sst_{k}").mean(-1)[s]), "sst_mean": float(S(f"sst_{k}")[s].mean()),
                     "heat_0_700": f * ols((h * (W700)[:, None]).sum(0)), "heat_700_2000": f * ols((h * WMID[:, None]).sum(0)),
                     "heat_below_2000": f * ols((h * WDEEP[:, None]).sum(0)), "heat_full": f * ols((h * DZ[:, None]).sum(0)),
                     "arctic_sep_ice_mean": float(sep.mean()), "antarctic_sep_ice_mean": float(mar.mean()),
                     "arctic_sep_ice_trend": 10 * ols(sep)}
        a, b = ((lambda x: det((x - x.mean(0)).ravel()))(S(f"nino34_{k}")[s]) for k in "pt")
        g = [det(S(f"sst_{k}").mean(-1)[s]) for k in "pt"]
        m = [det(S(f"spg_{k}").mean(-1)[s]) for k in "pt"]
        q["match"] = {"nino34_sd_ratio": float(a.std() / b.std()), "nino34_r": float(np.corrcoef(a, b)[0, 1]),
                      "annual_sst_sd_ratio": float(g[0].std() / g[1].std()), "annual_sst_r": float(np.corrcoef(*g)[0, 1]),
                      "spg_t300_sd_ratio": float(m[0].std() / m[1].std()), "spg_t300_r": float(np.corrcoef(*m)[0, 1])}
    return out


def main():
    os.makedirs(CA, exist_ok=True)
    if "--reduce" in sys.argv:
        with ProcessPoolExecutor(9) as ex:
            for x in ex.map(reduce, RUNS):
                print(*x, flush=True)
    R = {r: score(r) for r in RUNS}
    json.dump(R, open(f"{HERE}/results/suite-ocn.json", "w"), indent=1)
    md = ["# Ocean alone with E3SM fluxes (rc3 ocean)", "", "Mean over seeds (range). E3SM = target of the same runs.", ""]
    for wn in ("1979-2014", "all"):
        md += [f"## {wn}", "", "| forcing | arm | n | SST trend (K/dec) | heat 0-700 m | 700-2000 m | below | full (W m-2) | Nino3.4 sd ratio | r | annual SST sd ratio | r | SPG T300 r | Arctic Sep ice (1e6 km2) |",
               "|" + "---|" * 14]
        for f in ("0101", "0201", "pi"):
            for arm in ("on", "e1000", "off"):
                rs = [R[r][wn] for r in RUNS if r.startswith(f"suite-ocn-{f}-{arm}-") and wn in R[r]]
                if not rs:
                    continue
                c = lambda g, k, d=2: (lambda v: f"{np.mean(v):.{d}f} ({min(v):.{d}f}..{max(v):.{d}f})")([x[g][k] for x in rs])  # noqa: E731
                md.append(f"| {f} | {arm} | {len(rs)} | {c('pred', 'sst_trend', 3)} | " + " | ".join(c("pred", k) for k in ("heat_0_700", "heat_700_2000", "heat_below_2000", "heat_full"))
                          + " | " + " | ".join(c("match", k) for k in ("nino34_sd_ratio", "nino34_r", "annual_sst_sd_ratio", "annual_sst_r", "spg_t300_r")) + f" | {c('pred', 'arctic_sep_ice_mean')} |")
            if rs0 := [R[r][wn]["e3sm"] for r in RUNS if r.startswith(f"suite-ocn-{f}-on-") and wn in R[r]]:
                e = rs0[0]
                md.append(f"| {f} | **E3SM** | 1 | {e['sst_trend']:.3f} | {e['heat_0_700']:.2f} | {e['heat_700_2000']:.2f} | {e['heat_below_2000']:.2f} | {e['heat_full']:.2f} | | | | | | {e['arctic_sep_ice_mean']:.2f} |")
        md.append("")
    open(f"{HERE}/results/suite-ocn.md", "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
