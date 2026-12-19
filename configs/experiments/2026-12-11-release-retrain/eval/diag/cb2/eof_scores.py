#!/usr/bin/env python3
"""ClimateBench-v2 (arXiv 2610.04558) aggregated (EOF-projection) pattern score for the released emulator B4e3+Se50.

Paper definition (Sec. 5.1 p. 17; Fig. D1 caption p. 35): "For each variable the post-2015 time-mean field of every
member is expressed as an anomaly about the reference's 1985-2014 climatology, projected onto the reference's EOFs
computed over its pre-2015 record (the leading modes reaching 90% of the variance, at most 20), each coefficient
standardized by its pre-2015 observed standard deviation, and E is the equal-weight mean over coefficients of the fair
CRPS"; S = 1 - E_model/E_baseline (Eq. 2). Intervals: "the block bootstrap resamples spatial blocks".

Choices the paper leaves open (fixed here before looking at scores):
- EOFs of annual-mean anomaly maps (about the EOF-period mean), global domain, sqrt(cos lat) weighting, emulator
  180x360 grid; "observed standard deviation" = s.d. of each principal component over the EOF period.
- Reference baseline: the parent model (E3SMv3) in place of the CMIP6 median; climatology baseline = zero anomaly
  (deterministic, CRPS = |z|).
- Bootstrap (2000 draws, 90%): members of both ensembles (with replacement; the pair term of the fair CRPS uses only
  pairs of distinct original members, which keeps it unbiased under duplication), retained modes (each orthogonal mode
  is one 'spatial block'), and, in the perfect-model test, pseudo-observations.

A. Tier II, held-out observations: T2m vs ERA5 tas (EOFs 1979-2014, test 2015-2024), precipitation vs GPCP v3.2
   (EOFs 1983-2014, test 2015-2021). Ensembles: RC3 (S2D members 1-50, as in tier2/tier3), EMU25, E3SM LE25 (T2m
   only: LE precipitation maps are absent), E3SM H4 = the four never-trained CFS aigo members 0051c/0151c/0251c/0301c
   (0301c is NOT the pscratch training member 0301), A6 = H4 + trained 0101 + 0201.
B. Tier III perfect-model analogue: each of H4 in turn is the 'reference dataset' (EOFs and climatology from its own
   1985-2014 annual maps); windows 2015-2039 (training years, untrained trajectories) and 2040-2063 (after training).
   Reference ensemble: the other E3SM aigo members (leave-one-out; 0201 ends 2055 so it is dropped for 2040-2063).
C. Supplementary, NOT the paper's aggregated score: the same projections with every member expressed as an anomaly about
   its OWN 1985-2014 climatology (mean-state bias removed, so only the pattern of change is scored); reference H4 in
   Tier II (the LE maps start in 1990), leave-one-out E3SM in Tier III.
    python eval/diag/cb2/eof_scores.py [nproc]   -> eval/diag/out/cb2/{eof_scores.json,eof_scores.tsv,*.png}
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = f"{EXP}/runs"
C = f"{EXP}/diag/cache/cb2"
RC = f"{EXP}/diag/cache"
NM = 25
MEMF = {"0051c": "0051", "0151c": "0151", "0251c": "0251", "0301c": "0301", "0201": "0201"}
OUT = f"{EXP}/diag/out/cb2"
HELD = ["0051c", "0151c", "0251c", "0301c"]
NBOOT = 2000
SEED = 20261205
VAR_FRAC, KMAX = 0.90, 20
VARS = ("t2m", "pr")


# ----------------------------------------------------------------------------------------------------------- loading
def _emu(k):
    d = np.load(f"{RC}/le-rc3-m{k}.npz")
    yrs = d["year"]
    out = {}
    for v, key in (("t2m", "ann_t2m"), ("pr", "ann_precip")):
        x = d[key]
        out[v] = {y: x[yrs == y][0].astype(np.float32) for y in range(1979, 2064)}
    return k, out


def win_mean(series, y0, y1):
    """series: dict year -> map; mean over [y0, y1]; None if any year is missing."""
    ys = range(y0, y1 + 1)
    if not all(y in series for y in ys):
        return None
    return np.mean([series[y] for y in ys], 0)


def load_e3sm():
    """member -> var -> {year: map}, 1979-2063 where available."""
    E = {}
    for m in ["0101"] + HELD + ["0201"]:
        d = np.load(f"{RC}/le-rc3-m1.target.npz" if m == "0101" else f"{C}/mem_{MEMF[m]}.npz")
        E[m] = {}
        for v, k in (("t2m", "ann_t2m"), ("pr", "ann_precip")):
            x = d[k]
            E[m][v] = {int(y): x[i].astype(np.float32) for i, y in enumerate(d["year"]) if 1979 <= y <= 2063}
    return E


def load_le(lat):
    le = np.load(f"{C}/le_ann_maps.npz")
    lel = le["lat"]
    idx = np.searchsorted(lel, lat).clip(1, len(lel) - 1)
    f = ((lat - lel[idx - 1]) / (lel[idx] - lel[idx - 1]))[:, None]
    x = le["t2m"]
    x = x[..., idx - 1, :] * (1 - f) + x[..., idx, :] * f          # (25, 35, 180, 360) 1990-2024
    yrs = le["years"]
    return [{int(y): x[m, i] for i, y in enumerate(yrs)} for m in range(x.shape[0])]


# ------------------------------------------------------------------------------------------------------------- EOFs
class Basis:
    def __init__(self, maps, sqrtw, var_frac=VAR_FRAC, kmax=KMAX, kfix=None):
        """maps (T, ny, nx) annual maps over the pre-2015 EOF period."""
        X = (maps - maps.mean(0)) * sqrtw
        X = X.reshape(len(maps), -1).astype(np.float64)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        frac = s ** 2 / np.sum(s ** 2)
        k = int(np.searchsorted(np.cumsum(frac), var_frac) + 1) if kfix is None else kfix
        self.k = min(k, kmax, len(s))
        self.k90 = int(np.searchsorted(np.cumsum(frac), var_frac) + 1)
        self.frac = frac[:self.k]
        self.cumfrac = float(np.sum(self.frac))
        self.V = Vt[:self.k]
        self.sd = (U[:, :self.k] * s[:self.k]).std(0, ddof=1)
        self.sqrtw = sqrtw
        self.shape = maps.shape[1:]

    def z(self, anom):
        """anom (..., ny, nx) -> standardized coefficients (..., k)."""
        a = (anom * self.sqrtw).reshape(anom.shape[:-2] + (-1,)).astype(np.float64)
        return a @ self.V.T / self.sd

    def captured(self, anom):
        """fraction of the weighted variance of an anomaly field that lies in the retained subspace."""
        a = (anom * self.sqrtw).ravel().astype(np.float64)
        c = self.V @ a
        return float(np.sum(c ** 2) / np.sum(a ** 2))

    def eof_map(self, i):
        return (self.V[i].reshape(self.shape) / self.sqrtw)


# ------------------------------------------------------------------------------------------------------------ scores
def crps_parts(Z, zo):
    """Z (M, K), zo (K,) -> |x-y| (M, K), pairwise |xi-xj| (K, M, M)."""
    A = np.abs(Z - zo[None])
    D = np.abs(Z.T[:, :, None] - Z.T[:, None, :])
    return A, D


def crps_from(A, D, c=None):
    """fair CRPS per mode; c = member multiplicities (bootstrap) or None."""
    M = A.shape[0]
    if c is None:
        return A.mean(0) - D.sum((1, 2)) / (2.0 * M * (M - 1))
    n = c.sum()
    npair = n * n - np.sum(c * c)
    return (c @ A) / n - np.einsum("i,kij,j->k", c, D, c) / (2.0 * npair)


def score_cases(cases, rng, nboot=NBOOT):
    """cases: list of dict(model=Z (M,K), ref=Z (R,K) or None, obs=zo (K,)). Returns point estimates + bootstrap."""
    P = []
    for cs in cases:
        p = {"m": crps_parts(cs["model"], cs["obs"])}
        if cs.get("ref") is not None:
            p["r"] = crps_parts(cs["ref"], cs["obs"])
        p["clim"] = np.abs(cs["obs"])
        P.append(p)
    Em = np.mean([crps_from(*p["m"]).mean() for p in P])
    Ec = np.mean([p["clim"].mean() for p in P])
    out = dict(E_model=float(Em), E_clim=float(Ec), S_vs_clim=float(1 - Em / Ec),
               K=[int(len(cs["obs"])) for cs in cases],
               per_case_E_model=[float(crps_from(*p["m"]).mean()) for p in P])
    has_ref = "r" in P[0]
    if has_ref:
        Er = np.mean([crps_from(*p["r"]).mean() for p in P])
        out.update(E_ref=float(Er), S_vs_ref=float(1 - Em / Er), S_ref_vs_clim=float(1 - Er / Ec),
                   per_case_E_ref=[float(crps_from(*p["r"]).mean()) for p in P],
                   per_case_S_vs_ref=[float(1 - crps_from(*p["m"]).mean() / crps_from(*p["r"]).mean()) for p in P])
    for mode in ("members", "full"):
        sr, sc = [], []
        for _ in range(nboot):
            ci = rng.integers(0, len(P), len(P)) if mode == "full" else np.arange(len(P))
            em, er, ec = [], [], []
            for i in ci:
                p = P[i]
                K = len(p["clim"])
                ki = rng.integers(0, K, K) if mode == "full" else np.arange(K)
                M = p["m"][0].shape[0]
                cm = np.bincount(rng.integers(0, M, M), minlength=M).astype(float)
                em.append(crps_from(*p["m"], cm)[ki].mean())
                ec.append(p["clim"][ki].mean())
                if has_ref:
                    Rn = p["r"][0].shape[0]
                    cr = np.bincount(rng.integers(0, Rn, Rn), minlength=Rn).astype(float)
                    while np.sum(cr > 0) < 2:
                        cr = np.bincount(rng.integers(0, Rn, Rn), minlength=Rn).astype(float)
                    er.append(crps_from(*p["r"], cr)[ki].mean())
            if has_ref:
                sr.append(1 - np.mean(em) / np.mean(er))
            sc.append(1 - np.mean(em) / np.mean(ec))
        if has_ref:
            out[f"S_vs_ref_ci90_{mode}"] = np.percentile(sr, [5, 95]).tolist()
        out[f"S_vs_clim_ci90_{mode}"] = np.percentile(sc, [5, 95]).tolist()
    return out


# -------------------------------------------------------------------------------------------------------------- main
def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ob = np.load(f"{C}/eof_obs_maps.npz")
    lat = ob["lat"]
    sqrtw = np.sqrt(np.cos(np.deg2rad(lat)))[:, None] * np.ones((1, 360))
    with Pool(nproc) as p:
        res = dict(p.map(_emu, range(1, NM + 1)))
    EMU = [res[k] for k in range(1, NM + 1)]
    E = load_e3sm()
    LE = load_le(lat)
    out = {"definition": __doc__.split("\n\n")[1].strip(), "tier2": {}, "tier3": {}, "sensitivity": {}}
    rows = []
    figdata = {}

    # ---------------- A. Tier II against observations
    T2 = {"t2m": ("ERA5 tas", (1979, 2014), (2015, 2024)), "pr": ("GPCP v3.2", (1983, 2014), (2015, 2021))}
    for v, (prod, (e0, e1), (w0, w1)) in T2.items():
        oy = ob[f"{v}_years"]
        omaps = ob[v]
        clim = omaps[(oy >= 1985) & (oy <= 2014)].mean(0)
        sel = (oy >= e0) & (oy <= e1)
        B = Basis(omaps[sel], sqrtw)
        oanom = omaps[(oy >= w0) & (oy <= w1)].mean(0) - clim
        zo = B.z(oanom)
        ens = {"RC3": [win_mean(m[v], w0, w1) for m in EMU]}
        ens["H4"] = [win_mean(E[m][v], w0, w1) for m in HELD]
        ens["A6"] = ens["H4"] + [win_mean(E[m][v], w0, w1) for m in ("0101", "0201")]
        if v == "t2m":
            ens["LE25"] = [win_mean(m, w0, w1) for m in LE]
        Z = {g: B.z(np.stack(x) - clim) for g, x in ens.items()}
        info = dict(product=prod, eof_years=[e0, e1], clim_years=[1985, 2014], window=[w0, w1], K=B.k, K90=B.k90,
                    var_explained=B.cumfrac, obs_anom_captured=B.captured(oanom),
                    emu_mean_anom_captured=B.captured(np.mean(ens["RC3"], 0) - clim),
                    obs_global_anom=float(np.sum(oanom * sqrtw ** 2) / np.sum(sqrtw ** 2)),
                    emu_global_anom=float(np.sum((np.mean(ens["RC3"], 0) - clim) * sqrtw ** 2) / np.sum(sqrtw ** 2)))
        refs = ["LE25", "H4", "A6"] if v == "t2m" else ["H4", "A6"]
        for mg in ("RC3",):
            for rg in refs:
                r = score_cases([dict(model=Z[mg], ref=Z[rg], obs=zo)], rng)
                r.update(info)
                out["tier2"][f"{v}|{mg}|vs_{rg}"] = r
                rows.append(["II", v, prod, f"{w0}-{w1}", mg, rg, B.k, f"{r['E_model']:.3f}", f"{r['E_ref']:.3f}",
                             f"{r['E_clim']:.3f}", f"{r['S_vs_ref']:+.2f}",
                             "[{:+.2f}, {:+.2f}]".format(*r["S_vs_ref_ci90_full"]),
                             "[{:+.2f}, {:+.2f}]".format(*r["S_vs_ref_ci90_members"]),
                             f"{r['S_vs_clim']:+.2f}", f"{r['S_ref_vs_clim']:+.2f}"])
        # per-mode CRPS for the record
        out["tier2"][f"{v}|per_mode"] = {g: crps_from(*crps_parts(Z[g], zo)).round(3).tolist() for g in Z}
        out["tier2"][f"{v}|z_obs"] = zo.round(3).tolist()
        # sensitivity: fixed K = 10 and K = 20
        for kf in (10, 20):
            Bk = Basis(omaps[sel], sqrtw, kfix=kf)
            zk = Bk.z(oanom)
            rg = "LE25" if v == "t2m" else "H4"
            r = score_cases([dict(model=Bk.z(np.stack(ens["RC3"]) - clim), ref=Bk.z(np.stack(ens[rg]) - clim),
                                  obs=zk)], rng, nboot=500)
            out["sensitivity"][f"tier2|{v}|K={kf}|RC3_vs_{rg}"] = {k: r[k] for k in ("S_vs_ref", "S_vs_ref_ci90_full",
                                                                                      "S_vs_clim")}
        figdata[v] = dict(B=B, zo=zo, Z=Z, oanom=oanom, emu=np.mean(ens["RC3"], 0) - clim,
                          e3=np.mean(ens["H4"], 0) - clim, prod=prod, win=(w0, w1), le=(np.mean(ens["LE25"], 0) - clim
                                                                                      if v == "t2m" else None))
        print(v, {k: out["tier2"][f"{v}|RC3|vs_{rr}"]["S_vs_ref"] for rr in refs for k in [rr]}, "K", B.k,
              "var", round(B.cumfrac, 3), flush=True)

    # ---------------- B. Tier III perfect-model analogue
    for v in VARS:
        for (w0, w1) in ((2015, 2039), (2040, 2063)):
            cases, kinfo = [], []
            for o in HELD:
                pre = np.stack([E[o][v][y] for y in range(1985, 2015)])
                clim = pre.mean(0)
                B = Basis(pre, sqrtw)
                yo = win_mean(E[o][v], w0, w1)
                zo = B.z(yo - clim)
                emu = np.stack([win_mean(m[v], w0, w1) for m in EMU])
                others = [m for m in E if m != o and win_mean(E[m][v], w0, w1) is not None]
                ref = np.stack([win_mean(E[m][v], w0, w1) for m in others])
                cases.append(dict(model=B.z(emu - clim), ref=B.z(ref - clim), obs=zo))
                kinfo.append(dict(pseudo_obs=o, K=B.k, var_explained=B.cumfrac, ref_members=others,
                                  obs_anom_captured=B.captured(yo - clim)))
            r = score_cases(cases, rng)
            r["cases"] = kinfo
            out["tier3"][f"{v}|{w0}-{w1}"] = r
            rows.append(["III", v, "E3SM never-trained x4", f"{w0}-{w1}", "RC3", "E3SM LOO", kinfo[0]["K"],
                         f"{r['E_model']:.3f}", f"{r['E_ref']:.3f}", f"{r['E_clim']:.3f}", f"{r['S_vs_ref']:+.2f}",
                         "[{:+.2f}, {:+.2f}]".format(*r["S_vs_ref_ci90_full"]),
                         "[{:+.2f}, {:+.2f}]".format(*r["S_vs_ref_ci90_members"]),
                         f"{r['S_vs_clim']:+.2f}", f"{r['S_ref_vs_clim']:+.2f}"])
            print(v, w0, w1, round(r["S_vs_ref"], 3), r["S_vs_ref_ci90_full"], [round(x, 2) for x in
                                                                             r["per_case_S_vs_ref"]], flush=True)

    # ---------------- C. supplementary: own-climatology anomalies (bias removed)
    out["own_clim"] = {}
    own = lambda ser, w0, w1: win_mean(ser, w0, w1) - win_mean(ser, 1985, 2014)
    for v, (prod, (e0, e1), (w0, w1)) in T2.items():
        oy = ob[f"{v}_years"]
        omaps = ob[v]
        clim = omaps[(oy >= 1985) & (oy <= 2014)].mean(0)
        B = Basis(omaps[(oy >= e0) & (oy <= e1)], sqrtw)
        zo = B.z(omaps[(oy >= w0) & (oy <= w1)].mean(0) - clim)
        Zm = B.z(np.stack([own(m[v], w0, w1) for m in EMU]))
        Zr = B.z(np.stack([own(E[m][v], w0, w1) for m in HELD]))
        r = score_cases([dict(model=Zm, ref=Zr, obs=zo)], rng)
        out["own_clim"][f"tier2|{v}|RC3_vs_H4"] = r
        rows.append(["II-own", v, prod, f"{w0}-{w1}", "RC3", "H4", B.k, f"{r['E_model']:.3f}", f"{r['E_ref']:.3f}",
                     f"{r['E_clim']:.3f}", f"{r['S_vs_ref']:+.2f}", "[{:+.2f}, {:+.2f}]".format(*r["S_vs_ref_ci90_full"]),
                     "[{:+.2f}, {:+.2f}]".format(*r["S_vs_ref_ci90_members"]), f"{r['S_vs_clim']:+.2f}",
                     f"{r['S_ref_vs_clim']:+.2f}"])
    for v in VARS:
        for (w0, w1) in ((2015, 2039), (2040, 2063)):
            cases = []
            for o in HELD:
                pre = np.stack([E[o][v][y] for y in range(1985, 2015)])
                B = Basis(pre, sqrtw)
                zo = B.z(own(E[o][v], w0, w1))
                others = [m for m in E if m != o and win_mean(E[m][v], w0, w1) is not None]
                cases.append(dict(model=B.z(np.stack([own(m[v], w0, w1) for m in EMU])),
                                  ref=B.z(np.stack([own(E[m][v], w0, w1) for m in others])), obs=zo))
            r = score_cases(cases, rng)
            out["own_clim"][f"tier3|{v}|{w0}-{w1}"] = r
            rows.append(["III-own", v, "E3SM never-trained x4", f"{w0}-{w1}", "RC3", "E3SM LOO", B.k,
                         f"{r['E_model']:.3f}", f"{r['E_ref']:.3f}", f"{r['E_clim']:.3f}", f"{r['S_vs_ref']:+.2f}",
                         "[{:+.2f}, {:+.2f}]".format(*r["S_vs_ref_ci90_full"]),
                         "[{:+.2f}, {:+.2f}]".format(*r["S_vs_ref_ci90_members"]), f"{r['S_vs_clim']:+.2f}",
                         f"{r['S_ref_vs_clim']:+.2f}"])

    with open(f"{OUT}/eof_scores.json", "w") as f:
        json.dump(out, f, indent=1)
    with open(f"{OUT}/eof_scores.tsv", "w") as f:
        f.write("\t".join(["tier", "var", "reference_data", "window", "model", "baseline_ens", "K", "E_model",
                           "E_baseline", "E_clim", "S_vs_baseline", "S90_full", "S90_members", "S_model_vs_clim",
                           "S_baseline_vs_clim"]) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    for r in rows:
        print("\t".join(str(x) for x in r), flush=True)


if __name__ == "__main__":
    main()
