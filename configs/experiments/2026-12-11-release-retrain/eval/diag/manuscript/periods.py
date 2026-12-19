#!/usr/bin/env python3
"""Manuscript metrics of the 25-member rc3 ensemble on the common periods (rule fixed 12-18, notes/MANUSCRIPT-REPRO.md):
1979-2014 (main text), 1950-2014 (SI table), 2015-2063 (future). Same definitions as ens25.py, fig06_ensemble.py and
fig04_heat_uptake.py; only the windows change. E3SM: T3 = 25 LE members (to 2024), 0101 = target of le-rc3-m1.
    python -I eval/diag/manuscript/periods.py [--set le-rc3]      npz caches only
Writes eval/diag/out/manuscript/periods_<set>.{json,md}. Stops if the windows already published do not reproduce."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ens25 as E  # noqa: E402
import fig04_heat_uptake as H  # noqa: E402
import fig06_ensemble as F  # noqa: E402

HIST, FUT = [(1979, 2014), (1950, 2014)], (2015, 2063)
CHECK = (1985, 2014)   # budget window of the earlier table: known answer only


def budget(p):
    d = np.load(p)
    ym = d["ym"]
    yrs = np.array([y for y in d["year"] if (ym[:, 0] == y).sum() == 12])
    a = lambda x: np.array([np.nanmean(x[ym[:, 0] == y]) for y in yrs])  # noqa: E731
    g = lambda k: d[k][:, 0, 0].astype(float)  # noqa: E731
    net = a(d["toa_net"].astype(float))
    return yrs, {"net_toa": net, "olr": a(g("A_flut")), "asr": net + a(g("A_flut")), "sfc_net": a(g("A_sfcnet")),
                 "precip": a(g("A_precip"))}


def spread_ratio(a, b, nb=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    r = [rng.choice(a, a.size).std(ddof=1) / rng.choice(b, b.size).std(ddof=1) for _ in range(nb)]
    return [float(a.std(ddof=1) / b.std(ddof=1)), *map(float, np.percentile(r, [5, 95]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="le-rc3")
    s = ap.parse_args().set
    paths = [p for _, p in E.set_members(s)]
    assert len(paths) == 25, len(paths)
    tgt = f"{E.CACHE}/{s}-m1.target.npz"
    G = {"rc3": [E.from_collect(p, maps=False) for p in paths], "T3": E.le_members(maps=False),
         "0101": [E.from_collect(tgt, maps=False)]}
    out = {"windows": {"historical": HIST, "future": FUT}, "trend": {}, "spread": {}, "own_forced_sd": {}, "nino34": {},
           "ice": {}, "ohu": {}, "budget": {}}
    wins = HIST + [FUT]
    for k in ("t2m", "sst", "t2m_land"):
        for w in wins:
            d = {g: E._trends(E.stack(m, k), *w) for g, m in G.items()}
            key = f"{k}_{w[0]}_{w[1]}"
            out["trend"][key] = {g: E.summarize(v) for g, v in d.items()}
            if len(d["T3"]) > 2:
                out["spread"][key] = spread_ratio(d["rc3"], d["T3"])
    S, T3 = F.emu_series(s), F.t3_series()
    for w in HIST:
        for k, _ in F.IDX:
            e, t = F.own_forced(S, k, *w), F.own_forced(T3, k, *w)
            out["own_forced_sd"][f"{k}_{w[0]}_{w[1]}"] = {"rc3": np.mean(list(e.values())), "T3": np.mean(list(t.values())),
                                                         "ratio": np.mean(list(e.values())) / np.mean(list(t.values())),
                                                         "ci90": F.boot_ratio(e, t)}
        for g, m in G.items():
            n = E.stack(m, "nino34")
            out["nino34"][f"{g}_{w[0]}_{w[1]}"] = {"sd": E.summarize(E.nino_sd(n, E.Y, *w)), "spectrum": E.nino_spectrum(n, *w)}
    for mon, mi in (("Sep", 8), ("Mar", 2)):
        for g, m in G.items():
            x = np.array([E.on_years(q["year"], q["ice_nh"], E.Y) for q in m])[:, :, mi]
            for w in wins:
                sel = (E.Y >= w[0]) & (E.Y <= w[1])
                ok = np.isfinite(x[:, sel]).all(1)
                if ok.any():
                    out["ice"][f"{mon}_{w[0]}_{w[1]}_{g}"] = {"mean": E.summarize(x[ok][:, sel].mean(1)), "trend": E.summarize(E._trends(x, *w))}
    R = [H.from_cache(p) for p in paths]
    ye, le, _ = H.from_cache(tgt)
    for b, wt in H.W.items():
        for w in HIST + [(1970, 2014), FUT]:
            v = np.array([H.ohu(y, l @ wt, *w) for y, l, _ in R])
            e = float(H.ohu(ye, le @ wt, *w))
            out["ohu"][f"{b}_{w[0]}_{w[1]}"] = {"rc3": {**E.summarize(v), "min": float(v.min()), "max": float(v.max())}, "0101": e,
                                               "ratio": float(v.mean() / e)}
    B, (yt, bt) = [budget(p) for p in paths], budget(tgt)
    L = dict(np.load(E.LE_SERIES))
    for w in HIST + [CHECK]:
        m = lambda y, x: x[(y >= w[0]) & (y <= w[1])].mean()  # noqa: E731,B023
        out["budget"][f"{w[0]}_{w[1]}"] = {k: {"rc3": E.summarize([m(y, b[k]) for y, b in B]), "0101": float(m(yt, bt[k]))} for k in bt}
        out["budget"][f"{w[0]}_{w[1]}"]["net_toa"]["T3"] = E.summarize([m(L["years"], x) for x in L["ntoa"]])
    # known answers
    ref = json.load(open(f"{E.OUTROOT}/ens25/{s}/score.json"))["groups"]
    chk = []
    for k in ("trend_t2m_1950_2014", "trend_t2m_1979_2014", "trend_sst_1950_2014", "trend_sst_1979_2014", "trend_t2m_2015_2063"):
        chk.append((k, out["trend"][k[6:]]["rc3"]["mean"], ref["EMU"][k]["mean"]))
    chk.append(("nino34_sd_1950_2014", out["nino34"]["rc3_1950_2014"]["sd"]["mean"], ref["EMU"]["nino34_sd_1950_2014"]["mean"]))
    chk.append(("ice_Sep_trend_1979_2014", out["ice"]["Sep_1979_2014_rc3"]["trend"]["mean"], ref["EMU"]["ice_Sep_trend_1979_2014"]["mean"]))
    chk.append(("OHU 0101 full 1970-2014 (manuscript 0.360)", out["ohu"]["full depth_1970_2014"]["0101"], 0.360))
    chk.append(("ASR 0101 1985-2014 (N budget 239.23)", out["budget"]["1985_2014"]["asr"]["0101"], 239.23))
    bad = [c for c in chk if abs(c[1] - c[2]) > max(0.0015, 2e-4 * abs(c[2]))]
    for c in chk:
        print("check %-45s %.4f  ref %.4f" % c)
    json.dump(E.r4(out), open(f"{E.OUTROOT}/periods_{s}.json", "w"), indent=1)
    f = lambda q: "-" if not q else (f"{q['mean']:.3f} ({q['sd']:.3f})" if "mean" in q else f"{q['value']:.3f}")  # noqa: E731
    md = [f"# {s}, 25 members, on the common periods", "", "Mean (s.d. across members).", "", "| metric | period | rc3 | E3SM LE (25) | 0101 | rc3/LE |", "|---|---|---|---|---|---|"]
    for k, d in out["trend"].items():
        n, a, b = k.rsplit("_", 2)
        md.append(f"| {n} trend (K/dec) | {a}-{b} | {f(d['rc3'])} | {f(d['T3'])} | {f(d['0101'])} | " + (f"{d['rc3']['mean'] / d['T3']['mean']:.2f}; spread {out['spread'][k][0]:.2f} [{out['spread'][k][1]:.2f}, {out['spread'][k][2]:.2f}] |" if k in out["spread"] else "- |"))
    for k, d in out["own_forced_sd"].items():
        n, a, b = k.rsplit("_", 2)
        md.append(f"| {n} annual s.d. (K) | {a}-{b} | {d['rc3']:.3f} | {d['T3']:.3f} | - | {d['ratio']:.2f} [{d['ci90'][0]:.2f}, {d['ci90'][1]:.2f}] |")
    for w in HIST:
        q = {g: out["nino34"][f"{g}_{w[0]}_{w[1]}"] for g in G}
        md.append(f"| Nino3.4 monthly s.d. (K) | {w[0]}-{w[1]} | {f(q['rc3']['sd'])} | {f(q['T3']['sd'])} | {f(q['0101']['sd'])} | {q['rc3']['sd']['mean'] / q['T3']['sd']['mean']:.2f} |")
        md.append(f"| 2-3 yr share of 2-7 yr power; peak (yr) | {w[0]}-{w[1]} | " + " | ".join(f"{q[g]['spectrum']['share_2_3yr_of_2_7yr']:.2f}; {q[g]['spectrum']['peak_period_yr']:.1f}" for g in ("rc3", "T3", "0101")) + " | |")
    for mon in ("Sep", "Mar"):
        for w in wins:
            q = {g: out["ice"].get(f"{mon}_{w[0]}_{w[1]}_{g}", {}) for g in G}
            for x, u in (("mean", "1e6 km2"), ("trend", "1e6 km2/dec")):
                md.append(f"| NH ice area {mon} {x} ({u}) | {w[0]}-{w[1]} | " + " | ".join(f(q[g].get(x)) for g in ("rc3", "T3", "0101")) + " | |")
    for k, d in out["ohu"].items():
        n, a, b = k.rsplit("_", 2)
        md.append(f"| heat uptake {n} (W m-2) | {a}-{b} | {f(d['rc3'])} | - | {d['0101']:.3f} | {d['ratio']:.2f} of 0101 |")
    for w, q in out["budget"].items():
        for k, d in q.items():
            md.append(f"| {k} | {w.replace('_', '-')} | {f(d['rc3'])} | {f(d.get('T3'))} | {d['0101']:.3f} | |")
    open(f"{E.OUTROOT}/periods_{s}.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    if bad:
        sys.exit(f"KNOWN ANSWERS FAILED: {bad}")


if __name__ == "__main__":
    main()
