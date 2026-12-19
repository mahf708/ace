#!/usr/bin/env python3
"""Annual piClim-histall-type series, E3SM v3 and rc3's atmosphere, all relative to preindustrial at preindustrial SST.
E3SM: piClim-{histall,histGHG} members minus the time mean of the piClim control with the same sea ice initial state. histall and the
older control start sea ice from the model default (config_initial_condition_type = cice_default); histGHG and the current control
(piClim-control-iceini) start it from a piControl restart. The two controls differ by 5 K over the Arctic Ocean, 0.24 K in the global
mean and 0.11 W m-2; against the matching control histall starts at zero in 1850-1879 (ref/piclim-control-default-ice, from HPSS
/home/k/kaizhang/E3SM/E3SMv3/v3.LR.piClim-control_old).
rc3 (CO2 only): 1850f start (1850-1978) = hist - held, held at 284.317 ppm, paired by SST year. 1940f/1945f starts = hist - held
(CO2 held at its start-year value) + offset, where offset = mean(held - 1850f held) over the shared years to 1978, 2-seed means.
The constant offset puts them on the preindustrial baseline without the unpaired SST noise of erf_histall.py after 1978.
Land = LANDFRAC >= 0.5 north of 60S. Writes eval/diag/out/manuscript/pichist_series.{csv,json}.
Optional arguments: atmosphere token (default arc3 = rc3) and label; another atmosphere writes pichist_series-<token>.{csv,json} from the starts it has."""
import csv, glob, json, os, sys
import netCDF4 as nc
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig05_pichist as P  # noqa: E402

TOK, LAB = (sys.argv[1:] + ["arc3", "rc3"][len(sys.argv) - 1:])[:2]
SFX = "" if TOK == "arc3" else f"-{TOK}"
STARTS = {s: y for s, y in P.STARTS.items() if os.path.exists(f"{os.path.dirname(os.path.abspath(__file__))}/../../configs/co2-pichist{s}-{TOK}-hist-s1.yaml")}
_, wl, wg = P.landmask()
K = ("N", "land", "glob")
runs = {(st, a, s): P.ace_run(f"co2-pichist{st}-{TOK}-{a}-{s}", wl, wg) for st in STARTS for a in ("hist", "held") for s in P.SEEDS}
rows, off = [], {}
ctl = {k: np.mean([runs["1850f", "held", s][k] for s in P.SEEDS], 0) for k in K}
for st, y0 in STARTS.items():
    o = dict.fromkeys(K, 0.0)
    if st != "1850f":
        i0 = y0 - 1850
        n = len(ctl["N"]) - i0
        for k in K:
            o[k] = float(np.mean([runs[st, "held", s][k][:n] - ctl[k][i0:] for s in P.SEEDS]))
        off[st] = o
    for s in P.SEEDS:
        h, c = runs[st, "hist", s], runs[st, "held", s]
        for i in range(len(h["N"])):
            rows.append([LAB, "CO2", f"{st}-{s}", y0 + i] + [h[k][i] - c[k][i] + o[k] for k in K])
E = P.e3sm()
_, gc = P.e3sm_glb("piClim-control", "TREFHT")


def control_offset():
    """Default-ice control minus the current control: net TOA, land T2m, global T2m (time means)."""
    old = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../ref/piclim-control-default-ice/post/atm")

    def g(v):
        with nc.Dataset(glob.glob(f"{old}/glb/ts/monthly/50yr/{v}_*.nc")[0]) as d:
            return float(np.asarray(d[v][:, 0], float).mean())
    new = {v: float(P.e3sm_glb("piClim-control", v)[1].mean()) for v in ("FSNT", "FLNT", "TREFHT")}
    m = []
    for f in (glob.glob(f"{old}/180x360_aave/ts/monthly/50yr/TREFHT_*")[0], glob.glob(f"{P.B}/piClim-control/post/atm/180x360_aave/ts/monthly/*/TREFHT_*")[0]):
        with nc.Dataset(f) as d:
            m.append(float((np.asarray(d["TREFHT"][:], float).mean(0) * wl).sum() / wl.sum()))
    return {"N": g("FSNT") - g("FLNT") - new["FSNT"] + new["FLNT"], "land": m[0] - m[1], "glob": g("TREFHT") - new["TREFHT"]}


CTL = {"histall": control_offset(), "histGHG": dict.fromkeys(K, 0.0)}
print("control offset for histall", CTL["histall"])
for e, x in E.items():
    for m, N, L in zip(P.EXPS[e], x["N_members"], x["land_members"]):
        yg, g = P.e3sm_glb(f"piClim-{e}_{m}", "TREFHT")
        G = dict(zip(yg.tolist(), g - gc.mean() if len(gc) else g * np.nan))
        for y, a, b in zip(x["years"], N, L):
            c = CTL[e]
            rows.append(["E3SMv3", e, m, int(y), a - c["N"], b - c["land"], G.get(int(y), np.nan) - c["glob"]])
with open(f"{P.F.OUT}/pichist_series{SFX}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "forcing", "run", "year", "erf_wm2", "land_t2m_K", "global_t2m_K"])
    w.writerows([r[:4] + [f"{v:.4f}" for v in r[4:]] for r in rows])
S = {"offsets": off, "histall_control_offset": CTL["histall"]}
for a, b in ((1979, 2014), (1950, 2014), (1950, 1978), (1995, 2014), (1850, 1879)):
    for key in ((LAB, "CO2"), ("E3SMv3", "histall"), ("E3SMv3", "histGHG")):
        out = {}
        for run in sorted({r[2] for r in rows if tuple(r[:2]) == key}):
            d = np.array([r[3:] for r in rows if tuple(r[:2]) == key and r[2] == run], float)
            d = d[(d[:, 0] >= a) & (d[:, 0] <= b)]
            if len(d) == b - a + 1:
                out[run] = {k: [float(d[:, j].mean()), float(np.polyfit(d[:, 0], d[:, j], 1)[0] * 10)] for j, k in enumerate(K, 1)}
        S[f"{a}-{b} {key[1]}"] = out
        if out:
            print(a, b, key, len(out), {k: np.round(np.mean([v[k] for v in out.values()], 0), 3).tolist() for k in K})
json.dump(S, open(f"{P.F.OUT}/pichist_series{SFX}.json", "w"), indent=1)
print("offsets", off)
for key in sorted({tuple(r[:3]) for r in rows}):
    y = [r[3] for r in rows if tuple(r[:3]) == key]
    print(key, min(y), max(y), len(y))
