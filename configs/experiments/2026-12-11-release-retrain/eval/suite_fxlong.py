"""Long prescribed-SST runs of the rc3 atmosphere (EXPLORATORY), two seeds each.

  amiphist  E3SM 0101 SST, ice and CO2, 1940-2063: emulator and E3SM trends over the same surface
  fx1pct    piControl SST and ice, CO2 +1 %/yr for 129 years, minus the held-CO2 runs of the same seeds: net TOA and land
            warming against CO2 (E3SM has no such run)

  python -I eval/suite_fxlong.py      -> eval/results/suite-fxlong.{json,md}     (CPU node)
"""
import json
import os

import numpy as np
import xarray as xr

E = os.path.dirname(os.path.abspath(__file__))
RUNS = f"{E}/runs"
INP = "/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc"
PER = ((1940, 1978), (1979, 2014), (2015, 2063), (2015, 2039), (2040, 2063))


def yearly(run, what):
    """Area means per complete year: global and land T2m (K), precipitation (mm/day), net TOA (W m-2)."""
    d = xr.open_dataset(f"{RUNS}/{run}/monthly_mean_{what}.nc").isel(sample=0)
    with xr.open_dataset(INP) as f:
        n = next(v for v in f.data_vars if v.upper() == "LANDFRAC")
        lf = np.asarray(f[n][0], float)
    a = np.cos(np.deg2rad(d.lat.values))[:, None] * np.ones(d.lon.size)
    yr = np.array([t.year for t in d.valid_time.values])
    mo = np.array([t.month for t in d.valid_time.values])
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[mo - 1]
    s = {}
    for k, v, sc in (("t2m", "Tat2m", 1), ("pr", "surface_precipitation_rate", 86400)):
        if v in d:
            x = d[v].values.astype(float) * sc
            s[k] = (x * a).sum((1, 2)) / a.sum()
            s[k + "_land"] = (x * a * lf).sum((1, 2)) / (a * lf).sum()
    need = ("FSUTOA", "FLUT")
    if all(v in d for v in need):
        s["up"] = sum((d[v].values.astype(float) * a).sum((1, 2)) / a.sum() for v in need)
    ys = [y for y in np.unique(yr) if (yr == y).sum() == 12 and sorted(mo[yr == y]) == list(range(1, 13))]
    return np.array(ys), {k: np.array([np.average(v[yr == y], weights=days[yr == y]) for y in ys]) for k, v in s.items()}


def trend(y, x, p):
    g = (y >= p[0]) & (y <= p[1])
    return 10 * float(np.polyfit(y[g], x[g], 1)[0])


def main():
    res = {"amiphist": {}, "fx1pct": {}}
    em = [yearly(f"suite-amiphist-arc3-s{s}", "predictions") for s in (1, 2)]
    e3 = yearly("suite-amiphist-arc3-s1", "target")
    md = ["# rc3 atmosphere, long prescribed-SST runs (exploratory)", "", "Scorer eval/suite_fxlong.py; two seeds in brackets.",
          "", "## E3SM 0101 SST, ice and CO2, 1940-2063: trends per decade", "",
          "| quantity | period | emulator | E3SM | ratio |", "|---|---|---|---|---|"]
    for k, u in (("t2m", "global T2m (K)"), ("t2m_land", "land T2m (K)"), ("pr", "global precipitation (mm/day)"),
                 ("pr_land", "land precipitation (mm/day)"), ("up", "outgoing SW + LW at top (W m-2)")):
        for p in PER:
            a, b = [trend(y, x[k], p) for y, x in em], trend(e3[0], e3[1][k], p)
            res["amiphist"][f"{k} {p[0]}-{p[1]}"] = {"emulator": a, "e3sm": b}
            md.append(f"| {u} | {p[0]}-{p[1]} | {np.mean(a):+.4f} [{a[0]:+.4f}, {a[1]:+.4f}] | {b:+.4f} | "
                      f"{np.mean(a) / b:.2f} |")
    y = e3[0]
    for k in ("t2m", "t2m_land", "pr"):
        m = np.mean([x[k] for _, x in em], 0)
        g = (y >= 1979) & (y <= 2014)
        res["amiphist"][f"bias_1979_2014_{k}"] = float((m - e3[1][k])[g].mean())
    hi = [yearly(f"suite-fx1pct-arc3-s{s}", "predictions") for s in (1, 2)]
    he = [yearly(f"co2-pichist1850f-arc3-held-s{s}", "predictions") for s in (1, 2)]
    md += ["", "## piControl SST, CO2 +1 %/yr minus held CO2", "",
           "| years | CO2 (x start) | net TOA (W m-2) | per doubling | land T2m (K) | per doubling | precipitation (mm/day) |",
           "|---|---|---|---|---|---|---|"]
    for a, b in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70), (71, 80), (81, 100), (101, 120)):
        v = {"toa": [], "land": [], "pr": []}
        for (yh, h), (yc, c) in zip(hi, he):
            n = min(yh.size, yc.size)
            i = np.arange(a - 1, min(b, yh.size))
            # held control: the same year where it exists, otherwise its mean
            cc = {k: (c[k][i] if i[-1] < yc.size else np.full(i.size, c[k].mean())) for k in c}
            v["toa"].append(-(h["up"][i] - cc["up"]).mean())
            v["land"].append((h["t2m_land"][i] - cc["t2m_land"]).mean())
            v["pr"].append((h["pr"][i] - cc["pr"]).mean())
            del n
        x = 1.01 ** (0.5 * (a + b) - 0.5)
        l2 = np.log2(x)
        res["fx1pct"][f"{a}-{b}"] = {"co2_factor": x, **v, "toa_per_doubling": float(np.mean(v["toa"]) / l2)}
        md.append(f"| {a}-{b} | {x:.2f} | {np.mean(v['toa']):+.2f} [{v['toa'][0]:+.2f}, {v['toa'][1]:+.2f}] | "
                  f"{np.mean(v['toa']) / l2:.2f} | {np.mean(v['land']):+.2f} [{v['land'][0]:+.2f}, {v['land'][1]:+.2f}] | "
                  f"{np.mean(v['land']) / l2:.2f} | {np.mean(v['pr']):+.4f} |")
    res["years"] = {"fx1pct": [int(hi[0][0][0]), int(hi[0][0][-1])], "held": [int(he[0][0][0]), int(he[0][0][-1])]}
    md += ["", f"Model years: {res['years']}"]
    with open(f"{E}/results/suite-fxlong.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(f"{E}/results/suite-fxlong.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
