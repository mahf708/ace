"""±1 K damping with several noise seeds per atmosphere vs +4 K damping (notes/POSTTRAIN-BASELINE.md sections 5-7). Reads finished runs only.
Seed 950 = sstprobe-<atm>, 951-954 = sstprobe-<atm>n<seed>. Writes eval/results/probe-seeds.json."""
import json, os, statistics as st, sys
E = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"); sys.path.insert(0, E)
import co2, gates  # noqa: E402
out = {}
for a in ("arc3", "axS1e4", "axS2e4", "a2m3e6", "a2m5e6"):
    d = {}
    for s in range(950, 955):
        tag = a if s == 950 else f"{a}n{s}"
        if all(os.path.exists(f"{E}/runs/sstprobe-{tag}-{x}/DONE") for x in ("p0", "p1", "m1")):
            v = gates.sstprobe(tag, f"{E}/runs", False).get("damping")
            if v is not None: d[s] = v
    per = []
    for s in (1, 2, 3, 4):
        r = [f"{E}/runs/co2-p4k-{a}-{p}-s{s}" for p in ("p4", "p0")]
        if all(os.path.exists(f"{x}/DONE") for x in r): per.append(co2._p4k_response(*(co2._p4k_stats(x, False) for x in r), 4.0))
    m = lambda k: st.mean(p[k] for p in per) if per else None
    v = list(d.values())
    out[a] = {"pm1K": d, "pm1K_mean": st.mean(v) if v else None, "pm1K_sd": st.stdev(v) if len(v) > 1 else None, "p4K_n": len(per), "p4K_damping": m("damping"),
              "p4K_seeds": [p["damping"] for p in per], "p4K_toa": m("toa"), "p4K_olr": m("FLUT"), "p4K_t2m_land": m("t2m_land"), "p4K_t2m_ocn": m("t2m_ocn")}
    o = out[a]; f = lambda x: "-" if x is None else f"{x:.3f}"
    print(a, "±1K", {s: round(x, 2) for s, x in d.items()}, "mean", f(o["pm1K_mean"]), "sd", f(o["pm1K_sd"]), "| +4K", f(o["p4K_damping"]), [round(x, 2) for x in o["p4K_seeds"]],
          "toa", f(o["p4K_toa"]), "olr", f(o["p4K_olr"]), "land", f(o["p4K_t2m_land"]), "ocn", f(o["p4K_t2m_ocn"]))
json.dump(out, open(f"{E}/results/probe-seeds.json", "w"), indent=1)
