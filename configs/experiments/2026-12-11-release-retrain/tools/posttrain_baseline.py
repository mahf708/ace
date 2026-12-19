#!/usr/bin/env python3
"""Damping and CO2-response baseline of every scored atmosphere, for judging post-training fixes (notes/POSTTRAIN-BASELINE.md).

    python3 tools/posttrain_baseline.py      (reads eval/results/{co2,gates}-a*.json only; no model output; seconds)
Writes notes/posttrain-baseline.tsv (all atmospheres, full precision) and rewrites the block between the GENERATED markers of
notes/POSTTRAIN-BASELINE.md (selected systems + spread). Missing tests are left blank, never filled in; a CO2 step in which
a run became unstable shows 'unstable'.
"""
import glob, json, math, os, re, statistics as st
from datetime import datetime

HERE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RES, MD, TSV = f"{HERE}/eval/results", f"{HERE}/notes/POSTTRAIN-BASELINE.md", f"{HERE}/notes/posttrain-baseline.tsv"
A, B = "<!-- GENERATED BEGIN -->", "<!-- GENERATED END -->"


def get(o, *ks):
    for k in ks:
        if not isinstance(o, dict) or k not in o:
            return None
        o = o[k]
    return o


def load(p):
    return json.load(open(p)) if os.path.exists(p) else {}


COLS = [("damp1K", "gates", ("probe", "damping")), ("damp1K_toa", "gates", ("probe", "toa")), ("damp1K_t2m", "gates", ("probe", "t2m_per_k")),
        ("L6_day1", "gates", ("l6", "day1")), ("L6_day10", "gates", ("l6", "day10"))]
for k in ("damping", "toa", "FLUT", "t2m_land", "t2m_ocn", "t2m_glob", "pr_pct_per_K", "UT_amp_glob"):
    COLS.append((f"p4K_{k}", "co2", ("p4k", k)))
for r in ("x0p5", "x1p25", "x1p5", "x2", "x4"):
    for k in ("ntoa", "ntoa_se", "t2m_land", "t2m_land_se", "marine", "lw"):
        COLS.append((f"erf_{r}_{k}", "co2", ("erf", "rungs", r, k)))
for r in ("co2x1.2", "co2x2", "co2x4", "sst1"):
    for k in ("day1", "d1_3", "d8_14", "d46_60"):
        COLS.append((f"step_{r}_{k}", "co2", ("step", "arms", r, k)))
        COLS.append((f"step_{r}_{k}_se", "co2", ("step", "arms", r, f"{k}_se")))
for k in ("hist", "held", "held_kept"):
    COLS.append((f"aimip_W40_land_{k}", "co2", ("aimip", "windows", "W40", "land", k)))


def row(tag):
    d = {"co2": load(f"{RES}/co2-{tag}.json"), "gates": load(f"{RES}/gates-{tag}.json")}
    out = {"atm": tag, "checkpoint": os.path.relpath(d["co2"].get("checkpoint") or d["gates"].get("checkpoint") or HERE, HERE)}
    for name, src, path in COLS:
        v = get(d[src], *path)
        out[name] = v[0] if isinstance(v, list) else v   # p4k: [mean, min, max]
    for r in ("x0p5", "x1p25", "x1p5", "x2", "x4"):   # a run that became unstable is no forcing: mark it, never average it
        t = [get(d["co2"], "erf", "rungs", r, k) for k in ("t2m", "t2m_land")]
        if any(v is not None and (not math.isfinite(v) or abs(v) > 15) for v in t):
            for k in out:
                if k.startswith(f"erf_{r}_"):
                    out[k] = None
            out["unstable"] = " ".join(filter(None, [out.get("unstable"), r]))
    for r in ("x1p25", "x1p5"):
        a, b = out[f"erf_{r}_t2m_land"], out[f"erf_{r}_ntoa"]
        out[f"land_per_erf_{r}"] = a / b if a is not None and b else None
    out["unstable"] = out.pop("unstable", None)   # last column
    return out


tags = sorted({re.match(r"(?:co2|gates)-(a\w+)\.json$", os.path.basename(p))[1] for p in glob.glob(f"{RES}/co2-a*.json") + glob.glob(f"{RES}/gates-a*.json")
               if re.match(r"(?:co2|gates)-(a\w+)\.json$", os.path.basename(p))})
rows = {t: row(t) for t in tags}
keys = list(next(iter(rows.values())))
with open(TSV, "w") as f:
    f.write("\t".join(keys) + "\n")
    for t in tags:
        f.write("\t".join("" if rows[t][k] is None else (repr(rows[t][k]) if isinstance(rows[t][k], float) else str(rows[t][k])) for k in keys) + "\n")

SEL = [("arc3", "rc3"), ("axS1e4", "**rc4**"), ("axS2e4", "rc4 recipe s200"), ("axS3e4", "rc4 recipe s300"), ("axS4e4", "rc4 recipe s400"), ("axS5e4", "rc4 recipe s500"),
       ("axN1e2", "shared ocean noise s100 e2"), ("abD2e4", "a3e6 CFT vs De50 s200"), ("abS4e2", "a3e6 CFT vs Se50 s400 e2"), ("a2m3e6", "rc4 parent, un-tuned"), ("a2m5e6", "other 2-member seed, un-tuned"),
       ("a3e6", "3-member, un-tuned"), ("a1e6", "3-member, un-tuned"), ("a2e6", "3-member, un-tuned"), ("a4e6", "3-member, un-tuned"), ("a5e6", "3-member, un-tuned")]
SHOW = [("damp ±1K", "damp1K", 2), ("damp +4K", "p4K_damping", 2), ("net TOA +4K", "p4K_toa", 2), ("land T2m +4K (K/K)", "p4K_t2m_land", 2), ("L6 day 1 (K)", "L6_day1", 3), ("ERF x1.25", "erf_x1p25_ntoa", 2), ("ERF x1.5", "erf_x1p5_ntoa", 2),
        ("ERF x4", "erf_x4_ntoa", 2), ("land/ERF x1.25", "land_per_erf_x1p25", 3), ("x1.2 d1-3", "step_co2x1.2_d1_3", 3), ("x1.2 d8-14", "step_co2x1.2_d8_14", 3), ("x4 d1-3", "step_co2x4_d1_3", 3), ("held share", "aimip_W40_land_held_kept", 2)]
fm = lambda v, n: "" if v is None else f"{v:.{n}f}"
L = [f"Written {datetime.now():%Y-%m-%d %H:%M} by tools/posttrain_baseline.py from {len(tags)} atmospheres. Blank = not run or not scored. Full precision: notes/posttrain-baseline.tsv.", "",
     "| atmosphere | what | " + " | ".join(h for h, _, _ in SHOW) + " |", "|" + "---|" * (len(SHOW) + 2)]
empty = {k: None for k in keys}
for t, d in SEL:
    L.append(f"| {t} | {d} | " + " | ".join(("unstable" if any(f"_{u}" in k and "erf" in k for u in (rows.get(t, empty)["unstable"] or "").split()) else fm(rows.get(t, empty)[k], n)) for _, k, n in SHOW) + " |")
ref = {"damp +4K": "1.93", "net TOA +4K": "1.85", "land T2m +4K (K/K)": "1.38", "ERF x1.25": "1.84", "ERF x1.5": "3.15", "ERF x4": "~6.3 (estimate)", "land/ERF x1.25": "0.144"}
L.append("| E3SM v3 | reference (see section 3) | " + " | ".join(ref.get(h, "none") for h, _, _ in SHOW) + " |")
fam = [rows[t] for t in ("axS1e4", "axS2e4", "axS3e4", "axS4e4", "axS5e4") if t in rows]
def spread(k, n):
    v = [r[k] for r in fam if r[k] is not None]
    return f"{st.stdev(v):.{n+1}f} (n={len(v)})" if len(v) >= 3 else ""
L.append("| | **seed SD, rc4 recipe** (5 CFT seeds, one parent) | " + " | ".join(spread(k, n) for _, k, n in SHOW) + " |")
if os.path.exists(MD):
    s = open(MD).read()
    i, j = s.index(A) + len(A), s.index(B)
    open(MD, "w").write(s[:i] + "\n" + "\n".join(L) + "\n" + s[j:])
print("\n".join(L))
