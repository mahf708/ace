"""Gate G4 on the hindcasts: scan an S2D set for the eddy-collapse regime (port of O/scripts/s2d_skill/collapse_scan.py,
11-25; rule unchanged). Global-mean monthly |wind stress| per member and lead (cos-lat weights); a member is flagged
when its leads 13-24 mean |tau| is below 0.75 x the median, per lead, over all members of all starts of the same start
month in the set; onset lead = first lead from which |tau| stays < 0.75 x that median.

    python -I eval/s2d/collapse_scan.py eval/s2d/runs/<set> [--out eval/s2d/skill/<set>/collapse_scan.json] [--partial]
Port changes: run dirs eval/s2d/runs/<set>/<ym> with DONE (or the old <set>/done/<ym>); result returned/written per set;
--partial scans whatever starts have output (fewer than 24 leads: the 13-24 window is NaN, nothing is flagged).
"""
import argparse
import json
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import assemble as A  # noqa: E402


def tau(f):
    with xr.open_dataset(f) as a:
        n = A.complete_leads(a)
        t = np.hypot(a.TAUX.isel(time=slice(0, n)).values, a.TAUY.isel(time=slice(0, n)).values)  # (sample, time, lat, lon)
        w = np.cos(np.deg2rad(a.lat.values))[None, None, :, None] * np.ones_like(t[:1, :1])
    m = np.isfinite(t)
    out = (np.where(m, t, 0) * w).sum((2, 3)) / (m * w).sum((2, 3))  # (sample, lead)
    return A._padlead(out, n)


def scan(base, partial=False) -> dict:
    base = os.path.abspath(base)
    starts = sorted(s for s in os.listdir(base) if s.isdigit() and len(s) == 6
                    and os.path.exists(f"{base}/{s}/atmosphere/monthly_mean_predictions.nc")
                    and (partial or A.done(base, s)))
    T = {s: tau(f"{base}/{s}/atmosphere/monthly_mean_predictions.nc")[:, :24] for s in starts}
    res = {"n_starts": len(starts), "flagged": {}}
    for sm in ("05", "11"):
        ss = [s for s in starts if s.endswith(sm)]
        if not ss:
            continue
        med = np.median(np.concatenate([T[s] for s in ss]), axis=0)  # per lead, over all members of all starts
        for s in ss:
            r = T[s] / med
            for m in range(r.shape[0]):
                if r[m, 12:24].mean() < 0.75:
                    below = r[m] < 0.75
                    k = next((i for i in range(24) if below[i:].all()), None)
                    res["flagged"].setdefault(s, []).append({"member": m, "ratio_13_24": round(float(r[m, 12:24].mean()), 2),
                                                            "onset_lead": None if k is None else k + 1})
        v = float(min((T[s] / med)[:, 12:24].mean(1).min() for s in ss))
        res[f"min_member_ratio_13_24_{sm}"] = round(v, 3) if np.isfinite(v) else None
    res["n_flagged_members"] = sum(len(v) for v in res["flagged"].values())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base")
    ap.add_argument("--out", default=None)
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    with np.errstate(invalid="ignore", divide="ignore"):
        res = scan(a.base, a.partial)
    print(os.path.basename(a.base), res["n_starts"], "starts;", res["n_flagged_members"], "flagged:",
          {s: [(d["member"], d["ratio_13_24"], d["onset_lead"]) for d in v] for s, v in res["flagged"].items()})
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
