"""Score a mini-S2D set (eval/s2d/make_mini.py), reduce it to one indices file and delete its raw run dirs.

    python -I eval/s2d/score_mini.py SYSTEM [--ref rc3] [--keep-raw] [--partial] [--runs-dir D]
    -> eval/s2d/mini/<SYSTEM>/nino34.nc (kept; committed-size: ~2 KB) + eval/results/mini-s2d-<SYSTEM>.{json,md}

Steps: (1) per start, Nino3.4 from ocean/monthly_mean_predictions.nc `sst` exactly as eval/s2d/assemble.py (5S-5N,
190-240E, cos(lat) weights over ocean cells; lead k = monthly mean k of the run, leads 1-12 complete) -> nino34.nc
(init x lead x member, with the per-start GPU seconds and footprint); (2) scores vs HadISST Nino3.4 (ref/s2d-baseline/
data/obs.nc, the full pipeline's file) as eval/s2d/s2d_gates.py obs_scores does: anomalies about the mean over the
scored starts per lead (in-sample; `_cv` = leave-one-start-out), ACC of the ensemble mean per lead, window = mean of
the per-lead ACCs (L1-3, L4-9), spread/skill = spread / RMSE x sqrt((m+1)/m) (median L3-12 as G2, and mean L4-9);
(3) paired difference vs REF's mini set (default rc3) on the same starts: bootstrap over starts (1000 draws, seed
20261212, the bar3 draws of s2d_gates.py): point diff, 95 % interval, one-sided 90 % lower bound, P(diff >= -0.02);
(4) when SYSTEM has a complete full S2D set (eval/s2d/skill/<SYSTEM>/hindcast_emu.nc), the same scores on that set
restricted to the 12 starts (members 0-2 and all 10) and the full 36-start May value (validation of the mini design);
(5) unless --keep-raw (or --partial), deletes the run dirs' contents except DONE and timing.txt (so a re-queued task
does not re-run them), only under eval/s2d/mini/runs/<SYSTEM>/.
Deviations from the full pipeline: 12 starts instead of 36 scored May starts (1980-2015), 3 members instead of 10,
leads 1-12 only (the obs validity check needs 12 verification months + the pre-init month, not 24), no W4 CV /
drift correction beyond the in-sample/leave-one-out climatology (Pearson ACC is invariant to the in-sample climatology,
so the in-sample ACC is exactly the full pipeline's on the same starts and members).
"""
import argparse
import datetime as dt
import glob
import json
import os
import shutil
import sys

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import make_mini as MM  # noqa: E402
import skillcommon as SC  # noqa: E402
import skillmetrics as M  # noqa: E402

RESULTS = f"{SC.EVAL}/results"
NLEAD = MM.MONTHS
BOOT = {"nboot": 1000, "seed": 20261212, "margin": -0.02}  # = s2d_gates.BAR3
WIN = {"1-3": (1, 3), "4-9": (4, 9)}


def r4(x):
    a = np.asarray(x, float)
    if a.ndim == 0:
        return None if not np.isfinite(a) else round(float(a), 4)
    return [None if not np.isfinite(v) else round(float(v), 4) for v in a]


# ------------------------------------------------------------------------------------------------- assemble/reduce
def nino34_of_run(run):
    """(member, lead) Nino3.4 of one run, as eval/s2d/assemble.py _one()."""
    with xr.open_dataset(f"{run}/ocean/monthly_mean_predictions.nc") as o:
        nl = min(NLEAD, o.sizes["time"] - 1)
        sst = o.sst.isel(time=slice(0, nl))
        olon = sst.lon.values % 360
        box = ((np.abs(sst.lat.values) <= 5)[:, None] & ((olon >= 190) & (olon <= 240))[None, :])
        w = np.cos(np.deg2rad(sst.lat.values))[:, None] * box
        v = sst.values.astype(np.float64)
    m = np.isfinite(v) & (w > 0)
    nino = (np.where(m, v, 0) * w).sum((-2, -1)) / (m * w).sum((-2, -1))
    if nl < NLEAD:
        nino = np.concatenate([nino, np.full((nino.shape[0], NLEAD - nl), np.nan)], 1)
    return nino


def _timing(run):
    p = f"{run}/timing.txt"
    if not os.path.exists(p):
        return np.nan
    last = [ln for ln in open(p) if "rc=0" in ln]
    return float(last[-1].split("seconds=")[1].split()[0]) if last else np.nan


def _du(run):
    p = f"{run}/BYTES_BEFORE_CLEAN"
    before = float(open(p).read().strip()) if os.path.exists(p) else np.nan
    now = sum(os.path.getsize(f) for f in glob.glob(f"{run}/**", recursive=True) if os.path.isfile(f))
    return before, float(now)


def reduce(system, runs_dir, partial):
    base = f"{runs_dir}/{system}"
    x = np.full((len(MM.STARTS), NLEAD, MM.N_MEMBERS), np.nan)
    secs, before, after, ok = [np.full(len(MM.STARTS), np.nan) for _ in range(3)] + [np.zeros(len(MM.STARTS), bool)]
    for i, ym in enumerate(MM.STARTS):
        run = f"{base}/{ym}"
        f = f"{run}/ocean/monthly_mean_predictions.nc"
        if not (os.path.exists(f) and (os.path.exists(f"{run}/DONE") or partial)):
            continue
        n = nino34_of_run(run)
        x[i, :, :n.shape[0]] = n.T
        ok[i] = True
        secs[i] = _timing(run)
        before[i], after[i] = _du(run)
    missing = [s for s, k in zip(MM.STARTS, ok) if not k]
    if missing and not partial:
        sys.exit(f"{system}: not done: {missing} (run the task, or --partial)")
    ym_ = np.array([int(s[:4]) * 12 + int(s[4:]) - 1 for s in MM.STARTS])
    ds = xr.Dataset(
        {"nino34": (("init", "lead", "member"), x), "gpu_seconds": (("init",), secs),
         "bytes_run_before_janitor": (("init",), before), "bytes_run_at_scoring": (("init",), after)},
        coords={"init": MM.STARTS, "init_ym": ("init", ym_), "init_year": ("init", ym_ // 12),
                "init_month": ("init", ym_ % 12 + 1), "lead": np.arange(1, NLEAD + 1), "member": np.arange(MM.N_MEMBERS)},
        attrs={"system": system, "source": base, "written": dt.datetime.now().isoformat(timespec="seconds"),
               "nino34": "ocean sst, cos-lat weights over ocean cells 5S-5N 190-240E (eval/s2d/assemble.py)",
               "design": f"{len(MM.STARTS)} May starts {MM.STARTS[0][:4]}-{MM.STARTS[-1][:4]} every 3 yr, "
                         f"{MM.N_MEMBERS} members (IC samples 0-2), {NLEAD} months (eval/s2d/make_mini.py)",
               "partial": int(partial)})
    ds["nino34"].attrs["units"] = "K"
    return ds


# ------------------------------------------------------------------------------------------------- scores
def _anom(x, cv=False):
    """= s2d_gates._anom: (init, lead[, member]) anomalies about the mean over starts (and members); cv: leave one out."""
    if x.ndim == 3:
        if not cv:
            return x - np.nanmean(x, axis=(0, 2), keepdims=True)
        n = np.isfinite(x).sum(0, keepdims=True).sum(2, keepdims=True)
        s = np.nansum(np.nansum(x, 0, keepdims=True), 2, keepdims=True)
        si, ni = np.nansum(x, 2, keepdims=True), np.isfinite(x).sum(2, keepdims=True)
        return x - (s - si) / (n - ni)
    if not cv:
        return x - np.nanmean(x, 0, keepdims=True)
    n = np.isfinite(x).sum(0, keepdims=True)
    return x - (np.nansum(x, 0, keepdims=True) - np.nan_to_num(x)) / (n - 1)


def _corr(f, o, axis=0):
    fc, oc = f - f.mean(axis, keepdims=True), o - o.mean(axis, keepdims=True)
    return (fc * oc).sum(axis) / np.sqrt((fc ** 2).sum(axis) * (oc ** 2).sum(axis))


def obs_for(init_ym):
    obs = xr.open_dataset(f"{SC.DATA}/obs.nc")["nino34_hadisst"]
    leads = np.arange(1, NLEAD + 1)
    ok = M.valid_inits(obs, init_ym, leads)
    ob = M.align(obs, init_ym, leads).values.astype(np.float64) + 273.15  # HadISST degC
    return ok, ob


def scores(x, init_ym):
    """x (init, lead, member) for May starts. In-sample and cv scores vs HadISST, as s2d_gates.obs_scores."""
    ok, ob = obs_for(init_ym)
    ok &= np.isfinite(x).any(2).all(1)  # starts with an ensemble mean at every lead (201105 has 7 members)
    x, o = x[ok], ob[ok]
    m = np.isfinite(x).sum(2).mean()
    out = {"n": int(ok.sum()), "n_members": float(m), "starts_scored": [int(v // 12) for v in np.asarray(init_ym)[ok]],
           "bias": r4(np.nanmean(np.nanmean(x, 2) - o, 0))}
    keep = {}
    for tag, cv in (("", False), ("_cv", True)):
        xa = _anom(x, cv=cv)
        fa, oa = np.nanmean(xa, 2), _anom(o, cv=cv)
        acc = _corr(fa, oa)
        sp = np.sqrt(np.nanmean(np.nanvar(xa, 2, ddof=1), 0))
        rm = np.sqrt(np.nanmean((fa - oa) ** 2, 0))
        ssr = sp / rm * np.sqrt((m + 1) / m)
        out[f"acc{tag}"] = r4(acc)
        out[f"ssr{tag}"] = r4(ssr)
        for w, (a, b) in WIN.items():
            out[f"acc{tag}_L{w}"] = r4(acc[a - 1:b].mean())
        out[f"ssr{tag}_median_L3_12"] = r4(np.median(ssr[2:12]))
        out[f"ssr{tag}_L4_9"] = r4(ssr[3:9].mean())
        if not cv:  # spread about each member's own climatology: removes the member offsets that the shared seed
            # (101 at every start = the same noise sequence per member index at every start) makes persistent
            spm = np.sqrt(np.nanmean(np.nanvar(x - np.nanmean(x, 0, keepdims=True), 2, ddof=1), 0))
            ssrm = spm / rm * np.sqrt((m + 1) / m)
            out["ssr_memclim"] = r4(ssrm)
            out["ssr_memclim_median_L3_12"] = r4(np.median(ssrm[2:12]))
            out["ssr_memclim_L4_9"] = r4(ssrm[3:9].mean())
            out["member_offset_L4_9_K"] = r4(np.nanmean((x - np.nanmean(x, 2, keepdims=True))[:, 3:9], (0, 1)))
        keep[tag] = (fa, oa)
    return out, keep, ok


def paired(fc, fr, o):
    """Paired bootstrap over starts of the window-mean ACC difference (candidate - reference), s2d_gates.bar3 draws."""
    n = o.shape[0]
    idx = np.random.default_rng(BOOT["seed"]).integers(0, n, size=(BOOT["nboot"], n))
    res = {}
    for w, (a, b) in WIN.items():
        a -= 1
        f = lambda i: _corr(fc[i, a:b], o[i, a:b]).mean() - _corr(fr[i, a:b], o[i, a:b]).mean()  # noqa: E731
        d0 = f(np.arange(n))
        ds = np.array([f(i) for i in idx])
        ds = ds[np.isfinite(ds)]
        res[f"L{w}"] = {"diff": r4(d0), "lo95": r4(np.percentile(ds, 2.5)), "hi95": r4(np.percentile(ds, 97.5)),
                        "lower90": r4(np.percentile(ds, 10)), "p_diff_ge_m0.02": r4(np.mean(ds >= BOOT["margin"])),
                        "boot_sd": r4(ds.std()), "n_starts": int(n), "n_boot": int(len(ds))}
    return res


def full_set_check(system, mini):
    """The full S2D set of SYSTEM (if complete) on the mini starts: members 0-2 and all 10; and the 36-start value."""
    p = f"{HERE}/skill/{system}/hindcast_emu.nc"
    if not os.path.exists(p):
        return None
    d = xr.open_dataset(p)
    if int(d.attrs.get("partial", 0)) or int((d.n_members > 0).sum()) != d.sizes["init"]:
        return None
    sub = d.sel(init=MM.STARTS)
    full = sub.nino34.isel(lead=slice(0, NLEAD)).values.astype(np.float64)
    iym = sub.init_ym.values
    s3, k3, _ = scores(full[:, :, :MM.N_MEMBERS], iym)
    s10, k10, _ = scores(full, iym)
    may = d.isel(init=np.nonzero(d.init_month.values == 5)[0])
    s36, _, _ = scores(may.nino34.isel(lead=slice(0, NLEAD)).values.astype(np.float64), may.init_ym.values)
    out = {"file": p, "same_starts_members0_2": s3, "same_starts_all10": s10,
           "all_may_starts_leads1_12": {k: s36[k] for k in ("n", "acc_L1-3", "acc_L4-9", "ssr_median_L3_12")}}
    J = f"{RESULTS}/s2d-{system}.json"
    if os.path.exists(J):
        out["full_pipeline_insample_may_L4_9"] = json.load(open(J))["headline"]["insample_nino_L4_9"]["May"]
    em_mini = np.nanmean(mini, 2)
    em_full = np.nanmean(full[:, :, :MM.N_MEMBERS], 2)
    out["ensmean_rms_diff_mini_vs_full_members0_2_K"] = r4(np.sqrt(np.nanmean((em_mini - em_full) ** 2, 0)))
    _, k_m, _ = scores(mini, iym)
    out["paired_mini_minus_full_members0_2"] = paired(k_m[""][0], k3[""][0], k3[""][1])
    out["paired_mini_minus_full_all10"] = paired(k_m[""][0], k10[""][0], k10[""][1])
    return out


# ------------------------------------------------------------------------------------------------- delete raw
def delete_raw(system, runs_dir):
    root = os.path.realpath(MM.RUNS) + "/"
    base = os.path.realpath(f"{runs_dir}/{system}")
    if not (base + "/").startswith(root) or base + "/" == root:
        print(f"not deleting {base}: outside {root}")
        return 0
    freed = 0
    for ym in MM.STARTS:
        run = f"{base}/{ym}"
        if not os.path.isdir(run) or os.path.islink(run):
            continue
        for e in os.listdir(run):
            if e in ("DONE", "timing.txt"):
                continue
            p = f"{run}/{e}"
            assert os.path.realpath(p).startswith(root), p
            if os.path.isdir(p) and not os.path.islink(p):
                freed += sum(os.path.getsize(f) for f in glob.glob(f"{p}/**", recursive=True) if os.path.isfile(f))
                shutil.rmtree(p)
            else:
                freed += os.path.getsize(p) if os.path.isfile(p) else 0
                os.remove(p)
    print(f"deleted raw outputs under {base} ({freed / 1e6:.1f} MB; kept DONE + timing.txt per start)")
    return freed


def md(J):
    s = J["scores"]
    L = [f"# Mini-S2D {J['system']} ({J['written']})", "", J["design"], "",
         f"May Nino3.4 ACC vs HadISST (n={s['n']}, members {s['n_members']:g}): L1-3 {s['acc_L1-3']}, "
         f"L4-9 {s['acc_L4-9']} (cv {s['acc_cv_L4-9']}); spread/skill median L3-12 {s['ssr_median_L3_12']} "
         f"(about members' own climatology {s['ssr_memclim_median_L3_12']}), L4-9 {s['ssr_L4_9']}; member offsets "
         f"L4-9 {s['member_offset_L4_9_K']} K"]
    if J.get("paired_vs_ref"):
        for w, v in J["paired_vs_ref"].items():
            L.append(f"- {w} vs {J['reference']}: d {v['diff']:+.3f} [{v['lo95']:+.3f}, {v['hi95']:+.3f}], "
                     f"lower90 {v['lower90']:+.3f}, P(d>=-0.02) {v['p_diff_ge_m0.02']}")
    if J.get("full_set_check"):
        f = J["full_set_check"]
        L += ["", "Full set on the same 12 starts: members 0-2 L4-9 {} / all 10 {}; all 36 May starts (L4-9, leads "
              "1-12) {}; full-pipeline headline {}; spread/skill members 0-2 {} (own clim {}), all 10 {} (own clim {})".format(
                  f["same_starts_members0_2"]["acc_L4-9"],
                                                         f["same_starts_all10"]["acc_L4-9"],
                                                         f["all_may_starts_leads1_12"]["acc_L4-9"],
                  f.get("full_pipeline_insample_may_L4_9"),
                  f["same_starts_members0_2"]["ssr_median_L3_12"], f["same_starts_members0_2"]["ssr_memclim_median_L3_12"],
                  f["same_starts_all10"]["ssr_median_L3_12"], f["same_starts_all10"]["ssr_memclim_median_L3_12"]),
              "Mini minus full (members 0-2), L4-9: {}".format(f["paired_mini_minus_full_members0_2"]["L4-9"])]
    c = J["cost"]
    L += ["", f"Cost: {c['gpu_hours']} GPU-h ({c['gpu_seconds_per_start_mean']} s per start); footprint per start "
              f"{c['mb_per_start_before_janitor']} MB before the janitor, {c['mb_per_start_at_scoring']} MB at scoring; "
              f"kept {J['kept_bytes']} bytes."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system")
    ap.add_argument("--ref", default="rc3", help="reference mini set for the paired difference (default rc3)")
    ap.add_argument("--keep-raw", action="store_true", help="do not delete the run dirs after scoring")
    ap.add_argument("--partial", action="store_true", help="score whatever starts exist; never deletes")
    ap.add_argument("--runs-dir", default=MM.RUNS)
    a = ap.parse_args()
    out_dir = f"{MM.MINI}/{a.system}"
    nc = f"{out_dir}/nino34.nc"
    have_runs = any(os.path.exists(f"{a.runs_dir}/{a.system}/{s}/ocean/monthly_mean_predictions.nc") for s in MM.STARTS)
    if have_runs:
        ds = reduce(a.system, a.runs_dir, a.partial)
        os.makedirs(out_dir, exist_ok=True)
        ds.to_netcdf(nc + ".tmp")
        os.replace(nc + ".tmp", nc)
    elif os.path.exists(nc):
        print(f"no raw runs: re-scoring {nc}")
    else:
        sys.exit(f"no runs in {a.runs_dir}/{a.system} and no {nc}")
    ds = xr.open_dataset(nc).load()
    x, iym = ds.nino34.values, ds.init_ym.values
    s, k, ok = scores(x, iym)
    J = {"system": a.system, "written": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "design": ds.attrs["design"],
         "partial": bool(int(ds.attrs.get("partial", 0))), "indices_file": nc, "scores": s,
         "metric": "May-start Nino3.4 ACC of the ensemble mean vs HadISST, in-sample (cv = leave-one-start-out), "
                   "window = mean of per-lead ACCs (eval/s2d/score_mini.py)",
         "reference": a.ref if a.ref != a.system else None, "paired_vs_ref": None}
    rnc = f"{MM.MINI}/{a.ref}/nino34.nc"
    if a.ref != a.system and os.path.exists(rnc):
        r = xr.open_dataset(rnc).load()
        assert list(r.init.values) == list(ds.init.values)
        sr, kr, okr = scores(r.nino34.values, r.init_ym.values)
        both = ok & okr
        if both.sum() >= 3:
            sc, kc, _ = scores(x[both], iym[both])
            sr2, kr2, _ = scores(r.nino34.values[both], iym[both])
            J["paired_vs_ref"] = paired(kc[""][0], kr2[""][0], kr2[""][1])
            J["paired_vs_ref_cv"] = paired(kc["_cv"][0], kr2["_cv"][0], kr2["_cv"][1])
            J["ref_scores"] = {kk: sr2[kk] for kk in ("n", "acc_L1-3", "acc_L4-9", "acc_cv_L4-9", "ssr_median_L3_12")}
    elif a.ref != a.system:
        J["reference_missing"] = rnc
    J["full_set_check"] = full_set_check(a.system, x) if not J["partial"] else None
    secs = ds.gpu_seconds.values
    J["cost"] = {"gpu_seconds_per_start_mean": r4(np.nanmean(secs)), "gpu_hours": r4(np.nansum(secs) / 3600),
                 "gpu_seconds_by_start": r4(secs),
                 "mb_per_start_before_janitor": r4(np.nanmean(ds.bytes_run_before_janitor.values) / 1e6),
                 "mb_per_start_at_scoring": r4(np.nanmean(ds.bytes_run_at_scoring.values) / 1e6)}
    if have_runs and not a.keep_raw and not a.partial:
        J["deleted_raw_bytes"] = delete_raw(a.system, a.runs_dir)
    J["kept_bytes"] = os.path.getsize(nc)
    os.makedirs(RESULTS, exist_ok=True)
    out = f"{RESULTS}/mini-s2d-{a.system}"
    with open(out + ".json.tmp", "w") as f:
        json.dump(J, f, indent=1)
    os.replace(out + ".json.tmp", out + ".json")
    open(out + ".md", "w").write(md(J))
    print(md(J))


if __name__ == "__main__":
    main()
