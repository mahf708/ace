#!/usr/bin/env python3
"""Build the data archive of the overview paper (rc3): series, hindcasts, evidence, figures, code, README, MANIFEST.

    python -I tools/make_archive.py OUT        (compute node; writes OUT from scratch, fails if OUT exists)
Nothing is uploaded. Then run tools/check_archive.py OUT.
"""
import hashlib, json, os, re, shutil, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

N = Path(__file__).resolve().parents[1]
MS = Path("/pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript")
C = N / "eval/diag/cache"
REG = {"global": (-90, 90), "NH": (0, 90), "SH": (-90, 0), "trop": (-30, 30), "NHext": (30, 90), "SHext": (-90, -30),
       "arctic": (60, 90), "s65": (-90, -65)}
BOX = {"global": (-90, 90, 0, 360), "nordic": (62, 80, 340, 20), "subpolarNA": (45, 62, 300, 350), "SO": (-90, -35, 0, 360),
       "SO55": (-90, -55, 0, 360), "trop": (-20, 20, 0, 360), "arctic": (66, 90, 0, 360), "NPac": (20, 60, 120, 240)}
ZI = np.array([0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620, 6380.])
U = {"t2m": ("K", "two-meter air temperature"), "ts": ("K", "surface temperature"), "precip": ("mm d-1", "precipitation"),
     "evap": ("mm d-1", "evaporation, latent heat flux / 2.501e6 J kg-1"), "fsutoa": ("W m-2", "upward shortwave radiation, top of atmosphere"),
     "flut": ("W m-2", "outgoing longwave radiation, top of atmosphere"), "fsns": ("W m-2", "net surface shortwave radiation"),
     "flds": ("W m-2", "downward surface longwave radiation"), "flus": ("W m-2", "upward surface longwave radiation"),
     "lhflx": ("W m-2", "latent heat flux"), "shflx": ("W m-2", "sensible heat flux"), "pfrozen": ("mm d-1", "frozen precipitation"),
     "ps": ("Pa", "surface pressure"), "sfcnet": ("W m-2", "net heat flux into the surface"), "sst": ("K", "sea surface temperature"),
     "ice": ("1", "sea-ice fraction of the sea surface")}


def series(job):
    """Members (npz caches of eval/diag/collect.py or eval/diag/cb2) -> one NetCDF on the union of their months."""
    out, title, src, names = job
    z = [np.load(p, allow_pickle=False) for p in src]
    key = [z_["ym"][:, 0] * 12 + z_["ym"][:, 1] - 1 for z_ in z]
    t = np.arange(min(k[0] for k in key), max(k[-1] for k in key) + 1)

    def stack(v, tail):
        a = np.full((len(z), len(t)) + tail, np.nan, np.float32)
        for i, (z_, k) in enumerate(zip(z, key)):
            if v in z_:
                a[i, k - t[0]] = z_[v]
        return a

    d = {}
    have = [v for v in z[0] if all(v in q for q in z)]
    for v in have:
        s = z[0][v].shape
        if v.startswith("A_"):
            u, ln = U.get(v[2:], ("", v[2:])) if v != "A_solin" else ("W m-2", "incoming solar radiation, top of atmosphere")
            d[v[2:]] = (("member", "time", "region", "surface"), stack(v, s[1:]), dict(units=u, long_name=f"area mean of {ln}"))
        elif v.startswith("Z_"):
            u, ln = U[v[2:]]
            d["zonal_" + v[2:]] = (("member", "time", "lat"), stack(v, s[1:]), dict(units=u, long_name=f"zonal mean of {ln}"))
        elif v == "O_sst":
            d["sst"] = (("member", "time", "region"), stack(v, s[1:]), dict(units="K", long_name="area mean of sea surface temperature over ocean cells"))
        elif v in ("nino3", "nino34", "nino4"):
            d[v] = (("member", "time"), stack(v, ()), dict(units="K", long_name=f"sea surface temperature averaged over the {v} region, not an anomaly"))
        elif v in ("ice_area_nh", "ice_area_sh"):
            d[v] = (("member", "time"), stack(v, ()), dict(units="1e6 km2", long_name="sea-ice area on the cells of the ocean emulator"))
        elif v in ("ice_vol_nh", "ice_vol_sh"):
            d[v] = (("member", "time"), stack(v, ()), dict(units="1e3 km3", long_name="sea-ice volume"))
        elif v == "ohc_lev":
            d["temp_area"] = (("member", "time", "layer", "box"), stack(v, s[1:]), dict(units="K m2",
                long_name="layer temperature times cell area, summed over ocean cells; times 1026 x 3996 x layer thickness gives heat in J"))
        elif v == "toa_net":
            d[v] = (("member", "time"), stack(v, ()), dict(units="W m-2", long_name="global net downward radiation, top of atmosphere"))
    ds = xr.Dataset(d, coords=dict(member=("member", names), year=("time", t // 12), month=("time", t % 12 + 1), region=list(REG),
                                   surface=["all", "land", "ocean"], lat=("lat", z[0]["lat"], dict(units="degrees_north"))))
    if "temp_area" in ds:
        ds = ds.assign_coords(box=list(BOX), layer_top=("layer", ZI[:-1], dict(units="m")), layer_bottom=("layer", ZI[1:], dict(units="m")))
        ds.attrs["boxes"] = json.dumps(BOX) + " as lat0, lat1, lon0, lon1"
    ds.attrs |= dict(title=title, regions=json.dumps(REG) + " as latitude bounds",
                     note="Monthly means. A first or last month may be incomplete, because runs start on 6 January and end in early January.")
    ds.to_netcdf(out, encoding={v: dict(zlib=True, complevel=4, shuffle=True) for v in ds.data_vars})
    return out


def large_ensemble(out):
    z = np.load(N / "eval/ref/diag/le_series.npz")
    d = dict(t2m=("year", "gmst", "K", "global two-meter air temperature"),
             ts=("year", "ts_glob", "K", "global surface temperature"),
             sst_open=("year", "sst_open", "K", "sea surface temperature over open water"),
             sst_all=("year", "sst_all", "K", "sea surface temperature, 271.35 K under ice"),
             flut=("year", "flut", "W m-2", "outgoing longwave radiation, top of atmosphere"),
             fsntoa=("year", "fsntoa", "W m-2", "net shortwave radiation, top of atmosphere"),
             toa_net=("year", "ntoa", "W m-2", "net downward radiation, top of atmosphere"),
             nino34=("month_index", "nino34", "K", "surface temperature averaged over 5S-5N, 170-120W, not an anomaly"),
             ice_area_nh=("month_index", "nh_area", "1e6 km2", "sea-ice area over all sea cells of the atmosphere grid"),
             ice_area_sh=("month_index", "sh_area", "1e6 km2", "sea-ice area over all sea cells of the atmosphere grid"))
    m = np.arange(1940 * 12, 2025 * 12)
    ds = xr.Dataset({k: (("member", a), z[s].astype("f4"), dict(units=u, long_name=ln)) for k, (a, s, u, ln) in d.items()},
                    coords=dict(member=[str(x) for x in z["members"]], year=z["years"],
                                month_year=("month_index", m // 12), month=("month_index", m % 12 + 1)),
                    attrs=dict(title="E3SMv3 large ensemble (25 members), annual and monthly series for 1940-2024",
                               note="Sea-ice area counts all sea cells and is not directly comparable with the six-simulation file."))
    ds.to_netcdf(out, encoding={v: dict(zlib=True, complevel=4) for v in ds.data_vars})
    return out


H = {"gmt": ("K", "global mean two-meter air temperature"), "lmt": ("K", "land mean two-meter air temperature"),
     "nino34": ("K", "sea surface temperature averaged over 5S-5N, 170-120W, not an anomaly"), "tpr": ("mm d-1", "global mean precipitation"),
     "tas_em": ("K", "two-meter air temperature, ensemble mean"), "ts_em": ("K", "surface temperature, ensemble mean"),
     "pr_em": ("mm d-1", "precipitation, ensemble mean"), "landfrac2": ("1", "land fraction"), "co2vmr": ("mol mol-1", "prescribed carbon dioxide"),
     "sst_np": ("degC", "sea surface temperature over the North Pacific"), "n_members": ("1", "members available"), "n_leads": ("1", "months available")}


def skill_units(v, maps):
    """Units of a score; the source files carry those of the first index on every score."""
    if v.endswith(("rmse", "spread")):
        return ({"tas": "K", "pr": "mm d-1"}[v.split("_")[0]] if maps else
                "units of the index: K for temperatures, mm d-1 for tpr, km2 for sea ice, 1 for pdo")
    return "year" if v.endswith("init_year") else "1"


def hindcast(job):
    out, src, title = job
    ds = xr.open_dataset(N / "eval/s2d/skill/rc3" / src, decode_times=False).load()
    ds = ds.drop_vars([v for v in ds.data_vars if ds[v].dtype.kind == "f" and not np.isfinite(ds[v]).any()])  # psl_em is empty
    ds.attrs = {k: v for k, v in ds.attrs.items() if ("/" not in str(v) or k == "references") and k not in ("n_inits", "init_years")} | dict(title=title)
    for v in ds.data_vars:
        a = {k: x for k, x in ds[v].attrs.items() if "/pscratch" not in str(x)}
        if v in H:
            a |= dict(units=H[v][0], long_name=H[v][1])
        elif src.startswith("skill"):
            a = {k: x for k, x in a.items() if k != "source"} | dict(units=skill_units(v, "maps" in src))
        ds[v].attrs = a
    for c in ds.coords:
        if c.startswith(("lat", "lon")):
            ds[c].attrs["units"] = "degrees_north" if c.startswith("lat") else "degrees_east"
    ds.to_netcdf(out, encoding={v: dict(zlib=True, complevel=4, shuffle=True) for v in ds.data_vars if ds[v].dtype.kind == "f"})
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True)
    for s in ("data", "figures", "evidence", "scripts", "analysis_code"):
        (out / s).mkdir()
    D = out / "data"
    cb = C / "cb2"
    jobs = [(series, (D / "samudrace_ensemble_1950-2063.nc", "SamudrACE rc3, 25 realizations from the 0101 state in 1950", [C / f"le-rc3-m{i}.npz" for i in range(1, 26)], [f"m{i}" for i in range(1, 26)])),
            (series, (D / "samudrace_long_1940-2064.nc", "SamudrACE rc3, eight realizations from 1940", [C / f"roll-rc3-m{i}.npz" for i in range(1, 9)], [f"m{i}" for i in range(1, 9)])),
            (series, (D / "e3smv3_member0101.nc", "E3SMv3 member 0101 (in-sample) on the emulator grid", [C / "roll-rc3-m1.target.npz"], ["0101"])),
            (series, (D / "e3smv3_members.nc", "E3SMv3 members 0201 (in-sample), 0051c, 0151c, 0251c and 0301c (out-of-sample) on the emulator grid",
                      [cb / f"mem_{m}.npz" for m in ("0201", "0051", "0151", "0251", "0301")], ["0201", "0051c", "0151c", "0251c", "0301c"])),
            (large_ensemble, D / "e3smv3_large_ensemble.nc"),
            (hindcast, (D / "hindcast_fields.nc", "hindcast_emu.nc", "SamudrACE rc3 hindcasts: members of the indices and ensemble-mean fields on a 2-degree grid")),
            (hindcast, (D / "hindcast_indices.nc", "hindcast_emu_extra.nc", "SamudrACE rc3 hindcasts: sea ice, upper-ocean temperature and SST indices")),
            (hindcast, (D / "hindcast_skill.nc", "skill_indices.nc", "Skill of the SamudrACE rc3 hindcasts, indices")),
            (hindcast, (D / "hindcast_skill_extra.nc", "skill_extra.nc", "Skill of the SamudrACE rc3 hindcasts, further indices")),
            (hindcast, (D / "hindcast_skill_maps.nc", "skill_maps.nc", "Skill of the SamudrACE rc3 hindcasts, maps"))]
    with ProcessPoolExecutor(10) as ex:
        for f in [ex.submit(fn, a) for fn, a in jobs]:
            print("wrote", f.result(), flush=True)
    # figures used by the paper, and the numerical evidence (no notes, drafts, logs or reviews)
    tex = (MS / "part4_overview.tex").read_text() + (MS / "supporting_information.tex").read_text()
    for f in sorted(set(re.findall(r"figures/([\w.]+)\}", tex))):
        for e in (".pdf", ".png"):
            p = (MS / "figures" / f).with_suffix(e)
            if p.exists(): shutil.copy2(p, out / "figures")
    ev = subprocess.run(["git", "ls-files", "evidence/updates/2026-12-18-rc3-suite", "evidence/runs"], cwd=MS, capture_output=True, text=True, check=True).stdout.split()
    keep = [f for f in ev if f.endswith((".json", ".csv", ".tsv", ".npz"))] + ["evidence/runs/aimip/summary.txt"]
    for f in keep:
        (out / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(MS / f, out / f)
    x = "evidence/updates/agy-review/runs/ens-extremes/score22/summary.txt"
    shutil.copy2(MS / x, out / "evidence/extremes_summary.txt")
    shutil.copy2(MS / "scripts/make_overview_figures.py", out / "scripts")
    for f in subprocess.run(["git", "ls-files", "eval"], cwd=N, capture_output=True, text=True, check=True).stdout.split():
        if f.endswith(".py"):
            p = out / "analysis_code" / f; p.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(N / f, p)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=N, capture_output=True, text=True, check=True).stdout.strip()
    (out / "analysis_code/COMMIT.txt").write_text(f"github.com/mahf708/ace, branch e3sm/exps/final-hist-v2026.10.0, commit {head}\n")
    for f in ("README.md", "zenodo-draft.json"):
        shutil.copy2(N / "tools/archive" / f, out)
    bad = re.compile(r"atlassian|confluence|[\w.]+@(gmail|pnnl)|hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|BEGIN [A-Z ]*PRIVATE KEY", re.I)
    hits = [(str(p.relative_to(out)), m.group(0)) for p in out.rglob("*") if p.suffix in (".py", ".json", ".txt", ".tsv", ".csv", ".md")
            for m in [bad.search(p.read_text(errors="ignore"))] if m]
    print("content screen:", hits or "clean")
    if hits: sys.exit("content screen failed")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    with ProcessPoolExecutor(16) as ex:
        rows = [f"{p.relative_to(out)}\t{p.stat().st_size}\t{h}" for p, h in zip(files, ex.map(sha, files, chunksize=4))]
    (out / "MANIFEST.tsv").write_text("path\tbytes\tsha256\n" + "\n".join(rows) + "\n")
    print(len(files), "files", sum(p.stat().st_size for p in files) / 1e6, "MB")
