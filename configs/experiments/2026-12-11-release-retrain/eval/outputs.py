"""Standard "paper" output blocks for diagnostic runs (port of O/scripts/paper_outputs/outputs.py, 11-28; field lists
and _file() verbatim; notes/DIAG-PORT-PLAN.md section 2).

    add_paper_outputs(cfg, member, kind, daily=False, tc=False, outputs="paper") -> cfg   (in place; also returned)

Blocks (all netCDF):
  1. monthly: save_monthly_files true with names = existing names + MONTHLY_ATM / MONTHLY_OCN (filenames unchanged:
     <realm>/monthly_mean_{predictions,target}.nc). outputs="paper3d" (and kinds pi/roll) adds MONTHLY_OCN_3D (all
     velocity and salinity levels: AMOC/MHT).
  2. daily (atmosphere, block mean of 4 x 6 h; atmosphere/daily_{predictions,target}.nc): DAILY_ATM, only with
     daily=True; kind ens only for members 1-8; save_reference (target file) only for member 1.
  3. 6-hourly TC block (atmosphere/tc6h_*.nc): TC_ATM over TC_WINDOW, only with tc=True; reference only member 1.
Kinds: ens (fme.coupled.evaluator ensembles, eval/make_ens.py), pi (piControl, eval/make_long.py), roll (uninterrupted
1940-2064 halves, eval/make_long.py).

Vertical levels (EAM h0 ak/bk, layer k spans interfaces k..k+1): U_0 0-5, U_1 5-14, U_2 14-120, U_3 120-323,
U_4 323-508, U_5 508-711, U_6 711-875, U_7 875-1000 hPa. 200 hPa -> U_3; 850 hPa -> U_6; 10 hPa -> U_1.
ATM_OUT / OCN_OUT were re-checked 12-13 against the out_names of rc3 (atmosphere.tar, ocean.tar), runs/atm-s3 e6 and
runs/ocn-s1 e50: identical sets.

Bytes (1-deg float32, uncompressed): one 2-D field is 259.2 kB per time; per member-year monthly 3.11 MB/field,
daily 94.6 MB/field, 6-hourly 378 MB/field (target doubles when written).
"""
ATM_STEPS_PER_OCEAN_STEP = 20  # 5 d / 6 h
DAILY_COARSEN = 4  # 4 x 6 h
TC_WINDOW = ("1995-01-01", "2004-12-31")
DAILY_MEMBERS_ENS = range(1, 9)

ATM_OUT = {
    "PS", "TS", "LHFLX", "SHFLX", "surface_precipitation_rate", "frozen_precipitation_rate", "FLUS", "FLUT",
    "FLDS", "FSNS", "FSUTOA", "DTENDTTW", "TAUX", "TAUY", "Qat2m", "Uat10m", "Vat10m", "Tat2m", "FSDS",
    *[f"{v}_{k}" for v in ("T", "STW", "U", "V") for k in range(8)],
}
OCN_OUT = {
    "sst", "ssh", "ocean_sea_ice_fraction", "iceVolumeTotal",
    *[f"{v}Coarsened_{k}" for v in ("salinity", "temperature", "velocityZonal", "velocityMeridional")
      for k in range(19)],
}
MONTHLY_ATM = [
    "TS", "Tat2m", "Qat2m", "PS", "FLUT", "FSUTOA", "FSDS", "FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX",
    "surface_precipitation_rate", "frozen_precipitation_rate", "TAUX", "TAUY", "Uat10m", "Vat10m",
    "U_0", "U_1", "U_2", "U_3", "U_6", "V_6", "T_0", "STW_0",
]
MONTHLY_OCN = (["sst", "ssh", "ocean_sea_ice_fraction", "iceVolumeTotal", "velocityZonalCoarsened_0",
                "velocityMeridionalCoarsened_0", "salinityCoarsened_0"]
               + [f"temperatureCoarsened_{k}" for k in range(19)])
MONTHLY_OCN_3D = [f"{v}Coarsened_{k}" for v in ("velocityZonal", "velocityMeridional", "salinity")
                  for k in range(1, 19)]
DAILY_ATM = ["surface_precipitation_rate", "FLUT", "U_3", "U_6", "Uat10m", "Vat10m"]
TC_ATM = ["PS", "Uat10m", "Vat10m", "TS"]
KINDS = ("ens", "pi", "roll")
assert set(MONTHLY_ATM + DAILY_ATM + TC_ATM) <= ATM_OUT
assert set(MONTHLY_OCN + MONTHLY_OCN_3D) <= OCN_OUT

PAPER = {"atmosphere": MONTHLY_ATM, "ocean": MONTHLY_OCN}  # 26 + 26
PAPER3D = {"atmosphere": MONTHLY_ATM, "ocean": MONTHLY_OCN + MONTHLY_OCN_3D}  # 26 + 80
SETS = {"paper": PAPER, "paper3d": PAPER3D}
SUFFIX = {"paper": "po", "paper3d": "po3"}  # run-name suffix (ens-<SYS>-<start>-<suffix>-m<k>)


def _merge_names(have, add, known):
    out = [n for n in (have or []) if n in known]
    return out + [n for n in add if n not in out]


def _file(label, names, member, coarsen=None, window=None):
    f = {"label": label, "names": list(names), "save_reference": member == 1, "format": {"name": "netcdf"}}
    if coarsen:
        f["time_coarsen"] = {"coarsen_factor": coarsen}
    if window:
        f["time_selection"] = {"start_time": window[0], "stop_time": window[1]}
    return f


def _set_files(w, new):
    labels = {f["label"] for f in new}
    w["files"] = [f for f in (w.get("files") or []) if f["label"] not in labels] + new


def add_paper_outputs(cfg, member, kind, daily=False, tc=False, outputs="paper", tc_window=TC_WINDOW):
    """Add the standard output block to a coupled evaluator config dict (in place; also returned)."""
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r} not in {KINDS}")
    if outputs not in SETS:
        raise ValueError(f"outputs {outputs!r} not in {sorted(SETS)}")
    dw = cfg.setdefault("data_writer", {})
    atm, ocn = dw.setdefault("atmosphere", {}), dw.setdefault("ocean", {})
    for w in (atm, ocn):
        w["save_monthly_files"] = True
        w.setdefault("save_prediction_files", False)
    ocn_add = SETS["paper3d" if kind in ("pi", "roll") else outputs]["ocean"]
    ocn["names"] = _merge_names(ocn.get("names"), ocn_add, OCN_OUT)
    atm["names"] = _merge_names(atm.get("names"), MONTHLY_ATM, ATM_OUT)
    steps = cfg.get("n_coupled_steps")
    in_mem = cfg.get("coupled_steps_in_memory", 1)
    new = []
    if daily and (kind != "ens" or member in DAILY_MEMBERS_ENS):
        if steps is None or (steps * ATM_STEPS_PER_OCEAN_STEP) % DAILY_COARSEN or \
                (in_mem * ATM_STEPS_PER_OCEAN_STEP) % DAILY_COARSEN:
            raise ValueError(f"atmosphere steps ({steps} x {ATM_STEPS_PER_OCEAN_STEP}) not divisible by {DAILY_COARSEN}")
        new.append(_file("daily", DAILY_ATM, member, coarsen=DAILY_COARSEN))
    if tc:
        new.append(_file("tc6h", TC_ATM, member, window=tc_window))
    if new:
        _set_files(atm, new)
    return cfg


def describe(member, kind, daily, tc, outputs):
    parts = [f"monthly {outputs} set"]
    if daily and (kind != "ens" or member in DAILY_MEMBERS_ENS):
        parts.append("daily atm" + (" (+ target)" if member == 1 else ""))
    if tc:
        parts.append(f"6-hourly TC block {TC_WINDOW[0]}..{TC_WINDOW[1]}")
    if kind in ("pi", "roll") or outputs == "paper3d":
        parts.append("3-D ocean u/v/S monthly")
    return ", ".join(parts)
