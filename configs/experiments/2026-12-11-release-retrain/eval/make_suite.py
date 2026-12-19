"""Write the idealized / extremes / sub-seasonal run suite of one SYSTEM (default rc3). Plan: notes/RC3-SUITE.md.

    python -I eval/make_suite.py [SYSTEM] --group G[,G...] [--smoke] [--configs-dir D] [--runs-dir D]
    python -I eval/make_suite.py --forcing      (write the CO2 forcing files and the 0301 land fraction; never overwrites)

COUPLED, E3SM piControl start (common.MEMBERS["pi"]), paper3d monthly output; all members of one k share the seed and
the start of the control of the same k, so every CO2 run is its control with only global_mean_co2 changed:
  cpl70    0500-01-06, 70 yr, m5..m8 (seeds 605..608): suite-{x0p5,x1p65,x2,x4,pct1}-<SYS>-m<k>; controls pi-<SYS>-m5,m6
           exist (make_long.py), suite-ctl-<SYS>-m7,m8 are written here. x1p65 = 469 ppm, the top of the training range.
  cpl140   140 yr, m11..m14 (start 0500/0510/0520/0530, seeds 611..614): suite-{ctl,x4,pct1}140-<SYS>-m<k>. The piControl
           forcing (71 yr on disk, constant 1850) is repeated twice (n_repeats, exactly 70 noleap years); the `target`
           files of these runs are E3SM's control repeated, not a reference for anything. Needs > 12 h of walltime.
  cpl140eq suite-{x2p2,lin}140-<SYS>-m11..14: forcing-matched twins. The emulator's fixed-SST forcing is linear in ppm (0.019
           W m-2 per ppm, x0.5 to x2; co2-arc3.md), so x2.2 (625 ppm) gives about E3SM's 4xCO2 forcing (~6.3 W m-2) and
           +2.37 ppm/yr gives E3SM's 1 %/yr forcing history (616 ppm at year 140)
COUPLED, historical 0101 start 1950-01-06 (in the CO2 training range), paper monthly output:
  held     suite-co2held1950-<SYS>-m1..6, 114 yr, CO2 constant at 1950's 312.82 ppm, seeds 2501..2506 = le-<SYS>-m1..6,
           so le - held = the CO2-driven part of the historical + SSP2-4.5 run
  histctl  suite-histctl-<SYS>-m1..6: le-<SYS>-m1..6 again (same config and seeds), because the le raw output was deleted
           after the collect step; gives held and step473 a control with full monthly maps
  step473  suite-co2step473-<SYS>-m1..6, 114 yr, CO2 constant at 473 ppm, same seeds; minus held = in-range step
  rev      suite-co2rev-<SYS>-m1..6: CO2 up from 312.82 to 473 ppm in 57 yr and back in 57 yr (2.81 ppm/yr, all in the
           training range), same start and seeds as held; control = held. Forcing file: --forcing-rev
  onoise   suite-co2held1950-{n0,n05}-<SYS>-m1..3: held with the ocean's noise_scale 0 / 0.5 (1 in all other runs)
ATMOSPHERE ONLY:
  fxstep   suite-amip-{c313,c473}-a<tok>-s1..4: co2-p4k p0 with CO2 constant at 312.82 / 473 ppm: fixed-SST forcing of step473
  sst      suite-amip-{m4,m2,m1,p0p5,p1,p1p5,p3,p6}-a<tok>-s1..4: the co2-p4k design (0101 SST + dT, ice held, 5 yr from 1990,
           seeds 951..954), monthly maps on
  sst0     the same for p0, p2, p4: the co2-p4k-* runs again (same seeds), because those wrote no monthly maps
  amipco2  suite-amip-{x2,x4,p4x4}-a<tok>-s1..4: same, CO2 x2 / x4 at p0, and x4 at +4 K (additivity)
  enso     suite-amip-enso{p1,p2,m1,m2}-a<tok>-s1..4: same as sst0 p0 (the control), plus E3SM's own El Nino SST pattern
           times +1, +2, -1, -2 K in Nino3.4, constant in time (files: eval/make_sst_pattern.py). z0 = amplitude 0, smoke only
  pisst    suite-pisst-{m4,p1,p2,p4,p4x4}-a<tok>-s1,2: piControl SST + dT, ice held, 10 yr, seeds 1001/1002 (control =
           co2-erf-*-x1)
  erfx     suite-erf-{x1p65,x3}-a<tok>-s1,2: two more rungs of co2-erf
  fx1pct   suite-fx1pct-a<tok>-s1,2: piControl SST/ice, CO2 +1 %/yr for 129 yr from 0401-01-06; control =
           co2-pichist1850f-*-held (same seeds)
  amiplong suite-amiphist-a<tok>-s1,2: 0101 SST/ice and CO2, 1940-2064
OCEAN ONLY:
  ocnalone suite-ocn-<src>-{on,off,e1000}-o<tok>-s<i>: the gate-o*-alone design (E3SM 5-day fluxes, release ocean settings) at
           length: src 0101 and 0201 = 1950-2014 (65 yr), pi = 0500-0569 (70 yr, drift). on = heat-content correction as
           shipped (additive, 250 m e-folding), off = no correction, e1000 = 1000 m e-folding. Seeds 1301..1303
EXTREMES (make_ens loader; O/scripts/ens_extremes): suite-ext1980-<SYS>-<member>-m<i>, 1980-01-06 to 2010-12, members
  0101 x9, 0201 x8, 0301 x8; 6-hourly Tat2m, daily precip + 10 m wind, TC block 1995-2004 for the first 16
SUB-SEASONAL: s2s (78 May/Nov starts x 10 members, 60 d, daily; from eval/s2d/configs/<SYS>), mjofree (0101 1990, 20 yr x4)
  Daily fields: precipitation, FLUT, PS and U/V/STW at all 8 levels (IVT is to be computed offline from daily means:
  the derived transport output of the old W9 runs is not in this code version).
"""
import argparse
import copy
import glob
import os
import sys

import netCDF4
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402
import make_co2 as M  # noqa: E402
import make_ens  # noqa: E402
import outputs as PO  # noqa: E402
from make_gates import ALONE_NAMES, GATE_START, atm_alone  # noqa: E402

FORC = f"{C.EVAL}/ref/co2/forcing"
LF0301 = f"{C.EVAL}/ref/landfrac5d-0301seg1"
MIRROR = "/pscratch/sd/m/mahf708/cfs-mirror/e3smdata/v3.LR.piControl.aigo/run"
UNITS = "days since 0001-01-01 00:00:00"
C0 = 284.317e-6
PI_START = {11: "0500", 12: "0510", 13: "0520", 14: "0530"}
K70 = {"ctl": None, "x0p5": 0.5, "x1p65": 1.65, "x2": 2.0, "x4": 4.0, "pct1": "pct1", "x2p2": 2.2, "lin": "pct1"}  # x2p2, lin: cpl140eq only
REV = (312.82, 473.0, 57)  # ppm, ppm, years each way
LIN = 2.37  # ppm/yr: E3SM 1 %/yr gives 3.15 W m-2 per 70 yr = 0.045 W m-2/yr; the emulator has 0.019 W m-2 per ppm
SST0_ARMS = {"p0": 0.0, "p2": 2.0, "p4": 4.0}  # the co2-p4k runs again, now with monthly maps (those had none)
SST_ARMS = {"m4": -4.0, "m2": -2.0, "m1": -1.0, "p0p5": 0.5, "p1": 1.0, "p1p5": 1.5, "p3": 3.0, "p6": 6.0}
EXT = {"0101": 9, "0201": 8, "0301": 8}
EXT_ORDER = [("0101", range(1, 7)), ("0201", range(1, 6)), ("0301", range(1, 6)),
             ("0101", range(7, 10)), ("0201", range(6, 9)), ("0301", range(6, 9))]
DAILY = ["surface_precipitation_rate", "FLUT", "PS"] + [f"{v}_{k}" for v in ("U", "V", "STW") for k in range(8)]
GROUPS = ("cpl70", "cpl140", "cpl140eq", "held", "rev", "onoise", "fxstep", "histctl", "step473", "sst", "sst0", "amipco2", "enso", "pisst", "erfx", "fx1pct", "amiplong", "ocnalone", "extremes",
          "s2s", "mjofree")


# ------------------------------------------------------------------------------------------------ forcing files
def write_co2(out, t, co2, lat, lon, note, units=UNITS):
    if os.path.exists(out):
        print("exists, kept:", out)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with netCDF4.Dataset(out + ".tmp", "w", format="NETCDF4") as o:
        for n, s in (("time", t.size), ("lat", lat[0].size), ("lon", lon[0].size)):
            o.createDimension(n, s)
        vt = o.createVariable("time", "f8", ("time",))
        vt.units, vt.calendar = units, "noleap"
        vt[:] = t
        for n, (x, at) in (("lat", lat), ("lon", lon)):
            v = o.createVariable(n, "f8", (n,))
            v.setncatts(at)
            v[:] = x
        o.createVariable("co2_grid_template", "f4", ("time", "lat", "lon"), fill_value=0.0,
                         chunksizes=(1024, lat[0].size, lon[0].size)).long_name = "never written; lets fme infer lat/lon"
        v = o.createVariable("global_mean_co2", "f8", ("time",))
        v.units = "mol/mol"
        v[:] = co2
        o.description = note
    os.replace(out + ".tmp", out)
    print("wrote", out, f"{co2[0] * 1e6:.2f} .. {co2[-1] * 1e6:.2f} ppm, {t.size} records")


def pct1(t, y0):
    """c0 * 1.01**years since <y0>-01-06 00Z (continuous compounding), c0 before."""
    return C0 * 1.01 ** (np.maximum(0.0, t - ((y0 - 1) * 365 + 5)) / 365.0)


def axis(files, units=UNITS):
    t = []
    for f in files:
        with netCDF4.Dataset(f) as d:
            assert d["time"].units == units and d["time"].calendar == "noleap", f
            t.append(d["time"][:].filled())
    t = np.concatenate(t)
    assert np.all(np.diff(t) == 0.25), "time axis not uniform 6-hourly"
    with netCDF4.Dataset(files[0]) as d:
        ll = [(d[n][:].filled(), {k: d[n].getncattr(k) for k in d[n].ncattrs()}) for n in ("lat", "lon")]
    return t, ll


def forcing():
    run, case = C.member_segment("pi", "0500-01-06T00:00:00", 70)[0], C.MEMBERS["pi"]["case"]
    t, ll = axis(sorted(glob.glob(f"{run}/{case}.eam.h0.*.nc")))
    write_co2(f"{FORC}/pm-pct1-from0500/global_mean_co2.nc", t, pct1(t, 500), *ll, "1 %/yr CO2 from 0500-01-06, pm axis")
    t70, ll = axis(sorted(glob.glob(f"{run}/{case}.eam.h0.05[0-6][0-9]-*.nc")))
    assert t70.size == 70 * 1460
    t3 = t70[0] + 0.25 * np.arange(3 * t70.size)
    for y in PI_START.values():
        write_co2(f"{FORC}/pm-rep3-pct1-from{y}/global_mean_co2.nc", t3, pct1(t3, int(y)), *ll,
                  f"1 %/yr CO2 from {y}-01-06, 0500-0569 axis repeated 3 times")
        yr = np.maximum(0.0, t3 - ((int(y) - 1) * 365 + 5)) / 365.0
        write_co2(f"{FORC}/pm-rep3-lin-from{y}/global_mean_co2.nc", t3, C0 + LIN * 1e-6 * yr, *ll,
                  f"+{LIN} ppm/yr CO2 from {y}-01-06, 0500-0569 axis repeated 3 times")
    t, ll = axis(sorted(glob.glob(f"{MIRROR}/{M.PIC_CASE}.eam.h0.0[45][0-9][0-9]-*.nc")))
    write_co2(f"{FORC}/pichist-pct1-from0401/global_mean_co2.nc", t, pct1(t, 401), *ll, "1 %/yr CO2 from 0401-01-06")
    if not os.path.exists(f"{LF0301}/landfrac5d.2029.nc"):
        import xarray as xr
        os.makedirs(LF0301, exist_ok=True)
        for y in range(1940, 2029):
            if not os.path.lexists(f"{LF0301}/landfrac5d.{y}.nc"):
                os.symlink(f"{C.LANDFRAC5D}/landfrac5d.{y}.nc", f"{LF0301}/landfrac5d.{y}.nc")
        with xr.open_dataset(f"{C.LANDFRAC5D}/landfrac5d.2029.nc") as d:
            cut = d.sel(time=d.time <= d.time.values[0].__class__(2029, 10, 28)).load()
        cut.to_netcdf(f"{LF0301}/landfrac5d.2029.nc")
        print("wrote", LF0301, "to", cut.time.values[-1])


def forcing_rev():
    """CO2 up and down on the 0101 axis; checks the written file."""
    units = "days since 1850-01-01 00:00:00"
    run, case = C.member_segment("0101", "1950-01-06T00:00:00", 114)[0], C.MEMBERS["0101"]["case"]
    t, ll = axis(sorted(glob.glob(f"{run}/{case}.eam.h0.*.nc")), units)

    def ppm(x):
        return REV[0] + (REV[1] - REV[0]) * np.clip(1 - np.abs((x - (100 * 365 + 5)) / 365 / REV[2] - 1), 0, 1)

    out = f"{FORC}/hist0101-rev-from1950/global_mean_co2.nc"
    write_co2(out, t, 1e-6 * ppm(t), *ll, f"CO2 {REV[0]} to {REV[1]} ppm and back, {REV[2]} yr each way from 1950-01-06", units)
    with netCDF4.Dataset(out) as d:
        x, c = d["time"][:].filled(), 1e6 * d["global_mean_co2"][:].filled()
    assert np.array_equal(x, t) and abs(c.max() - REV[1]) < 1e-6 and abs(c.min() - REV[0]) < 1e-6
    for y, e in ((1945, REV[0]), (1950, REV[0]), (1978.5, sum(REV[:2]) / 2), (2007, REV[1]), (2035.5, sum(REV[:2]) / 2), (2064, REV[0])):
        v = np.interp((y - 1850) * 365 + 5, x, c)
        print(f"{y} (6 January for whole years): {v:.2f} ppm, expected {e:.2f}")
        assert abs(v - e) < 0.01


# ------------------------------------------------------------------------------------------------ builders
def set_co2(cfg_atm_holder, key, how, fdir=None):
    """cfg_atm_holder[key] = an eam dataset dict; how = None | multiplier | constant {"const": mol/mol} | "pct1"."""
    eam = cfg_atm_holder[key]
    if how is None:
        return
    if how == "pct1":
        del eam["rename"]["co2vmr"]
        cfg_atm_holder[key] = {"merge": [eam, {"data_path": fdir, "file_pattern": "global_mean_co2.nc"}]}
    elif isinstance(how, dict):
        eam["overwrite"]["constant"] = {"global_mean_co2": how["const"]}
    else:
        eam["overwrite"]["multiply_scalar"]["global_mean_co2"] = float(how)


def coupled_pi(system, t0, years, seed, how, fdir, repeats=1):
    cfg = make_ens.coupled_config(system, "pi", "0500-01-06T00:00:00", 70, seed)
    cfg["n_coupled_steps"] = int(round(years * C.STEPS_PER_YEAR))
    cfg["loader"]["start_indices"]["times"] = [t0]
    ds = cfg["loader"]["dataset"]
    if repeats > 1:
        eam = ds["atmosphere"]
        eam["file_pattern"], eam["n_repeats"] = f"{C.MEMBERS['pi']['case']}.eam.h0.05[0-6][0-9]-*.nc", repeats
        for m in ds["ocean"]["merge"]:
            m["file_pattern"] = (m["file_pattern"].replace("5D.*.", "5D.05[0-6][0-9]-*.")
                                 .replace("landfrac5d.*", "landfrac5d.05[0-6][0-9]"))
            m["n_repeats"] = repeats
    set_co2(ds, "atmosphere", how, fdir)
    PO.add_paper_outputs(cfg, 1, "pi", outputs="paper3d")
    return cfg


def build(a):
    system = C.parse_system(a.system)
    tok, sysn, sm = system["atm"], a.system, a.smoke
    cp = C.atm_ckpt(tok)
    out = []

    def put(name, cfg, desc):
        out.append(C.write_config(name, cfg, f"make_suite.py: {sysn}: {desc}", a.configs_dir, a.runs_dir))

    def first(it):  # smoke: one member only
        it = list(it)
        return it[:1] if sm else it

    for g in a.group.split(","):
        assert g in GROUPS, g
        if g == "cpl70":
            for tag, how in K70.items():
                if tag in ("x2p2", "lin"):
                    continue
                for k in first((7, 8) if tag == "ctl" else (5, 6, 7, 8)):
                    c = coupled_pi(system, "0500-01-06T00:00:00", 0.2 if sm else 70, 600 + k, how, f"{FORC}/pm-pct1-from0500")
                    put(f"suite-{tag}-{sysn}-m{k}", c, f"coupled piControl start 0500, 70 yr, CO2 {how or 'x1'}, seed {600 + k}")
        elif g in ("cpl140", "cpl140eq"):
            for tag in ("ctl", "x4", "pct1") if g == "cpl140" else ("x2p2", "lin"):
                for k in first(PI_START):
                    y = PI_START[k]
                    # the smoke test starts just before the seam between the two copies of the forcing
                    t0 = "0569-11-27T00:00:00" if sm else f"{y}-01-06T00:00:00"
                    c = coupled_pi(system, t0, 0.2 if sm else 140, 600 + k, K70[tag], f"{FORC}/pm-rep3-{'lin' if tag == 'lin' else 'pct1'}-from{y}", 3)
                    put(f"suite-{tag}140-{sysn}-m{k}", c, f"coupled piControl start {y}, 140 yr (forcing repeated),"
                                                          f" CO2 {f'+{LIN} ppm/yr' if tag == 'lin' else K70[tag] or 'x1'}, seed {600 + k}")
        elif g == "onoise":
            for tag, z in (("n0", 0.0), ("n05", 0.5)):
                for k in first((1, 2, 3)):
                    c = make_ens.coupled_config(system, "0101", "1950-01-06T00:00:00", 0.2 if sm else 114, 2500 + k)
                    set_co2(c["loader"]["dataset"], "atmosphere", {"const": 312.82e-6})
                    c["checkpoint_path"]["ocean_stepper_override"]["noise_scale"] = z
                    PO.add_paper_outputs(c, k, "ens", outputs="paper")
                    put(f"suite-co2held1950-{tag}-{sysn}-m{k}", c, f"co2held1950 with ocean noise_scale {z}, seed {2500 + k}")
        elif g == "rev":
            for k in first(range(1, 7)):
                c = make_ens.coupled_config(system, "0101", "1950-01-06T00:00:00", 0.2 if sm else 114, 2500 + k)
                set_co2(c["loader"]["dataset"], "atmosphere", "pct1", f"{FORC}/hist0101-rev-from1950")
                PO.add_paper_outputs(c, k, "ens", outputs="paper")
                put(f"suite-co2rev-{sysn}-m{k}", c, f"coupled 0101 1950 start, 114 yr, CO2 {REV[0]} to {REV[1]} ppm and back, {REV[2]} yr each way, seed {2500 + k}")
        elif g in ("held", "step473", "histctl"):
            ppm, years, nm = {"held": (312.82, 114, "co2held1950"), "step473": (473.0, 114, "co2step473"),
                              "histctl": (None, 114, "histctl")}[g]
            for k in first(range(1, 7)):
                c = make_ens.coupled_config(system, "0101", "1950-01-06T00:00:00", 0.2 if sm else years, 2500 + k)
                if ppm:
                    set_co2(c["loader"]["dataset"], "atmosphere", {"const": ppm * 1e-6})
                PO.add_paper_outputs(c, k, "ens", outputs="paper")
                put(f"suite-{nm}-{sysn}-m{k}", c, f"coupled 0101 1950 start, {years} yr, CO2 {f'constant {ppm} ppm' if ppm else 'as 0101'}, seed {2500 + k}")
        elif g in ("sst", "sst0", "amipco2", "fxstep"):
            arms = {"c313": (0.0, {"const": 312.82e-6}), "c473": (0.0, {"const": 473e-6})} if g == "fxstep" else ({p: (d, None) for p, d in (SST_ARMS if g == "sst" else SST0_ARMS).items()} if g != "amipco2" else
                    {"x2": (0.0, 2.0), "x4": (0.0, 4.0), "p4x4": (4.0, 4.0)})
            for p, (dk, k) in arms.items():
                for s in first(M.P4K_SEEDS):
                    c = atm_alone(cp, 5.0, GATE_START)
                    c["n_forward_steps"] = 80 if sm else 7300
                    c["seed"] = M.P4K_SEEDS[s]
                    M._sst_entry(c)["overwrite"]["add_scalar"]["sst"] = 273.15 + dk
                    set_co2(c["loader"]["dataset"], "base", k)
                    c["data_writer"] = {"save_prediction_files": False, "save_monthly_files": True,
                                        "names": list(M.ERF_NAMES)}
                    put(f"suite-amip-{p}-a{tok}-s{s}", c, f"co2-p4k design, SST {dk:+g} K, CO2 {k or 'as 0101'}, seed {c['seed']}")
        elif g == "enso":
            for p in (("z0", "p2", "m2") if sm else ("p1", "p2", "m1", "m2")):
                for s in first(M.P4K_SEEDS):
                    c = atm_alone(cp, 5.0, GATE_START)
                    c["n_forward_steps"] = 80 if sm else 7300
                    c["seed"] = M.P4K_SEEDS[s]
                    M._sst_entry(c)["data_path"] = f"{C.EVAL}/ref/sst-enso/{p}"
                    for m in c["loader"]["dataset"]["source"]["merge"]:  # merged files must share their times
                        assert m["file_pattern"].count("5D.*.") == 1
                        m["file_pattern"] = m["file_pattern"].replace("5D.*.", "5D.199[0-5]-*.")
                    c["data_writer"] = {"save_prediction_files": False, "save_monthly_files": True,
                                        "names": list(M.ERF_NAMES)}
                    put(f"suite-amip-enso{p}-a{tok}-s{s}", c, f"co2-p4k design, El Nino pattern arm {p}, seed {c['seed']}")
        elif g in ("pisst", "erfx"):
            arms = ({"m4": (-4.0, 1.0), "p1": (1.0, 1.0), "p2": (2.0, 1.0), "p4": (4.0, 1.0), "p4x4": (4.0, 4.0)}
                    if g == "pisst" else {"x1p65": (0.0, 1.65), "x3": (0.0, 3.0)})
            for p, (dk, k) in arms.items():
                for s in first(M.ERF_SEEDS):
                    ld = M.pic_loader()
                    c = {"n_forward_steps": 80 if sm else 14600, "forward_steps_in_memory": 20, "checkpoint_path": cp,
                         "logging": dict(C.LOGGING), "loader": ld, "seed": M.ERF_SEEDS[s],
                         "data_writer": {"save_prediction_files": False, "save_monthly_files": True, "names": list(M.ERF_NAMES)}}
                    M._sst_entry(c)["overwrite"]["add_scalar"]["sst"] = 273.15 + dk
                    set_co2(ld["dataset"], "base", k)
                    put(f"suite-{'pisst' if g == 'pisst' else 'erf'}-{p}-a{tok}-s{s}", c,
                        f"co2-erf design, piControl SST {dk:+g} K, CO2 x{k}, seed {c['seed']}")
        elif g == "fx1pct":
            for s in first((1, 2)):
                src = yaml.safe_load(open(f"{C.CONFIGS}/co2-pichist1850f-a{tok}-hist-s{s}.yaml"))
                src.pop("experiment_dir")
                src["loader"]["dataset"]["base"]["merge"][1]["data_path"] = f"{FORC}/pichist-pct1-from0401"
                if sm:
                    src["n_forward_steps"] = 80
                put(f"suite-fx1pct-a{tok}-s{s}", src, f"co2-pichist1850f design, CO2 +1 %/yr from 0401, seed {src['seed']}")
        elif g == "amiplong":
            for s in first((1, 2)):
                c = atm_alone(cp, 124.0, "1940-01-06T00:00:00")
                c["n_forward_steps"] = 80 if sm else 124 * 1460
                c["seed"] = 1200 + s
                c["data_writer"] = {"save_prediction_files": False, "save_monthly_files": True, "names": list(M.ERF_NAMES)}
                put(f"suite-amiphist-a{tok}-s{s}", c, f"0101 SST/ice and CO2, 1940-2064, seed {c['seed']}")
        elif g == "ocnalone":
            for src, t0, years, plan in (("0101", "1950-01-06T00:00:00", 65, {"on": 3, "off": 3, "e1000": 3}),
                                         ("0201", "1950-01-06T00:00:00", 65, {"on": 2, "off": 2}),
                                         ("pi", "0500-01-06T00:00:00", 70, {"on": 2, "off": 2})):
                for arm, n in plan.items():
                    for s in first(range(1, n + 1)):
                        ov = C.ocean_stepper_override()
                        if arm == "off":
                            ov["corrector"]["config"]["ocean_heat_content_correction"] = None
                        elif arm == "e1000":
                            ov["corrector"]["config"]["ocean_heat_content_correction"]["e_folding_depth"] = 1000.0
                        c = {"n_forward_steps": 20 if sm else years * C.STEPS_PER_YEAR, "forward_steps_in_memory": 10,
                             "checkpoint_path": C.ocn_ckpt(system["ocn"]), "stepper_override": ov, "logging": dict(C.LOGGING),
                             "loader": C.ocn_alone_loader(src, t0, years), "seed": 1300 + s,
                             "data_writer": {"save_prediction_files": False, "save_monthly_files": True,
                                             "names": list(PO.MONTHLY_OCN)}}
                        put(f"suite-ocn-{src}-{arm}-o{system['ocn']}-s{s}", c,
                            f"ocean alone on E3SM {src} fluxes from {t0}, {years} yr, heat correction {arm}, seed {1300 + s}")
        elif g == "extremes":
            C.MEMBERS["0301"]["segments"][0] = (*C.MEMBERS["0301"]["segments"][0][:3], LF0301)
            n = 0
            for mem, ks in EXT_ORDER:
                for i in ks:
                    n += 1
                    if sm and i != 1:
                        continue
                    c = make_ens.coupled_config(system, mem, "1980-01-06T00:00:00", 31, 12400 + n,
                                                {"atmosphere": ["Tat2m", "TS", "PS", "surface_precipitation_rate", "FLUT",
                                                                "FSUTOA", "U_3", "U_6"],
                                                 "ocean": ["sst", "ssh", "ocean_sea_ice_fraction", "iceVolumeTotal"]})
                    c["n_coupled_steps"] = 15 if sm else 2262
                    nc = {"name": "netcdf"}
                    f = [{"label": "t2m6h", "names": ["Tat2m"], "save_reference": False, "format": nc},
                         {"label": "daily", "names": ["surface_precipitation_rate", "Uat10m", "Vat10m"], "save_reference": False,
                          "format": nc, "time_coarsen": {"coarsen_factor": 4}}]
                    if n <= 16:
                        w = ("1980-02-01", "1980-02-28") if sm else PO.TC_WINDOW
                        f.append({"label": "tc6h", "names": list(PO.TC_ATM), "save_reference": False, "format": nc,
                                  "time_selection": {"start_time": w[0], "stop_time": w[1]}})
                    c["data_writer"]["atmosphere"]["files"] = copy.deepcopy(f)
                    put(f"suite-ext1980-{sysn}-{mem}-m{i}", c, f"extremes, {mem} 1980-01-06 to 2010-12, seed {12400 + n}")
        elif g in ("s2s", "mjofree"):
            block = [{"label": "daily", "names": list(DAILY), "save_reference": False, "format": {"name": "netcdf"},
                      "time_coarsen": {"coarsen_factor": 4}}]
            if g == "s2s":
                srcs = {os.path.basename(p)[:-5]: yaml.safe_load(open(p))
                        for p in sorted(glob.glob(f"{C.EVAL}/s2d/configs/{sysn}/*.yaml"))}
                assert len(srcs) == 78, len(srcs)
                steps = {"s": 12}
            else:
                srcs = {f"m{k}": make_ens.coupled_config(system, "0101", "1990-01-06T00:00:00", 20, 2600 + k) for k in range(1, 5)}
                steps = {"s": 1460}
            for nm, c in list(srcs.items())[: 1 if sm else None]:
                c.pop("experiment_dir", None)
                c["n_coupled_steps"] = 2 if sm else steps["s"]
                c["data_writer"] = {"ocean": {"save_prediction_files": False, "save_monthly_files": False},
                                    "atmosphere": {"save_prediction_files": False, "save_monthly_files": False, "files": copy.deepcopy(block)}}
                put(f"suite-{g}-{sysn}-{nm}", c, f"{g} {nm}, daily block, {c['n_coupled_steps']} coupled steps, seed {c['seed']}")
    print(f"{len(out)} configs")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system", nargs="?", default="rc3")
    ap.add_argument("--group", default=",".join(GROUPS))
    ap.add_argument("--forcing", action="store_true")
    ap.add_argument("--forcing-rev", action="store_true", help="write and check the up-and-down CO2 file only")
    ap.add_argument("--smoke", action="store_true", help="first member of every arm, a few steps (use separate dirs)")
    ap.add_argument("--configs-dir", default=C.CONFIGS)
    ap.add_argument("--runs-dir", default=C.RUNS)
    args = ap.parse_args()
    if args.forcing_rev:
        forcing_rev()
    elif args.forcing:
        forcing()
    else:
        build(args)
