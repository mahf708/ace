#!/usr/bin/env python
"""Atmosphere-to-ocean fluxes on the ocean's 5-day axis, as the coupler builds them.

When coupled, the ocean is forced with the mean of the atmosphere's outputs over the
5 days it steps through. EAM's cell-mean fluxes differ from the ones MPAS receives
(under sea ice, and at coasts), so an ocean trained on MPAS fluxes is forced with
something else once coupled. This writes the coupler's version: for each ocean time
t, the mean of the 20 six-hourly EAM records in (t - 5 days, t], under the names and
in the units of the atmosphere emulator.

    python prepare_fluxes.py PREPARED_DIR --eam DIR --case CASE [--procs 8]

PREPARED_DIR is the output of prepare_ocean.py; one `flux/flux5d.YYYY-MM.nc` per month
is added to each segment. Ocean times without all 20 EAM records are dropped from the
end of a segment, and the new end is written to segments.json; a gap inside a segment
is an error.
"""

import argparse
import contextlib
import functools
import json
import multiprocessing
import pathlib
import re

import cftime
import numpy as np
import xarray as xr

from fme.core.dataset.cdf5 import _CDF5File

UNITS, CALENDAR = "days since 0001-01-01", "noleap"
NAMES = {  # emulator name: (EAM name, factor)
    "TAUX": ("TAUX", 1.0),
    "TAUY": ("TAUY", 1.0),
    "FSNS": ("FSNS", 1.0),
    "FLDS": ("FLDS", 1.0),
    "FLUS": ("FLUS", 1.0),
    "LHFLX": ("LHFLX", 1.0),
    "SHFLX": ("SHFLX", 1.0),
    "surface_precipitation_rate": ("PRECT", 1000.0),
    "frozen_precipitation_rate": ("PRECST", 1000.0),
}
N_RECORDS = 20


def read(f: _CDF5File, name: str, record: int | None) -> np.ndarray:
    layout = f.header.variables[name]
    out = np.empty(layout.slab_shape, layout.dtype)
    n = layout.slab_shape[0] if layout.slab_shape else 1
    f.read_slab(name, record if layout.is_record else None, 0, n, out)
    return out.astype(layout.native_dtype)


def eam_index(directory: pathlib.Path, case: str) -> dict[float, tuple[str, int]]:
    """Each six-hourly time (days) to its file and record."""
    index = {}
    rx = re.compile(re.escape(case) + r"\.eam\.h6\.\d{4}-\d{2}\.nc$")
    for path in sorted(p for p in directory.iterdir() if rx.match(p.name)):
        with contextlib.closing(_CDF5File(str(path))) as f:
            units = f.header.variables["time"].attrs["units"]
            raw = [float(read(f, "time", i)) for i in range(f.header.numrecs)]
        dates = cftime.num2date(raw, units, CALENDAR)
        for i, t in enumerate(cftime.date2num(dates, UNITS, CALENDAR)):
            index[round(float(t) * 4) / 4] = (str(path), i)
    return index


def write_month(
    item: tuple[pathlib.Path, list[float]], index: dict[float, tuple[str, int]]
) -> str:
    path, times = item
    sums = {n: [] for n in NAMES}
    lat = lon = None
    for t in times:
        records = [index[t - 0.25 * k] for k in range(N_RECORDS)]
        total = {n: 0.0 for n in NAMES}
        for file in sorted({r[0] for r in records}):
            with contextlib.closing(_CDF5File(file)) as f:
                if lat is None:
                    lat, lon = read(f, "lat", None), read(f, "lon", None)
                for i in (r[1] for r in records if r[0] == file):
                    for n, (eam_name, _) in NAMES.items():
                        total[n] = total[n] + read(f, eam_name, i).astype("f8")
        for n, (_, factor) in NAMES.items():
            sums[n].append((total[n] * factor / N_RECORDS).astype("f4"))
    ds = xr.Dataset(
        {n: (("time", "lat", "lon"), np.stack(v)) for n, v in sums.items()},
        coords={
            "time": ("time", np.array(times), {"units": UNITS, "calendar": CALENDAR}),
            "lat": lat,
            "lon": lon,
        },
    )
    encoding = {n: {"_FillValue": None} for n in NAMES}
    ds.to_netcdf(path, format="NETCDF3_64BIT", encoding=encoding)
    return path.name


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("prepared", type=pathlib.Path)
    p.add_argument("--eam", type=pathlib.Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--procs", type=int, default=8)
    args = p.parse_args()
    index = eam_index(args.eam, args.case)
    meta_path = args.prepared / "segments.json"
    meta = json.loads(meta_path.read_text())
    jobs, kept = [], []
    for segment in meta["segments"]:
        start = cftime.datetime.strptime(
            segment["start"], "%Y-%m-%dT%H:%M:%S", CALENDAR
        )
        t0 = cftime.date2num(start, UNITS, CALENDAR)
        times = [float(t0 + 5 * i) for i in range(segment["n"])]
        ok = [all(t - 0.25 * k in index for k in range(N_RECORDS)) for t in times]
        n = ok.index(False) if False in ok else len(ok)
        if any(ok[n:]):
            raise SystemExit(f"EAM records are missing inside {segment['dir']}")
        if n == 0:
            print(f"no EAM data for {segment['dir']}; dropped")
            continue
        times = times[:n]
        dates = cftime.num2date(times, UNITS, CALENDAR)
        segment["n"], segment["stop"] = n, dates[-1].strftime("%Y-%m-%dT%H:%M:%S")
        out = pathlib.Path(segment["dir"]) / "flux"
        out.mkdir(exist_ok=True)
        months: dict[str, list[float]] = {}
        for t, d in zip(times, dates):
            months.setdefault(f"{d.year:04d}-{d.month:02d}", []).append(t)
        jobs += [(out / f"flux5d.{m}.nc", ts) for m, ts in months.items()]
        kept.append(segment)
        print(segment)
    with multiprocessing.Pool(args.procs) as pool:
        for i, name in enumerate(
            pool.imap_unordered(functools.partial(write_month, index=index), jobs)
        ):
            print(f"{i + 1}/{len(jobs)} {name}", flush=True)
    meta.update(segments=kept, forcing="eam")
    meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
