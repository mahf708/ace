#!/usr/bin/env python
r"""Lay out HR MPAS FME output for training the Samudra ocean.

The loader needs each dataset to have a uniform 5-day axis, and the merged
streams to share it. This reads the time axes of the three streams, keeps the
times that all have, and splits them at gaps (header-only months, lost records)
into segments. For each segment it links the files into one directory and writes
the LANDFRAC / sea_surface_fraction files on the same axis, since those EAM
fields are absent from the MPAS output. `segments.json` describes the result.

    python prepare_ocean.py --case CASE --depth DIR --derived DIR --ice DIR \\
        --eam-file CASE.eam.h6.1950-01.nc --out DIR

As in the LR campaign, LANDFRAC is static and sea_surface_fraction is
1 - LANDFRAC. atmosphere_flux_fraction (for coupling) is not written here.
"""

import argparse
import contextlib
import json
import pathlib
import re

import cftime
import numpy as np
import xarray as xr

from fme.core.dataset.cdf5 import _CDF5File

STREAMS = {
    "depth": "mpaso.hist.am.fmeDepthCoarsening",
    "derived": "mpaso.hist.am.fmeDerivedFields",
    "ice": "mpassi.hist.am.fmeSeaiceDerivedFields",
}
STEP = 5.0


def read_times(path: pathlib.Path) -> np.ndarray:
    """Times in days since 0001-01-01 (noleap); empty for a header-only file."""
    with contextlib.closing(_CDF5File(str(path))) as f:
        h = f.header
        first = min(v.begin for v in h.variables.values() if v.is_record)
        if path.stat().st_size < first + h.numrecs * h.recsize or h.numrecs == 0:
            return np.array([])
        layout = h.variables["time"]
        out = np.empty((h.numrecs,), layout.dtype)
        for i in range(h.numrecs):
            f.read_slab("time", i, 0, 1, out[i : i + 1])
        dates = cftime.num2date(out.astype("f8"), layout.attrs["units"], "noleap")
    return cftime.date2num(dates, "days since 0001-01-01", "noleap")


def iso(t: float) -> str:
    d = cftime.num2date(t, "days since 0001-01-01", "noleap")
    return d.strftime("%Y-%m-%dT%H:%M:%S").replace(" ", "0")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--case", required=True)
    for s in STREAMS:
        p.add_argument(f"--{s}", type=pathlib.Path, required=True)
    p.add_argument("--eam-file", required=True, help="any EAM FME file, for LANDFRAC")
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()

    files: dict[str, dict[float, pathlib.Path]] = {}
    for s, name in STREAMS.items():
        rx = re.compile(
            rf"{re.escape(args.case)}\.{name}\.\d{{4}}-\d{{2}}\.remapped\.nc$"
        )
        files[s] = {}
        for f in sorted(getattr(args, s).iterdir()):
            if rx.match(f.name):
                times = read_times(f)
                if times.size == 0:
                    print(f"no records: {f.name}")
                for t in times:
                    files[s][round(float(t), 6)] = f
    common = sorted(set.intersection(*(set(v) for v in files.values())))
    if not common:
        raise SystemExit("no time is present in all three streams")
    for s in STREAMS:
        print(f"{s}: {len(files[s])} records, {len(files[s]) - len(common)} not shared")
    segments: list[list[float]] = [[common[0]]]
    for a, b in zip(common[:-1], common[1:]):
        if abs(b - a - STEP) > 1e-4:
            print(f"gap: {iso(a)} to {iso(b)}")
            segments.append([])
        segments[-1].append(b)

    with xr.open_dataset(args.eam_file, decode_times=False) as eam:
        land = eam.LANDFRAC.isel(time=0).clip(0.0, 1.0).values.astype("float32")
        lat, lon = eam.lat.values, eam.lon.values
    meta = []
    for i, times in enumerate(segments):
        root = args.out / f"segment{i}"
        for s in STREAMS:
            (root / s).mkdir(parents=True, exist_ok=True)
            for f in sorted({files[s][t] for t in times}):
                link = root / s / f.name
                link.unlink(missing_ok=True)
                link.symlink_to(f.resolve())
        (root / "aux").mkdir(exist_ok=True)
        dates = cftime.num2date(times, "days since 0001-01-01", "noleap")
        for year in sorted({d.year for d in dates}):
            t = [x for x, d in zip(times, dates) if d.year == year]
            shape = (len(t), *land.shape)
            ds = xr.Dataset(
                {
                    "LANDFRAC": (("time", "lat", "lon"), np.broadcast_to(land, shape)),
                    "sea_surface_fraction": (
                        ("time", "lat", "lon"),
                        np.broadcast_to(1.0 - land, shape),
                    ),
                },
                coords={
                    "time": (
                        "time",
                        np.array(t),
                        {"units": "days since 0001-01-01", "calendar": "noleap"},
                    ),
                    "lat": lat,
                    "lon": lon,
                },
            )
            enc = {v: {"zlib": True, "complevel": 4, "_FillValue": None} for v in ds}
            ds.to_netcdf(root / "aux" / f"landfrac5d.{year:04d}.nc", encoding=enc)
        meta.append(
            {
                "dir": str(root),
                "start": iso(times[0]),
                "stop": iso(times[-1]),
                "n": len(times),
            }
        )
        print(meta[-1])
    (args.out / "segments.json").write_text(
        json.dumps({"case": args.case, "segments": meta}, indent=1)
    )


if __name__ == "__main__":
    main()
