#!/usr/bin/env python
r"""The ocean fields the coupler holds for the atmosphere, one file set per segment.

For each gap-free segment of prepare_ocean.py (hr-samudra experiment) this writes
`held/held5d.YYYY.nc` with `sst` (degC, as MPAS writes it), `iceAreaTotal` and the
ocean's `mask_2d`, on exactly the segment's 5-day times. The MPAS streams cannot be
used for that directly: a held source may not be subset, and its streams must
share their times, which the raw monthly files around a gap do not (e.g. the sea
ice lacks a record the ocean has).

    python prepare_held.py OCEAN_PREPARED [--procs 8]
"""

import argparse
import json
import multiprocessing
import pathlib

import cftime
import numpy as np
import xarray as xr

UNITS, CALENDAR = "days since 0001-01-01", "noleap"
STREAMS = {  # stream dir: (file pattern, variables)
    "derived": ("mpaso.hist.am.fmeDerivedFields", ["sst"]),
    "ice": ("mpassi.hist.am.fmeSeaiceDerivedFields", ["iceAreaTotal"]),
}


def times_of(segment: dict) -> np.ndarray:
    t0 = cftime.date2num(
        cftime.datetime.strptime(segment["start"], "%Y-%m-%dT%H:%M:%S", CALENDAR),
        UNITS,
        CALENDAR,
    )
    return t0 + 5.0 * np.arange(segment["n"])


def write_year(job: tuple) -> str:
    case, seg_dir, year, times = job
    out = pathlib.Path(seg_dir) / "held" / f"held5d.{year:04d}.nc"
    if out.exists():
        return f"exists {out.name}"
    fields: dict = {}
    mask = lat = lon = None
    for stream, (pattern, names) in STREAMS.items():
        # end-stamped records can sit in a neighbouring month's file
        months = [f"{year - 1:04d}-12"] + [f"{year:04d}-{m:02d}" for m in range(1, 13)]
        months.append(f"{year + 1:04d}-01")
        files = [
            f
            for m in months
            if (
                f := pathlib.Path(seg_dir)
                / stream
                / f"{case}.{pattern}.{m}.remapped.nc"
            ).exists()
        ]
        parts = []
        for f in files:
            with xr.open_dataset(f, decode_times=False) as one:
                if one.sizes.get("time", 0) == 0:
                    continue
                keep = names + (["mask_2d"] if "mask_2d" in one else [])
                parts.append(one[keep].load())
        ds = xr.concat(
            parts, dim="time", data_vars="minimal", coords="minimal", compat="override"
        )
        if True:
            t = cftime.date2num(
                cftime.num2date(ds["time"].values, ds["time"].attrs["units"], CALENDAR),
                UNITS,
                CALENDAR,
            )
            index = {}
            for i, v in enumerate(t):
                index.setdefault(round(float(v), 6), i)
            missing = [x for x in times if round(float(x), 6) not in index]
            if missing:
                raise SystemExit(
                    f"{stream} {year}: {len(missing)} segment time(s) missing"
                )
            pick = [index[round(float(x), 6)] for x in times]
            for name in names:
                fields[name] = ds[name].isel(time=pick).load()
            if "mask_2d" in ds:
                mask = (
                    ds["mask_2d"].isel(time=0)
                    if "time" in ds["mask_2d"].dims
                    else ds["mask_2d"]
                )
            lat, lon = ds["lat"].values, ds["lon"].values
    attrs = {"units": UNITS, "calendar": CALENDAR}
    out_ds = xr.Dataset(
        {
            k: (("time", "lat", "lon"), v.values.astype("float32"), v.attrs)
            for k, v in fields.items()
        },
        coords={"time": ("time", np.asarray(times), attrs), "lat": lat, "lon": lon},
    )
    out_ds["mask_2d"] = (("lat", "lon"), mask.values, mask.attrs)
    # end-stamped 5-day means: the bounds end at the stamp
    out_ds["time_bnds"] = (
        ("time", "nbnd"),
        np.stack([np.asarray(times) - 5.0, np.asarray(times)], 1),
    )
    out_ds["time"].attrs["bounds"] = "time_bnds"
    tmp = out.with_suffix(".part")
    out_ds.to_netcdf(tmp, format="NETCDF3_64BIT")
    tmp.rename(out)
    return f"wrote {out.name} ({len(times)} records)"


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("prepared", type=pathlib.Path)
    p.add_argument("--procs", type=int, default=8)
    args = p.parse_args()
    meta = json.loads((args.prepared / "segments.json").read_text())
    jobs = []
    for segment in meta["segments"]:
        (pathlib.Path(segment["dir"]) / "held").mkdir(exist_ok=True)
        times = times_of(segment)
        years = np.array([d.year for d in cftime.num2date(times, UNITS, CALENDAR)])
        for year in np.unique(years):
            jobs.append((meta["case"], segment["dir"], int(year), times[years == year]))
    with multiprocessing.Pool(args.procs) as pool:
        for line in pool.imap_unordered(write_year, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
