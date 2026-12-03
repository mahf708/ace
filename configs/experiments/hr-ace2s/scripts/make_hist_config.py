#!/usr/bin/env python
r"""Write a training config for a coupled historical HR run from config-train-hr.yaml.

The model, loss and optimization are the base config's. Only the data change:
the directory, the file pattern, the stats, and the time splits, which are laid
out from the months actually present:

    train       second month of the run .. (Y - 3), skipping the first month
    validation  year Y - 2
    test        years Y - 1 and Y, used by nothing here

with Y the last complete year. Inline inference starts from 8 dates inside the
training period, as in the base config.

The config is written only if the data passed
/lcrc/group/e3sm/ac.ngmahfouz/fme-hr-validation (no FAIL in findings.json) and
the months are contiguous. The validator's `findings.json` and `inventory.json`
must be for this case and tape, and cover every month used. --allow-unvalidated
skips that check, for smoke tests only.

    python scripts/make_hist_config.py --data-dir DIR --case v3.HR.hist-1950_0035 \
        --stats-dir STATS --validation OUT --out config-train-hr-hist.yaml

--co2 adds `global_mean_co2` (the file's co2vmr) as a network input. It is off by
default: in a transient run CO2 rises monotonically, so over 10-20 years it only
encodes the date, and the network cannot separate the two.
"""

import argparse
import json
import pathlib
import re

BASE = pathlib.Path(__file__).resolve().parents[1] / "config-train-hr.yaml"
BASE_DATA = "/pscratch/sd/m/mahf708/hr-data/v3.HR.F2010.aigo.PD.y1/eam.h0"
BASE_PATTERN = "v3.HR.F2010.aigo.PD.y1.eam.h0.*.nc"
BASE_STATS = "/pscratch/sd/m/mahf708/hr-data/stats-2026-10-19/train-stride4"


def months_present(data_dir: pathlib.Path, prefix: str) -> list[int]:
    """Months of the case's files, as 12 * year + (month - 1)."""
    rx = re.compile(re.escape(prefix) + r"(\d{4})-(\d{2})\.nc$")
    found = [m for f in data_dir.iterdir() if (m := rx.match(f.name))]
    return sorted(12 * int(m[1]) + int(m[2]) - 1 for m in found)


def check_validated(out: pathlib.Path, case: str, tape: str, months: list[int]):
    inventory = json.loads((out / "inventory.json").read_text())
    name = inventory.get("casename")
    if name != case or inventory["tape"] != tape:
        raise SystemExit(f"{out} validates {name} {inventory['tape']}, not {case}")
    findings = json.loads((out / "html" / "findings.json").read_text())
    fails = [
        f for f in findings if f["lev"] == "FAIL" and f["stream"] in ("eam", "all")
    ]
    if fails:
        lines = "\n".join(
            f"  {f['check']} {f['date']} {f['file']}: {f['detail']}" for f in fails[:10]
        )
        raise SystemExit(
            f"{len(fails)} validation failure(s) in the EAM tape:\n{lines}"
        )
    scanned = {
        12 * e["y"] + e["m"] - 1
        for e in inventory["inv"]["eam"]
        if e["status"] == "ok"
        and (out / "scan" / f"{e['name']}.{e['where']}.npz").exists()
    }
    missing = sorted(set(months) - scanned)
    if missing:
        first = missing[0]
        raise SystemExit(
            f"{len(missing)} month(s) used here were not validated, first "
            f"{first // 12:04d}-{first % 12 + 1:02d}"
        )


def replace(text: str, old: str, new: str, count: int) -> str:
    if text.count(old) != count:
        raise SystemExit(
            f"expected {count} of {old!r} in {BASE}, found {text.count(old)}"
        )
    return text.replace(old, new)


def build(text: str, args, months: list[int]) -> tuple[str, list[int]]:
    first = months[0] + 1  # the first month holds the cold start of the averages
    last_year = (months[-1] + 1) // 12 - 1  # last year whose December is present
    train_stop, val_year = last_year - 3, last_year - 2
    train_years = train_stop - first // 12 + 1
    if train_years < 2:
        raise SystemExit(f"only {train_years} training year(s); need at least 2")
    used = list(range(months[0], 12 * (last_year + 1)))
    gaps = sorted(set(used) - set(months))
    if gaps:
        raise SystemExit(
            f"{len(gaps)} missing month(s), first "
            f"{gaps[0] // 12:04d}-{gaps[0] % 12 + 1:02d}"
        )
    prefix = f"{args.case}.eam.{args.tape}."
    text = replace(text, BASE_DATA, str(args.data_dir), 3)
    text = replace(text, BASE_PATTERN, prefix + "*.nc", 1)
    text = replace(text, BASE_STATS, str(args.stats_dir), 4)
    # splits
    text = replace(
        text,
        "'0001-02-01T00:00:00'",
        f"'{first // 12:04d}-{first % 12 + 1:02d}-01T00:00:00'",
        1,
    )
    text = replace(
        text, "'0013-12-31T18:00:00'", f"'{train_stop:04d}-12-31T18:00:00'", 1
    )
    text = replace(text, "'0014-01-01T00:00:00'", f"'{val_year:04d}-01-01T00:00:00'", 1)
    text = replace(text, "'0014-12-31T18:00:00'", f"'{val_year:04d}-12-31T18:00:00'", 1)
    # 8 inline-inference starts, alternating January and July, all 90-day
    # rollouts ending inside the training period
    old = re.search(r"        times:\n((?:        - '.*'\n)+)", text)
    assert old is not None
    y0 = first // 12 + (first % 12 > 0)
    span = max(train_stop - y0, 0)
    starts = [
        f"{y0 + round(i * span / 7):04d}-{'01' if i % 2 == 0 else '07'}-01"
        for i in range(8)
    ]
    if len(set(starts)) < 8:
        starts = [
            f"{y0 + i // 4 % (span + 1):04d}-{1 + 3 * (i % 4):02d}-01" for i in range(8)
        ]
        starts = sorted(set(starts))
        if len(starts) < 8:
            raise SystemExit("training period too short for 8 inference starts")
    text = text.replace(old[1], "".join(f"        - '{s}T00:00:00'\n" for s in starts))
    header_end = text.index("experiment_dir:")
    co2 = "with" if args.co2 else "without"
    text = (
        "# Generated by scripts/make_hist_config.py from config-train-hr.yaml: edit\n"
        "# that file and rerun the generator.\n"
        f"# Data: {args.case} ({args.tape}), {co2} CO2 input.\n"
        f"# train {first // 12:04d}-{first % 12 + 1:02d} .. {train_stop:04d}-12, "
        f"validation {val_year:04d}, "
        f"test {val_year + 1:04d}-{last_year:04d} (unused here).\n"
        "# Transient forcing: validation and test are later years than training.\n"
    ) + text[header_end:]
    if args.co2:
        anchor = "        rename: &rename\n"
        text = replace(text, anchor, anchor + "          co2vmr: global_mean_co2\n", 1)
        text = replace(
            text,
            "      in_names: &in_names\n",
            "      in_names: &in_names\n      - global_mean_co2\n",
            1,
        )
    return text, used


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-dir", type=pathlib.Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--tape", default="h6")
    p.add_argument("--stats-dir", type=pathlib.Path, required=True)
    p.add_argument("--validation", type=pathlib.Path, help="the validator's --out")
    p.add_argument("--allow-unvalidated", action="store_true")
    p.add_argument("--co2", action="store_true", help="global_mean_co2 as an input")
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    months = months_present(args.data_dir, f"{args.case}.eam.{args.tape}.")
    if not months:
        raise SystemExit(
            f"no {args.case}.eam.{args.tape}.YYYY-MM.nc in {args.data_dir}"
        )
    text, used = build(BASE.read_text(), args, months)
    if not args.allow_unvalidated:
        if args.validation is None:
            raise SystemExit("--validation is required (or --allow-unvalidated)")
        check_validated(args.validation, args.case, args.tape, used)
    args.out.write_text(text)
    print(f"wrote {args.out}\n" + "\n".join(text.splitlines()[:5]))


if __name__ == "__main__":
    main()
