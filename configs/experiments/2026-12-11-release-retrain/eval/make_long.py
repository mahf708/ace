"""Write long diagnostic run configs (fme.coupled.evaluator) of one SYSTEM: piControl (R4) and, later, uninterrupted
1940-2064 runs (R2). notes/DIAG-PORT-PLAN.md section 2 item 4 and Phase 1b/2b.

    python -I eval/make_long.py SYSTEM --kind pi [--members 1-6] [--years Y] [--daily] [--configs-dir D] [--runs-dir D]

--kind pi: E3SM piControl (common.MEMBERS["pi"]: the take-2 / trintbilin run restored from HPSS, data 0500-01 ..
  0571-01, constant 1850 forcing). Members (old R4 design, O/scripts/picontrol/make_configs.py + the 70-yr pair):
      m1..m4  start 0500/0510/0520/0530-01-06, 40 yr
      m5, m6  start 0500-01-06, 70 yr (ends 0570-01-06)
  seed 600 + k. Output: the paper3d set (eval/outputs.py: 26 atmosphere + 80 ocean monthly fields incl. 3-D u/v/S)
  plus, with --daily, the daily atmosphere block (target file for m1 only). Run names pi-<SYSTEM>-m<k>.
  Cost: 4 x 40 + 2 x 70 = 300 yr, ~23 GPU-h; the 70-yr members take ~5.3 h on one GPU (needs a pool with >= 7 h left).
--kind roll: R2, uninterrupted 0101 runs 1940-01-06 -> 2064-01-06 (124 yr) as ONE run each (not the two chained
  halves of the plan: fme inference does not resume, but the 24- and 12-node pools have >= 12 h left, so a single run
  fits; the task carries a walltime guard instead). Members m1..m8, seed 500 + k (plan: 501-508), paper3d set.
  Cost: 8 x 124 = 992 yr, ~75 GPU-h, ~9.5-10.5 h wall per run. Run names roll-<SYSTEM>-m<k>.
--kind le: R1, the ENS25 large ensemble (O/notes/ENS25.md): 25 members from E3SM 0101 at 1950-01-06, 114 yr
  (8322 steps, to 2064-01-06), seed 2500 + k as in the old ENS25 (seeds are the only difference between members),
  monthly paper set (2-D; no 3-D ocean). Run names le-<SYSTEM>-m<k>. Cost: 25 x 114 = 2850 yr, ~54 node-h,
  ~9-10 h wall per run (task needs a pool with >= 11 h left).
--years shortens every run (smoke tests; use a separate --configs-dir / --runs-dir).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402
import make_ens  # noqa: E402
import outputs as PO  # noqa: E402

PI_MEMBERS = {1: ("0500", 40), 2: ("0510", 40), 3: ("0520", 40), 4: ("0530", 40), 5: ("0500", 70), 6: ("0500", 70)}
PI_SEED0 = 600
ROLL_T0, ROLL_YEARS, ROLL_SEED0 = "1940-01-06T00:00:00", 124, 500
LE_T0, LE_YEARS, LE_SEED0 = "1950-01-06T00:00:00", 114, 2500


def _members(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system")
    ap.add_argument("--kind", required=True, choices=("pi", "roll", "le"))
    ap.add_argument("--members", default="1-6", help="k or k1-k2")
    ap.add_argument("--years", type=float, default=None, help="shorten every run (smoke tests)")
    ap.add_argument("--daily", action="store_true")
    ap.add_argument("--configs-dir", default=C.CONFIGS)
    ap.add_argument("--runs-dir", default=C.RUNS)
    a = ap.parse_args(argv)
    system = C.parse_system(a.system)
    for p in (system["atm_ckpt"], system["ocn_ckpt"]):
        if not os.path.exists(p):
            print(f"warning: checkpoint not there yet: {p}", file=sys.stderr)
    out = []
    if a.kind == "le":
        for k in _members(a.members if a.members != "1-6" else "1-25"):
            years = a.years or LE_YEARS
            name = f"le-{a.system}-m{k}"
            cfg = make_ens.coupled_config(system, "0101", LE_T0, years, LE_SEED0 + k)
            PO.add_paper_outputs(cfg, k, "ens", daily=False, outputs="paper")
            hdr = (f"make_long.py: system {a.system} (atm {system['atm_ckpt']}, ocean {system['ocn_ckpt']}, "
                   f"variant '{system['variant'] or 'rc3 as shipped'}'), ENS25 member from 0101 at {LE_T0}, member {k}, "
                   f"{years:g} yr, seed {LE_SEED0 + k}; outputs: {PO.describe(k, 'ens', False, False, 'paper')}")
            out.append(C.write_config(name, cfg, hdr, a.configs_dir, a.runs_dir))
        print("\n".join(out))
        return out
    if a.kind == "roll":
        for k in _members(a.members if a.members != "1-6" else "1-8"):
            years = a.years or ROLL_YEARS
            name = f"roll-{a.system}-m{k}"
            cfg = make_ens.coupled_config(system, "0101", ROLL_T0, years, ROLL_SEED0 + k)
            PO.add_paper_outputs(cfg, k, "roll", daily=a.daily, outputs="paper3d")
            hdr = (f"make_long.py: system {a.system} (atm {system['atm_ckpt']}, ocean {system['ocn_ckpt']}, "
                   f"variant '{system['variant'] or 'rc3 as shipped'}'), uninterrupted 0101 from {ROLL_T0}, member {k}, "
                   f"{years:g} yr, seed {ROLL_SEED0 + k}; outputs: {PO.describe(k, 'roll', a.daily, False, 'paper3d')}")
            out.append(C.write_config(name, cfg, hdr, a.configs_dir, a.runs_dir))
        print("\n".join(out))
        return out
    for k in _members(a.members):
        start, years = PI_MEMBERS[k]
        years = a.years or years
        t0 = f"{start}-01-06T00:00:00"
        name = f"pi-{a.system}-m{k}"
        cfg = make_ens.coupled_config(system, "pi", t0, years, PI_SEED0 + k)
        PO.add_paper_outputs(cfg, k, "pi", daily=a.daily, outputs="paper3d")
        hdr = (f"make_long.py: system {a.system} (atm {system['atm_ckpt']}, ocean {system['ocn_ckpt']}, "
               f"variant '{system['variant'] or 'rc3 as shipped'}'), E3SM piControl from {t0}, member {k}, "
               f"{years:g} yr, seed {PI_SEED0 + k}; outputs: {PO.describe(k, 'pi', a.daily, False, 'paper3d')}")
        out.append(C.write_config(name, cfg, hdr, a.configs_dir, a.runs_dir))
    print("\n".join(out))
    return out


if __name__ == "__main__":
    main()
