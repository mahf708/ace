"""Write the release-criteria ensemble configs (fme.coupled.evaluator) of one SYSTEM.

    python -I eval/make_ens.py SYSTEM [--starts 1990,1950,2040,0201] [--members N | --tier 1|2] [--years Y]
                                      [--outputs criteria|paper|paper3d] [--daily] [--tc]
                                      [--configs-dir D] [--runs-dir D]

SYSTEM: see eval/common.py (rc3, a1e10-o2e50, a1e10-onr2e50, a1e10-orc3, ...). Starts and member counts default to
tier 2 of eval/selection.yaml (1990 x8 40 yr, 1950 x8 40 yr, 2040 x8 24 yr, 0201 x4 40 yr); --tier 1 = 1990 x4.
Member k of a start has seed = seed0 + k - 1 (101, 201, 301, 401), one member per run, exactly as the old
ens-<tag>-e<E>-<start>-<ocean>-m<k> configs. Output: <configs-dir>/ens-<SYSTEM>-<start>-m<k>.yaml with
experiment_dir <runs-dir>/ens-<SYSTEM>-<start>-m<k> (defaults eval/configs, eval/runs).
--years shortens every run (smoke tests; write those to a separate --configs-dir/--runs-dir so they are never
mistaken for criteria runs).

The entry point is fme.coupled.evaluator, not fme.coupled.inference: it runs the same free-running coupled
inference from E3SM's state but also loads E3SM's own series for the same dates, and the scorer's E3SM reference
(trend, heat uptake, biases) is the run's `target` source in ocean/annual_diagnostics.nc, as in the old campaign.

--outputs paper|paper3d (notes/DIAG-PORT-PLAN.md section 2; eval/outputs.py): the same runs (same seeds, so the same
trajectories when the code is the same) with the paper output set: 26 atmosphere + 26 ocean monthly fields (paper3d:
+ 54 3-D ocean u/v/S levels), --daily adds the daily atmosphere block (members 1-8; target file for member 1 only),
--tc the 6-hourly TC block 1995-2004. Run names get a suffix so the criteria runs are never touched:
ens-<SYSTEM>-<start>-po-m<k> (paper) / -po3-m<k> (paper3d). score.py's name pattern ignores them.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402
import outputs as PO  # noqa: E402

# Monthly means kept (old tier 2 kept ocean [sst, ice] + atmosphere [Tat2m, FSUTOA]); added: TS, TAUX, TAUY, LHFLX
# for the monthly collapse monitor, and the ice field also feeds the spurious open-ocean ice count.
MONTHLY = {"ocean": ["sst", "ocean_sea_ice_fraction"],
           "atmosphere": ["Tat2m", "FSUTOA", "TS", "TAUX", "TAUY", "LHFLX"]}
AGGREGATOR = {"log_histograms": False, "log_video": False, "log_extended_video": False,
              "log_zonal_mean_images": False, "log_seasonal_means": False, "log_global_mean_time_series": True,
              "log_global_mean_norm_time_series": False}


def coupled_config(system: dict, member: str, t0: str, years: float, seed: int, monthly=MONTHLY) -> dict:
    return {
        "n_coupled_steps": int(round(years * C.STEPS_PER_YEAR)),
        "coupled_steps_in_memory": 1,
        "seed": seed,
        "checkpoint_path": C.coupled_checkpoint_block(system),
        "logging": dict(C.LOGGING),
        "loader": C.coupled_loader(member, t0, years),
        "data_writer": {comp: {"save_prediction_files": False, "save_monthly_files": bool(monthly),
                               **({"names": list(monthly[comp])} if monthly else {})}
                        for comp in ("ocean", "atmosphere")},
        "aggregator": dict(AGGREGATOR),
    }


def main(argv=None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system")
    ap.add_argument("--starts", default=None, help="comma list (default: all starts of the tier)")
    ap.add_argument("--tier", type=int, default=2, choices=(1, 2))
    ap.add_argument("--members", type=int, default=None, help="members per start (default: the tier's count)")
    ap.add_argument("--first-member", type=int, default=1)
    ap.add_argument("--years", type=float, default=None, help="shorten every run (smoke tests)")
    ap.add_argument("--outputs", default="criteria", choices=("criteria", *PO.SETS))
    ap.add_argument("--daily", action="store_true", help="daily atmosphere block (paper outputs only)")
    ap.add_argument("--tc", action="store_true", help="6-hourly TC block 1995-2004 (paper outputs only)")
    ap.add_argument("--configs-dir", default=C.CONFIGS)
    ap.add_argument("--runs-dir", default=C.RUNS)
    a = ap.parse_args(argv)
    system = C.parse_system(a.system)
    if a.outputs == "criteria" and (a.daily or a.tc):
        ap.error("--daily / --tc need --outputs paper or paper3d")
    sfx = "" if a.outputs == "criteria" else f"-{PO.SUFFIX[a.outputs]}"
    for p in (system["atm_ckpt"], system["ocn_ckpt"]):
        if not os.path.exists(p):
            print(f"warning: checkpoint not there yet: {p}", file=sys.stderr)
    tier = C.SELECTION[f"tier{a.tier}"]["members"]
    starts = a.starts.split(",") if a.starts else list(tier)
    out = []
    for start in starts:
        s = C.SELECTION["starts"][start]
        years = a.years or s["years"]
        n = a.members or tier.get(start) or C.SELECTION["tier2"]["members"][start]
        for k in range(a.first_member, a.first_member + n):
            name = f"ens-{a.system}-{start}{sfx}-m{k}"
            cfg = coupled_config(system, s["member"], s["time"], years, s["seed0"] + k - 1)
            hdr = (f"make_ens.py: system {a.system} (atm {system['atm_ckpt']}, ocean {system['ocn_ckpt']}, "
                   f"variant '{system['variant'] or 'rc3 as shipped'}'), start {start} (member {s['member']}), "
                   f"member {k}, {years:g} yr")
            if a.outputs != "criteria":
                PO.add_paper_outputs(cfg, k, "ens", daily=a.daily, tc=a.tc, outputs=a.outputs)
                hdr += f"; outputs: {PO.describe(k, 'ens', a.daily, a.tc, a.outputs)} (eval/outputs.py)"
            out.append(C.write_config(name, cfg, hdr, a.configs_dir, a.runs_dir))
    print("\n".join(out))
    return out


if __name__ == "__main__":
    main()
