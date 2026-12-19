"""Coupled rc3 with the ocean heat correction changed: off = none, e1000 = 1000 m e-folding depth, e250 = as shipped. Rules: notes/CORRECTION.md.

corr-{ctl,x2}-{off,e1000}-rc3-m5..8   preindustrial start 0500, 35 years as suite-x2-rc3 segment a (whose runs are the e250 arm), CO2 x1 and x2
corr-hist-{e250,off,e1000}-rc3-m1..4  E3SM 0101 from 1974-01-06, 41 years, scored over 1979-2014
    python -I eval/make_corr.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import common as C  # noqa: E402
import make_ens  # noqa: E402
import make_suite as S  # noqa: E402
import outputs as PO  # noqa: E402


def correction(cfg, arm):
    k = cfg["checkpoint_path"]["ocean_stepper_override"]["corrector"]["config"]
    assert k["ocean_heat_content_correction"]["e_folding_depth"] == 250.0
    if arm == "off":
        k["ocean_heat_content_correction"] = None
    elif arm == "e1000":
        k["ocean_heat_content_correction"]["e_folding_depth"] = 1000.0


def main():
    system, n = C.parse_system("rc3"), 0
    for m in (5, 6, 7, 8):
        for tag, how in (("ctl", None), ("x2", 2.0)):
            for arm in ("off", "e1000"):
                c = S.coupled_pi(system, "0500-01-06T00:00:00", 35, 600 + m, how, None)
                c["n_coupled_steps"] = 35 * 73 - 1  # ends with calendar year 34, as segment a of the main runs
                correction(c, arm)
                C.write_config(f"corr-{tag}-{arm}-rc3-m{m}", c, f"make_corr.py: piControl start 0500, 35 yr, CO2 {how or 1}x, heat correction {arm}, seed {600 + m}")
                n += 1
    for m in (1, 2, 3, 4):
        for arm in ("e250", "off", "e1000"):
            c = make_ens.coupled_config(system, "0101", "1974-01-06T00:00:00", 41, 2500 + m)
            correction(c, arm)
            PO.add_paper_outputs(c, m, "ens", outputs="paper")
            C.write_config(f"corr-hist-{arm}-rc3-m{m}", c, f"make_corr.py: 0101 from 1974, 41 yr, heat correction {arm}, seed {2500 + m}")
            n += 1
    print(n, "configs")


if __name__ == "__main__":
    main()
