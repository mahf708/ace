"""Configs of the 2026 ENSO runs (notes/ENSO2026.md): hindcasts (10 members) and the 2026 starts (five runs of 10).

    python -I eval/enso2026/make_cfg.py hind|fcst [full|nouv|early]
"""
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, f"{os.path.dirname(HERE)}/s2d")
import common as C  # noqa: E402
import make_s2d as M  # noqa: E402

D = "/pscratch/sd/m/mahf708/enso2026"
NOV = f"{D}/landfrac5d-minus1d"


def config(ym, variant, seed):
    cfg = M.s2d_config(C.parse_system("rc3"), "A", "199005")
    ic = f"{D}/ic" + ("" if variant == "full" else f"-{variant}")
    cfg["initial_condition"] = {c: {"path": f"{ic}/{ym}/{c}_ic.nc"} for c in ("ocean", "atmosphere")}
    cfg["seed"] = seed
    if ym.endswith("11"):
        cfg["forcing_loader"]["ocean"]["dataset"]["data_path"] = NOV
    return cfg


def main():
    what, variant = sys.argv[1], (sys.argv[2:] or ["full"])[0]
    months = ("05",) if variant == "early" else ("05", "11")
    if what == "hind":
        todo = [(f"{y}{m}", f"{y}{m}", 101) for y in range(1980, 2026) for m in months]
    else:
        todo = [(f"2026{m}-s{s}", f"2026{m}", s) for m in months for s in (101, 111, 121, 131, 141)]
    for name, ym, seed in todo:
        C.write_config(name, config(ym, variant, seed), f"enso2026/make_cfg.py {what} {variant}",
                       configs_dir=f"{HERE}/configs/{variant}", runs_dir=f"{HERE}/runs/{variant}")
    print(len(todo), "configs")


if __name__ == "__main__":
    main()
