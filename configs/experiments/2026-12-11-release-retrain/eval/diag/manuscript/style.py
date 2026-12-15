"""Shared paths and figure style for the manuscript-figure reproductions (figs 2, 4, 7 of the Part 4 overview).

Style copied from the manuscript repo's scripts/make_overview_figures.py (read-only source; rcParams, colours and the
save() convention are verbatim except that outputs go to N/eval/diag/out/manuscript/).
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[1]                       # N/eval
N = EVAL.parent                              # campaign dir
OUT = EVAL / "diag" / "out" / "manuscript"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = EVAL / "runs"
CACHE = EVAL / "diag" / "cache"
# manuscript repo (READ ONLY): evidence snapshots of the old numbers
MS = Path("/pscratch/sd/m/mahf708/e3sm-v3lr-emus/manuscript")
EV = MS / "evidence"
# old campaign (READ ONLY)
OLD = Path("/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0")

SYSTEMS = ["rc3", "a3e6-orc3"]
LABEL = {"rc3": "rc3 (release, re-run)", "a3e6-orc3": "a3e6-orc3 (candidate)", "abD2e2-orc3": "abD2e2-orc3"}

plt.rcParams.update({"font.size": 14, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight"})
BLUE, ORANGE, GREY, PURPLE = "#007C91", "#C66A16", "#565B61", "#7861A9"
# extra colours for the systems that the original figures did not have (old emulator curve stays BLUE)
SYSCOL = {"rc3": "#1B5E20", "a3e6-orc3": "#B0306A", "abD2e2-orc3": "#3B6FB6"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=180)
    plt.close(fig)


def dump(obj, name):
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def rng(v):
    import numpy as np
    v = np.atleast_1d(np.asarray(v, float))
    return {"mean": float(np.nanmean(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
            "n": int(np.isfinite(v).sum())}


def evidence_json(rel):
    return json.loads((EV / rel).read_text())


os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
