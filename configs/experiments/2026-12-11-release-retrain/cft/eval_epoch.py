#!/usr/bin/env python3
"""Per-epoch evaluation of the CFT arm-B runs (notes/review/2026-12-13-cft-plan/SYNTHESIS.md). Idempotent: re-run it
(hourly check-in) and it does whatever is new. Wrapper: cft/eval_epoch.sh (sets the venv).

    python -I cft/eval_epoch.py queue [--dry-run]   (--dry-run: still writes configs; no extract, commit or queue)
        for every arm in eval/common.CFT_ATM and every EMA epoch E present in runs/<run>/training_checkpoints/:
        1. extract the atmosphere (scripts/coupled/create_decoupled_checkpoint.py, the run's frozen src, atomic)
           -> runs/<run>/atm-ema<E>.tar  (token b<D|S><k>e<E>, e.g. bD1e1; system ab<..>e<E>-orc3)
        2. write configs: make_gates.py atm (alone, probes, L6 seeds 1,2,3), make_gates.py cpl <tok>-orc3 with
           --cpl-seeds 101..106, make_co2.py --core, s2d/make_mini.py <tok>-orc3
        3. commit those config paths only, write the pool tasks with eval/make_task.py and move them to pool/tasks/:
             54-cft-atm-gates-e<E>[-<arms>]  54-cft-cpl-screen-e<E>[-<arms>]  57-cft-co2core-e<E>[-<arms>]
             59-cft-mini-s2d-e<E>[-<arms>]   (once: 54-cft-a3e6-l6seeds, the parent's L6 seeds 2,3)
        Markers logs/cft-eval/queued/<kind>-<tok> record what is queued.
    python -I cft/eval_epoch.py score [--epochs 1,2]
        runs the scorers on finished runs (eval/gates.py atm/cpl, eval/co2.py, eval/s2d/score_mini.py: each only once
        its runs are all DONE and its result file is missing), the ENSO feedbacks (notes/review/2026-12-13-enso
        extract_emu/analyze; npz cache in notes/review/2026-12-13-cft-plan/enso-data/), and writes the per-epoch
        table notes/review/2026-12-13-cft-plan/B-epochs.md with the kill-rule assessment (report only).
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, f"{EXP}/eval")
import common as C  # noqa: E402

PY = [f"{C.VENV}/bin/python", "-I"]
RUNS = f"{EXP}/runs"
POOL = f"{EXP}/pool"
MARK = f"{EXP}/logs/cft-eval/queued"
LOGD = f"{EXP}/logs/cft-eval"
PLAN = f"{EXP}/notes/review/2026-12-13-cft-plan"
ENSO = f"{EXP}/notes/review/2026-12-13-enso"
ENSO_CACHE = f"{PLAN}/enso-data"
OCN = "orc3"  # deploy ocean (Se50)
CPL_SEEDS = (101, 102, 103, 104, 105, 106)
L6_SEEDS = (1, 2, 3)
PARENT = "3e6"
KINDS = {"atm-gates": "54", "cpl-screen": "54", "co2core": "57", "mini-s2d": "59", "cpl-own": "54", "ocn-gate": "57"}
NODES = {"atm-gates": 3, "cpl-screen": 4, "co2core": 4, "mini-s2d": None, "cpl-own": 2, "ocn-gate": 1}
OCN_KINDS = ("cpl-own", "ocn-gate")  # only arms whose ocean trains (C.CFT_OCN): own-ocean screens, ocean-alone gate


def sh(cmd, **kw):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw).stdout


def epochs_of(arm):
    run = f"{RUNS}/{C.CFT_ATM[arm]}"
    eps = (int(os.path.basename(p)[9:13]) for p in glob.glob(f"{run}/training_checkpoints/ema_ckpt_0*.tar"))
    return sorted(e for e in eps if e <= 4 or e % 2 == 0)  # 12-14: X14 extended to e10; screen e6/e8/e10 only


def extract(arm, e, dry):
    """atmosphere of every arm; also the ocean of arms in C.CFT_OCN. True when all needed files exist."""
    ok = extract_one(arm, e, dry, "atmosphere")
    if arm in C.CFT_OCN:
        ok = extract_one(arm, e, dry, "ocean") and ok
    return ok


def extract_one(arm, e, dry, comp):
    run = f"{RUNS}/{C.CFT_ATM[arm]}"
    out = C.cft_atm_path(arm, e) if comp == "atmosphere" else C.cft_ocn_path(arm, e)
    if os.path.exists(out):
        return True
    if dry:
        print(f"would extract {arm} e{e} -> {out}")
        return False
    src = f"{run}/training_checkpoints/ema_ckpt_{e:04d}.tar"
    tmp = f"{out}.tmp{os.getpid()}"
    os.makedirs(LOGD, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f"{run}/src", OMP_NUM_THREADS="8", CUDA_VISIBLE_DEVICES="")
    # not -I: PYTHONPATH must select the run's frozen fme (peak RSS ~5.3 GB measured on e1: fine on a login node)
    cmd = ["/usr/bin/time", "-v", PY[0], f"{C.REPO}/scripts/coupled/create_decoupled_checkpoint.py",
           "--component", comp, "--input_path", src, "--output_path", tmp]
    log = f"{LOGD}/extract-{arm}-e{e}.log" if comp == "atmosphere" else f"{LOGD}/extract-{arm}-e{e}-{comp}.log"
    with open(log, "w") as f:
        rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=run).returncode
    if rc != 0 or not os.path.exists(tmp):
        print(f"EXTRACT FAILED {arm} e{e} {comp} (log {log})")
        if os.path.exists(tmp):
            os.remove(tmp)
        return False
    os.replace(tmp, out)
    print(f"extracted {arm} e{e} {comp} -> {out}")
    return True


def configs_for(kind, toks):
    """Generate the configs of one kind for atm tokens; return their paths."""
    systems = [f"a{t}-{OCN}" for t in toks]
    if kind == "atm-gates":
        out = sh([*PY, f"{C.EVAL}/make_gates.py", "atm", *toks, "--l6-seeds", ",".join(map(str, L6_SEEDS))])
    elif kind == "cpl-screen":
        out = sh([*PY, f"{C.EVAL}/make_gates.py", "cpl", *systems, "--cpl-seeds", ",".join(map(str, CPL_SEEDS))])
    elif kind == "cpl-own":
        own = [f"a{t}-o{t}" for t in toks]
        out = sh([*PY, f"{C.EVAL}/make_gates.py", "cpl", *own, "--cpl-seeds", ",".join(map(str, CPL_SEEDS))])
    elif kind == "ocn-gate":
        out = sh([*PY, f"{C.EVAL}/make_gates.py", "ocn", *toks])
    elif kind == "co2core":
        out = sh([*PY, f"{C.EVAL}/make_co2.py", *toks, "--core"])
    elif kind == "mini-s2d":
        sh([*PY, f"{C.EVAL}/s2d/make_mini.py", ",".join(systems)])
        return [p for s in systems for p in sorted(glob.glob(f"{C.EVAL}/s2d/mini/configs/{s}/*.yaml"))]
    return [l.strip() for l in out.splitlines() if l.strip().endswith(".yaml")]


def commit(paths, msg, dry):
    rel = [os.path.relpath(p, C.REPO) for p in paths]
    if dry:
        return
    sh(["git", "-C", C.REPO, "add", "--", *rel])
    if subprocess.run(["git", "-C", C.REPO, "diff", "--cached", "--quiet", "--", *rel]).returncode:
        sh(["git", "-C", C.REPO, "commit", "-q", "-m", msg, "--", *rel])


def queue_task(kind, name, cfgs, dry):
    prio = KINDS[kind]
    for d in (f"{POOL}/tasks", f"{POOL}/done", C.TASKS):
        if os.path.exists(f"{d}/{prio}-{name}.sh") or os.path.exists(f"{d}/{prio}-{name}"):
            print(f"task {prio}-{name} exists in {d}; not re-queued")
            return
    if dry:
        print(f"would queue {prio}-{name} ({len(cfgs)} configs)")
        return
    if kind == "mini-s2d":
        systems = sorted({os.path.basename(os.path.dirname(p)) for p in cfgs})
        cmd = [*PY, f"{C.EVAL}/s2d/make_mini.py", ",".join(systems), "--task", prio, "--task-name", name]
    else:
        cmd = [*PY, f"{C.EVAL}/make_task.py", prio, name, *cfgs]
    if NODES[kind]:
        cmd += ["--nodes", str(NODES[kind])]
    sh(cmd)
    os.rename(f"{C.TASKS}/{prio}-{name}.sh", f"{POOL}/tasks/{prio}-{name}.sh")
    print(f"QUEUED pool/tasks/{prio}-{name}.sh ({len(cfgs)} configs)")


def cmd_queue(a):
    os.makedirs(MARK, exist_ok=True)
    # parent baseline: only the extra L6 seeds are missing (gates, CO2 core, 6-seed screens, mini-S2D exist)
    if not os.path.exists(f"{MARK}/l6seeds-{PARENT}"):
        cfgs = [l.strip() for l in sh([*PY, f"{C.EVAL}/make_gates.py", "atm", PARENT, "--only", "l6",
                                       "--l6-seeds", "2,3"]).splitlines() if l.strip().endswith(".yaml")]
        commit(cfgs, "release-retrain: L6 seeds 2,3 configs for a3e6 (CFT parent baseline)", a.dry_run)
        if not a.dry_run:
            sh([*PY, f"{C.EVAL}/make_task.py", "54", "cft-a3e6-l6seeds", *cfgs, "--nodes", "1"])
            os.rename(f"{C.TASKS}/54-cft-a3e6-l6seeds.sh", f"{POOL}/tasks/54-cft-a3e6-l6seeds.sh")
            open(f"{MARK}/l6seeds-{PARENT}", "w").close()
    allep = sorted({e for arm in C.CFT_ATM for e in epochs_of(arm)})
    for e in allep:
        ready = [arm for arm in C.CFT_ATM if e in epochs_of(arm) and extract(arm, e, a.dry_run)]
        for kind in KINDS:
            toks = [f"{arm}e{e}" for arm in ready if not os.path.exists(f"{MARK}/{kind}-{arm}e{e}")
                    and (kind not in OCN_KINDS or arm in C.CFT_OCN)]
            if not toks:
                continue
            arms = [t.split("e")[0] for t in toks]
            b_arms = sorted(x for x in C.CFT_ATM if x.startswith("b"))
            name = f"cft-{kind}-e{e}" + ("" if sorted(arms) == b_arms else "-" + "-".join(arms))
            cfgs = configs_for(kind, toks)
            commit(cfgs, f"release-retrain: CFT eval configs {kind} e{e} ({', '.join(toks)})", a.dry_run)
            queue_task(kind, name, cfgs, a.dry_run)
            if not a.dry_run:
                for t in toks:
                    open(f"{MARK}/{kind}-{t}", "w").close()


# ------------------------------------------------------------------------------------------------------- scoring
def done(run):
    return os.path.exists(f"{C.RUNS}/{run}/DONE")


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def run_scorer(cmd, log):
    with open(log, "a") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def l6_runs(tok, seeds):
    return [f"l6-a{tok}{'' if s == 1 else f'n{s}'}-co2x{x}" for s in seeds for x in ("1.0", "1.2")]


def score_atm(tok, seeds=L6_SEEDS):
    runs = [f"gate-a{tok}-alone-10y"] + [f"sstprobe-a{tok}-{p}" for p in ("p0", "p1", "m1")] + l6_runs(tok, seeds)
    res = f"{C.RESULTS}/gates-a{tok}.json"
    j = jload(res)
    if all(map(done, runs)) and (j is None or j.get("l6_seeds", {}).get("n", 1) < len(seeds)):
        run_scorer([*PY, f"{C.EVAL}/gates.py", "atm", tok], f"{LOGD}/score.log")
        j = jload(res)
    return j


def score_cpl(system):
    out = []
    for s in CPL_SEEDS:
        sysn = system if s == 101 else f"{system}-n{s}"
        res = f"{C.RESULTS}/gates-cpl-{sysn}.json"
        if not os.path.exists(res) and done(f"cpl-{sysn}-10y"):
            run_scorer([*PY, f"{C.EVAL}/gates.py", "cpl", sysn], f"{LOGD}/score.log")
        out.append(jload(res))
    return out


def score_co2(tok):
    res = f"{C.RESULTS}/co2-a{tok}.json"
    cfgs = glob.glob(f"{C.CONFIGS}/co2-*-a{tok}-*.yaml")
    if not os.path.exists(res) and cfgs and all(done(os.path.basename(c)[:-5]) for c in cfgs):
        run_scorer([*PY, f"{C.EVAL}/co2.py", tok], f"{LOGD}/score.log")
    return jload(res)


def score_mini(system):
    res = f"{C.RESULTS}/mini-s2d-{system}.json"
    rd = f"{C.EVAL}/s2d/mini/runs/{system}"
    starts = sorted(glob.glob(f"{C.EVAL}/s2d/mini/configs/{system}/*.yaml"))
    if not os.path.exists(res) and starts and all(
            os.path.exists(f"{rd}/{os.path.basename(c)[:-5]}/DONE") for c in starts):
        run_scorer([*PY, f"{C.EVAL}/s2d/score_mini.py", system], f"{LOGD}/score.log")
    return jload(res)


_ENSO_MODS = None


def enso_mods():
    """notes/review/2026-12-13-enso/{analyze,extract_emu}.py; their `common` is not eval/common.py, so swap it."""
    global _ENSO_MODS
    if _ENSO_MODS is None:
        saved = sys.modules.pop("common")
        sys.path.insert(0, ENSO)
        try:
            import analyze
            import extract_emu
        finally:
            sys.path.remove(ENSO)
            sys.modules.pop("common", None)
            sys.modules["common"] = saved
        _ENSO_MODS = (analyze, extract_emu)
    return _ENSO_MODS


def enso_rows(runs, alone=False):
    """ENSO feedbacks (notes/review/2026-12-13-enso definitions) of finished runs; npz cached in ENSO_CACHE."""
    A, X = enso_mods()
    X.OUT = ENSO_CACHE
    rows = []
    for r in runs:
        npz = f"{ENSO_CACHE}/{r}.npz"
        if not os.path.exists(npz):
            if not done(r):
                continue
            try:
                X.one(r)
            except Exception as ex:  # noqa: BLE001
                print(f"ENSO extract failed {r}: {ex!r}")
                continue
        z = np.load(npz)
        rows.append(A.emu_feedbacks(z, "p", sst_src="t" if alone else None))
    return rows


def e3sm_10y():
    """E3SM members' 1990-1999 Nino3.4 SD, residual eq. wind noise and a_sw (the 10-yr screens' window)."""
    A, _ = enso_mods()
    out = {}
    for f in sorted(glob.glob(f"{ENSO}/data/e3sm-*.npz")):
        z = np.load(f)
        ym = list(z["ym"])
        if "1990-01" not in ym or "1999-12" not in ym:
            continue
        i0 = ym.index("1990-01")
        r = A.e3sm_window(z, i0, i0 + 120)
        out[os.path.basename(f)[5:-4]] = {k: r[k] for k in ("sd_n34", "noise_eqp", "a_sw")}
    return out


def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def f2(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def score_ocn(tok):
    res = f"{C.RESULTS}/gates-o{tok}-r.json"
    if not os.path.exists(res) and done(f"gate-o{tok}-alone-10y-r"):
        run_scorer([*PY, f"{C.EVAL}/gates.py", "ocn", tok], f"{LOGD}/score.log")
    return jload(res)


def row_for(tok, label, ocn=OCN):
    sysn = f"a{tok}-{ocn}"
    g = score_atm(tok, L6_SEEDS)
    cp = score_cpl(sysn)
    co = score_co2(tok)
    mi = score_mini(sysn)
    cpl_runs = [f"cpl-{sysn}-10y" if s == 101 else f"cpl-{sysn}-n{s}-10y" for s in CPL_SEEDS]
    ec = enso_rows(cpl_runs)
    ea = enso_rows([f"gate-a{tok}-alone-10y"], alone=True)
    r = {"label": label, "tok": tok}
    if g:
        r["damping"] = g.get("probe", {}).get("damping")
        r["l6"] = g.get("l6", {}).get("day1")
        r["l6m"] = g.get("l6_seeds", {}).get("mean")
        r["l6n"] = g.get("l6_seeds", {}).get("n", 1 if r["l6"] is not None else 0)
        r["iii"] = g.get("iii")
        r["alone_collapse"] = g.get("alone", {}).get("collapse_months")
    if co:
        r["erf"] = co.get("erf", {}).get("ERF355")
        dm = co.get("p4k", {}).get("damping")
        r["p4k_damp"] = dm[0] if isinstance(dm, list) else dm
    cpx = [c for c in cp if c]
    r["cpl_n"] = len(cpx)
    if cpx:
        sc = [c.get("stage_c", {}) for c in cpx]
        r["rmse"] = med([c.get("sst_rmse_mean") for c in cpx])
        r["ice"] = max((s.get("spurious_ice_max_mkm2") or 0.0) for s in sc)
        r["collapse"] = sum(1 for s in sc if (s.get("collapse_months") or 0) > 0)
        r["nonfinite"] = sum(1 for s in sc if any("non-finite" in f for f in s.get("fail", [])))
        r["screen_pass"] = sum(1 for c in cpx if c.get("screen") == "PASS")
        r["nino_ratio"] = med([s.get("nino_std_ratio") for s in sc])
    if ec:
        r["enso_n"] = len(ec)
        r["sd"] = med([x["sd_n34"] for x in ec])
        r["noise_cpl"] = med([x["noise_eqp"] for x in ec])
        r["asw_cpl"] = med([x.get("a_sw") for x in ec])
    if ea:
        r["noise_alone"] = ea[0]["noise_eqp"]
        r["asw_alone"] = ea[0].get("a_sw")
    if ocn != OCN:
        og = score_ocn(tok)
        if og and "bias" in og:
            r["ocn_bias"], r["ocn_share"] = og.get("bias"), og.get("share_all")
    if mi and mi.get("paired_vs_ref"):
        r["mini_d"] = mi["paired_vs_ref"]["L4-9"]["diff"]
        r["mini_acc"] = mi["scores"].get("acc_L4-9") if isinstance(mi.get("scores"), dict) else None
    return r


def cmd_score(a):
    os.makedirs(ENSO_CACHE, exist_ok=True)
    os.makedirs(LOGD, exist_ok=True)
    parent = row_for(PARENT, "a3e6 (parent)")
    rows = []
    eps = sorted({int(p.rsplit("e", 1)[1]) for p in os.listdir(MARK) if p.startswith("atm-gates-")}) \
        if os.path.isdir(MARK) else []
    if a.epochs:
        eps = [e for e in eps if e in set(int(x) for x in a.epochs.split(","))]
    for e in eps:
        for arm in C.CFT_ATM:
            if os.path.exists(f"{MARK}/atm-gates-{arm}e{e}"):
                rows.append(row_for(f"{arm}e{e}", f"{arm} ({C.CFT_ATM[arm][8:]}) e{e}"))
            if arm in C.CFT_OCN and os.path.exists(f"{MARK}/cpl-own-{arm}e{e}"):
                rows.append(row_for(f"{arm}e{e}", f"{arm} ({C.CFT_ATM[arm][8:]}) e{e}, OWN ocean", ocn=f"o{arm}e{e}"))
    e3 = e3sm_10y()
    write_table(parent, rows, e3)


def kill(r, parent, rows):
    """Synthesis kill rule (report only): (iii) fails at e1 and e2, any collapse, coupled RMSE worse than the
    parent's by > 0.05 (6-seed medians), or Nino3.4 SD (6-seed median) below the parent's."""
    why = []
    arm, e = r["tok"].rsplit("e", 1)
    prev = {x["tok"]: x for x in rows}
    if int(e) >= 2:
        if r.get("iii") == "FAIL" and prev.get(f"{arm}e1", {}).get("iii") == "FAIL":
            why.append("(iii) FAIL e1+e2")
    if (r.get("alone_collapse") or 0) > 0 or (r.get("collapse") or 0) > 0 or (r.get("nonfinite") or 0) > 0:
        why.append("collapse")
    if r.get("rmse") is not None and parent.get("rmse") is not None and r["rmse"] - parent["rmse"] > 0.05:
        why.append(f"RMSE +{r['rmse'] - parent['rmse']:.3f}")
    if r.get("sd") is not None and parent.get("sd") is not None and r["sd"] < parent["sd"]:
        why.append(f"Nino SD {r['sd']:.2f} < parent {parent['sd']:.2f}")
    complete = r.get("cpl_n") == len(CPL_SEEDS) and r.get("iii") is not None
    return ("KILL: " + "; ".join(why)) if why else ("keep" if complete else "pending")


def write_table(parent, rows, e3):
    import datetime as dt
    sds = [v["sd_n34"] for v in e3.values()]
    nz = [v["noise_eqp"] for v in e3.values()]
    sw = [v["a_sw"] for v in e3.values()]
    L = [f"# CFT arm B: per-epoch evaluation (cft/eval_epoch.py score, {dt.datetime.now():%Y-%m-%d %H:%M})", "",
         "Atmospheres extracted from the EMA checkpoints of runs/cpl-cft-B-a3e6-{De50,Se50}-s{100,200} "
         "(tokens bD1/bS1 = De50/Se50 seed 100, bD2/bS2 = seed 200); coupled = with orc3 (Se50).",
         "",
         "Columns: damping = +-1 K probe (W m-2 K-1, band 1.8-2.2); L6 = |day-1| land T2m CO2x1.2 (K, <=0.1; seed 1, "
         "mean of seeds 1-3 in brackets); (iii) = damping band and L6 seed 1; ERF = x1.25 ERF (F1 band 1.46-2.18); "
         "p4K = +4 K damping; RMSE = median 10-yr coupled SST RMSE of 6 seeds (101-106); ice = max spurious "
         "open-ocean ice over seeds (Mkm2); coll = seeds with collapse months or non-finite; SD = median Nino3.4 SD "
         "of the 6 coupled seeds (ENSO script); ratio = median stage-C nino_std_ratio (vs E3SM 0101); noise = "
         "residual eq. Pacific wind-stress noise noise_eqp (1e-3 N m-2; coupled median / atm-alone gate); a_sw = "
         "Nino3 SW feedback (W m-2 K-1; coupled median / atm-alone); mini d = mini-S2D L4-9 ACC paired diff vs rc3.",
         "",
         f"E3SM targets, 1990-99 (6 members): Nino3.4 SD {min(sds):.2f}-{max(sds):.2f} (median {np.median(sds):.2f}); "
         f"noise_eqp {min(nz):.2f}-{max(nz):.2f}; a_sw {min(sw):.2f}-{max(sw):.2f}. 40-yr targets (ENSO README): "
         "noise_eqp 4.1-4.9, a_sw ~2.7 (atm-alone E3SM 4.63 / 2.70). rc3 (old CFT B4e3) for reference (README): SD 1.13, "
         "noise 3.89 / 4.44, a_sw 1.63 / 1.18.",
         "",
         "| model | damping | L6 d1 [mean] | (iii) | ERF | p4K | RMSE (n) | ice | coll | SD | ratio | noise cpl/alone "
         "| a_sw cpl/alone | mini d | kill rule |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in [parent] + rows:
        k = "parent" if r is parent else kill(r, parent, rows)
        L.append(f"| {r['label']} | {f2(r.get('damping'))} | {f2(r.get('l6'), 3)} [{f2(r.get('l6m'), 3)}, "
                 f"n{r.get('l6n', 0)}] | {r.get('iii', '-')} | {f2(r.get('erf'))} | {f2(r.get('p4k_damp'))} | "
                 f"{f2(r.get('rmse'), 3)} ({r.get('cpl_n', 0)}) | {f2(r.get('ice'), 3)} | "
                 f"{r.get('collapse', 0) + r.get('nonfinite', 0) if 'collapse' in r else '-'} | {f2(r.get('sd'))} | "
                 f"{f2(r.get('nino_ratio'))} | {f2(r.get('noise_cpl'))} / {f2(r.get('noise_alone'))} | "
                 f"{f2(r.get('asw_cpl'))} / {f2(r.get('asw_alone'))} | {f2(r.get('mini_d'), 3)} | {k} |")
    crow = [r for r in rows if r["tok"].startswith("c")]
    if crow:
        L += ["", "Arm C (X8 cS1 = C-a3e6-Se50-s100, X8b cS2 = s200: the ocean trains too) vs bS1/bS2 (X4, same seed) at "
              "the same epoch: rows above with orc3 (control) and with its OWN extracted ocean (ocn-ema<E>.tar). "
              "Ocean-alone gate of the trained ocean (gate-ocS1e<E>-alone-10y-r, release settings): SST bias / trend "
              "share vs E3SM (%). Same kill rule applied, report only.", ""]
        byt = {(x["tok"], "own" in x["label"]): x for x in rows}
        for r in crow:
            b = byt.get(("b" + r["tok"][1:], False), {})
            d = lambda k, n=2: f"{f2(r.get(k), n)} vs {f2(b.get(k), n)}"  # noqa: E731
            L.append(f"- {r['label']}: RMSE {d('rmse', 3)}, Nino SD {d('sd')}, noise cpl {d('noise_cpl')}, "
                     f"a_sw cpl {d('asw_cpl')}, coll {r.get('collapse', '-')}, ice {f2(r.get('ice'), 3)}"
                     + (f"; ocean gate bias {f2(r.get('ocn_bias'), 3)} K, trend share {f2(r.get('ocn_share'), 0)}%"
                        if "own" in r["label"] else ""))
    L += ["", "Kill rule (synthesis, agy): (iii) fails at e1 and e2, any collapse, coupled RMSE worse than the parent "
          "by > 0.05, or Nino3.4 SD below the parent. 'pending' = results incomplete. Report only: runs are stopped "
          "by the user / check-in, not by this script.",
          "Noise caveat: the per-seed Nino3.4 SD ratio of a 10-yr screen spreads by ~0.2 (e1: a3e6-orc3 0.47-0.80, "
          "abS1e1 0.49-1.08), so the SD of a 6-seed median is uncertain by ~0.05-0.08; an 'SD < parent' trigger "
          "by < 0.08 is within noise and should be confirmed at the next epoch before stopping a run."]
    with open(f"{PLAN}/B-epochs.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queue")
    q.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--epochs", default="")
    a = ap.parse_args(argv)
    (cmd_queue if a.cmd == "queue" else cmd_score)(a)


if __name__ == "__main__":
    main()
