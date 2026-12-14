#!/usr/bin/env python3
"""Build the release-retrain dashboard (static HTML + data.json).

    python3 tools/dashboard.py [--out DIR]      default DIR = /global/cfs/cdirs/m5451/www/mahf708/hist-v2026.10-retrain
    -> https://portal.nersc.gov/cfs/m5451/mahf708/hist-v2026.10-retrain/

Stdlib only (runs with the system python3 on a login node: it only reads small files).
Sources: runs/<name>/metrics/metrics.jsonl (per-epoch records), pool/state/<job>/heartbeat, pool/jobs.tsv, squeue,
eval/results/*.json (gate and criteria results, written by the eval scripts; optional).
common.css is copied from the old campaign's dashboard (same look). Writes into a temp dir, then swaps files in.
"""
import argparse
import datetime as dt
import glob
import html
import json
import os
import shutil
import subprocess
import tempfile

C = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "/global/cfs/cdirs/m5451/www/mahf708/hist-v2026.10-retrain"
OLD_WEB = "/global/cfs/cdirs/m5451/www/mahf708/hist-v2026.10"
EPOCH_KEYS = {
    "train": "train/mean/loss",
    "val": "val/mean/loss",
    "inf_sst_rmse": "inference/time_mean/rmse/sst",
    "inf_sst_bias": "inference/time_mean/bias/sst",
    "epoch_s": "epoch_total_seconds",
}
MAX_EPOCHS = {"atm": 10, "ocn": 100}
BATCHES = {"atm": 8217}


def load_runs():
    runs = {}
    for d in sorted(glob.glob(os.path.join(C, "runs", "*"))):
        name = os.path.basename(d)
        if name.startswith("smoke") or not os.path.isdir(d):
            continue
        rec = {"name": name, "kind": name.split("-")[0], "epochs": [], "last_batch": None}
        f = os.path.join(d, "metrics", "metrics.jsonl")
        if os.path.exists(f):
            for line in open(f):
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if "epoch" in m and "val/mean/loss" in m:
                    rec["epochs"].append({"epoch": m["epoch"], **{k: m.get(v) for k, v in EPOCH_KEYS.items()}})
                elif "step" in m:
                    rec["last_batch"] = m["step"]
            rec["mtime"] = dt.datetime.fromtimestamp(os.path.getmtime(f)).isoformat(timespec="minutes")
        seen = {}
        for e in rec["epochs"]:  # a resumed run can repeat an epoch record: keep the last
            seen[e["epoch"]] = e
        rec["epochs"] = [seen[k] for k in sorted(seen)]
        rec["done"] = any(os.path.exists(p) for p in glob.glob(os.path.join(C, "pool", "done", f"*-{name}.sh")))
        runs[name] = rec
    return runs


def load_pools():
    pools = []
    jobs = [line.split("\t") for line in open(os.path.join(C, "pool", "jobs.tsv")) if line.strip()]
    sq = {}
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", "mahf708"), "-o", "%i|%T|%M|%L"],
                             capture_output=True, text=True, timeout=60).stdout
        for line in out.splitlines():
            i, st, el, left = line.split("|")
            sq[i] = (st, el, left)
    except Exception:
        pass
    for j in jobs:
        jid, n = j[0], j[1]
        st, el, left = sq.get(jid, ("ENDED", "", ""))
        hb = os.path.join(C, "pool", "state", jid, "heartbeat")
        free, running = None, []
        if os.path.exists(hb) and st == "RUNNING":
            for line in open(hb):
                if line.startswith("job "):
                    free = int(line.split(" free ")[1].split()[0])
                elif line.startswith("running "):
                    running.append(line.split()[1].removesuffix(".sh"))
        pools.append({"job": jid, "nodes": int(n), "state": st, "elapsed": el, "left": left, "free": free,
                      "running": sorted(running)})
    return pools


def load_results():
    res = {}
    for f in sorted(glob.glob(os.path.join(C, "eval", "results", "*.json"))):
        try:
            res[os.path.basename(f)[:-5]] = json.load(open(f))
        except ValueError:
            pass
    return res


def esc(s):
    return html.escape(str(s))


def fmt(x, nd=4):
    return "–" if x is None else f"{x:.{nd}f}"


def _cell(txt, ok):
    cls = {True: "#e3f4ea", False: "#fbe3e4", None: "#f3f3f3"}[ok]
    return f'<td style="background:{cls}">{txt}</td>'


def tracking_html(R):
    """Per-epoch tables from eval/results: atm gates, coupled screens, ocean-alone gates, CO2 tables."""
    out = []
    # atmosphere A1 gates
    eps = range(1, 11)
    hdr = "".join(f"<th>e{e}</th>" for e in eps)
    rows = []
    for ref in ("arc3", "aE66S06e9"):
        g = R.get(f"gates-{ref}")
        if g:
            pr = g.get("probe")
            txt = (f"damping {pr['damping']:.2f}, T2m/K {pr['t2m_per_k']:.2f}, " if pr else "") + f"L6 day1 {g['l6']['day1']:.3f}" \
                + (f", criterion (iii) {g['iii']}" if "iii" in g else "")
            rows.append(f"<tr><td><code>{ref[1:]}</code> (ref)</td><td colspan=10>{txt}</td></tr>")
    for s in range(1, 6):
        cells = []
        for e in eps:
            g = R.get(f"gates-a{s}e{e}")
            if not g:
                cells.append("<td></td>"); continue
            d, l6, col = g["probe"]["damping"], g["l6"]["day1"], g["alone"]["collapse_months"]
            txt = f"{d:.2f} / {l6:.3f}" + (f" <b>c{col}</b>" if col else "")
            cells.append(_cell(txt, g.get("iii") == "PASS"))
        rows.append(f"<tr><td>atm-s{s}</td>{''.join(cells)}</tr>")
    out.append("<h3>A1 atmosphere gates: damping (W m-2 K-1, band 1.8-2.2) / L6 day 1 (K, &le; 0.10)</h3>"
               "<div class='sub'>Green = criterion (iii) PASS. <b>cN</b> = N collapse months in the 10-yr atm-alone run. "
               "Plots below: grey band = old E66 S01-S10 range per epoch (same gates, previous campaign).</div>"
               f"<table><thead><tr><th>run</th>{hdr}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
               "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px'>"
               "<div id='t_damp' style='height:300px'></div><div id='t_l6' style='height:300px'></div>"
               "<div id='t_t2k' style='height:300px'></div></div>")
    # coupled screens
    rows = []
    g = R.get("gates-cpl-rc3")
    if g:
        rows.append(f"<tr><td><code>rc3</code> (ref)</td><td colspan=10>{g.get('screen')}, SST RMSE {g['sst_rmse_mean']:.3f}, "
                    f"Nino3.4 SD ratio {g.get('stage_c', {}).get('nino_std_ratio', float('nan')):.2f}</td></tr>")
    for s in range(1, 6):
        cells = []
        for e in eps:
            g = R.get(f"gates-cpl-a{s}e{e}-orc3")
            if not g:
                cells.append("<td></td>"); continue
            sc = g.get("stage_c", {})
            cells.append(_cell(f"{g['sst_rmse_mean']:.3f} / {sc.get('nino_std_ratio', float('nan')):.2f}", g.get("screen") == "PASS"))
        rows.append(f"<tr><td>a{s} + rc3 ocean</td>{''.join(cells)}</tr>")
    out.append("<h3>C coupled 10-yr screens with the rc3 ocean: SST RMSE (K) / Nino3.4 SD ratio vs E3SM</h3>"
               "<div class='sub'>Green = stage-C PASS (complete, stable, no collapse, spurious ice &le; 0.10 Mkm2, RMSE &le; rc3 + 0.05).</div>"
               f"<table><thead><tr><th>system</th>{hdr}</tr></thead><tbody>{''.join(rows)}</tbody></table>")
    # mini-S2D
    rows = []
    for s in range(1, 6):
        cells = []
        for e in eps:
            g = R.get(f"mini-s2d-a{s}e{e}-orc3")
            if not g:
                cells.append("<td></td>"); continue
            pv = g["paired_vs_ref"]["L4-9"]
            ok = True if pv["diff"] >= -0.02 and pv["lower90"] >= -0.05 else (False if pv["lower90"] < -0.10 else None)
            cells.append(_cell(f"{pv['diff']:+.3f} ({pv['lower90']:+.3f})", ok))
        rows.append(f"<tr><td>a{s} + rc3 ocean</td>{''.join(cells)}</tr>")
    if any("<td style" in r for r in rows):
        out.append("<h3>Mini-S2D: May Nino3.4 ACC L4-9, paired difference vs rc3 (one-sided 90% lower bound)</h3>"
                   "<div class='sub'>12 May starts 1982-2015, 3 members, 12 months (eval/s2d/make_mini.py). rc3 on the same starts: 0.887. "
                   "Green: d &ge; -0.02 and lower90 &ge; -0.05 (the EVAL-PLAN bar-3 rule, applied to the mini set); red: lower90 &lt; -0.10. "
                   "The CIs are wide (about +-0.1): a tracker, not a decision.</div>"
                   f"<table><thead><tr><th>system</th>{hdr}</tr></thead><tbody>{''.join(rows)}</tbody></table>")
    # ocean-alone
    oeps = range(10, 101, 10)
    rows = []
    g = R.get("gates-orc3-r")
    if g:
        rows.append(f"<tr><td><code>rc3 ocean</code> (ref)</td><td colspan=10>SST bias {g['bias']:+.2f} K</td></tr>")
    for pre, lab in (("o", "ocn-s"), ("onr", "ocn-noramp-s")):
        for s in range(1, 4):
            cells = []
            for e in oeps:
                g = R.get(f"gates-{pre}{s}e{e}-r")
                cells.append(_cell(f"{g['bias']:+.2f}", None) if g else "<td></td>")
            rows.append(f"<tr><td>{lab}{s}</td>{''.join(cells)}</tr>")
    out.append("<h3>A2 ocean-alone 10-yr gates (rc3 inference settings): SST bias (K)</h3>"
               "<div class='sub'>One 10-yr run per cell; the same checkpoint moves by up to 0.09 K between runs, so this is a sanity screen, not a ranking.</div>"
               f"<table><thead><tr><th>run</th>{''.join(f'<th>e{e}</th>' for e in oeps)}</tr></thead><tbody>{''.join(rows)}</tbody></table>")
    co2 = sorted(k[4:] for k in R if k.startswith("co2-") and k != "co2-known-answer")
    if co2:
        out.append("<h3>CO2-response battery</h3><div class='sub'>Per-checkpoint tables (eval/co2.py): "
                   + ", ".join(f"<a href='co2/{t}.md.txt'>{t}</a>" for t in co2)
                   + ". Reading and caveats: <code>notes/CO2-BATTERY-E3.md</code>.</div>")
    other = [k for k in R if k.startswith("s2d-")]
    if other:
        out.append("<h3>S2D</h3><div class='sub'>" + ", ".join(f"<a href='s2d/{k}.md.txt'>{k}</a>" for k in other if not k.endswith("answer")) + "</div>")
    return "".join(out)


def build(out):
    runs, pools, results = load_runs(), load_pools(), load_results()
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    ref = {}
    rf = os.path.join(C, "eval", "ref", "train-curves-rc3.json")
    if os.path.exists(rf):
        ref = json.load(open(rf))["curves"]
    data = {"updated": now, "runs": runs, "pools": pools, "results": results, "ref": ref}

    def progress(r):
        k, ne = r["kind"], len(r["epochs"])
        tot = MAX_EPOCHS.get(k, 0)
        if r["done"]:
            return f"done ({ne} epochs)"
        if k == "atm" and r["last_batch"] is not None:
            frac = (r["last_batch"] - ne * BATCHES["atm"]) / BATCHES["atm"]
            return f"epoch {ne + 1} of {tot}, {max(0, min(frac, 1)) * 100:.0f}%"
        return f"{ne} of {tot} epochs"

    rows = []
    for r in runs.values():
        last = r["epochs"][-1] if r["epochs"] else {}
        best = min((e["val"] for e in r["epochs"] if e["val"] is not None), default=None)
        rows.append(f"<tr><td><code>{esc(r['name'])}</code></td><td>{esc(progress(r))}</td>"
                    f"<td>{fmt(last.get('train'))}</td><td>{fmt(last.get('val'))}</td><td>{fmt(best)}</td>"
                    f"<td>{fmt(last.get('inf_sst_rmse'), 3)}</td><td>{esc(r.get('mtime', ''))}</td></tr>")
    prow = []
    for p in pools:
        free = "–" if p["free"] is None else p["free"]
        prow.append(f"<tr><td>{esc(p['job'])}</td><td>{p['nodes']}</td><td>{esc(p['state'])}</td><td>{esc(p['elapsed'])}</td>"
                    f"<td>{esc(p['left'])}</td><td>{free}</td><td>{esc(', '.join(p['running']))}</td></tr>")
    n_run = sum(p["nodes"] for p in pools if p["state"] == "RUNNING")
    n_free = sum(p["free"] or 0 for p in pools if p["state"] == "RUNNING")
    atm_ep = min((len(r["epochs"]) for r in runs.values() if r["kind"] == "atm"), default=0)
    ocn_ep = min((len(r["epochs"]) for r in runs.values() if r["kind"] == "ocn"), default=0)
    tiles = [("Atmosphere seeds", sum(r["kind"] == "atm" for r in runs.values()), f"all past epoch {atm_ep} of 10"),
             ("Ocean seeds", sum(r["kind"] == "ocn" for r in runs.values()), f"all past epoch {ocn_ep} of 100"),
             ("Pool nodes running", n_run, f"{n_free} idle"),
             ("Gate results", len(results), "rc3 reference first")]
    tiles_html = "".join(f'<div class="tile"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>'
                         f'<div class="s">{esc(s)}</div></div>' for k, v, s in tiles)
    res_html = "<p>No gate results yet. The rc3 reference battery runs first (same code and environment as the retrain);" \
               " each new epoch's screening results appear here as they land.</p>"
    if results:
        res_html = tracking_html(results)
    oldf = os.path.join(C, "eval", "ref", "old-e66-gates.json")
    data["old_e66"] = json.load(open(oldf))["runs"] if os.path.exists(oldf) else {}

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>hist-v2026.10 release retrain</title>
<link rel="stylesheet" href="common.css">
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
</head>
<body>
<header class="page">
  <h1>E3SM historical emulator: clean retrain of the rc3 release</h1>
  <div class="sub">From-scratch stochastic ACE (5 seeds, 10 epochs) and stochastic Samudra (3 seeds + 3 no-ramp controls, 100 epochs; e50 is the default pick) on members
  0101, 0201 and 0301, with the release configuration (correctors, sea-ice ramp); then coupled and judged against rc3
  with the same gates. Updated <b>{now}</b> (hourly). Branch <code>e3sm/exps/final-hist-v2026.10.0</code>,
  campaign <code>configs/experiments/2026-12-11-release-retrain</code>. Previous campaign:
  <a href="../hist-v2026.10/">hist-v2026.10</a>. Diagnostics: <a href="enso.html">ENSO</a>,
  <a href="budget.html">energy budget and ocean heat</a>.</div>
  <div class="tiles">{tiles_html}</div>
</header>
<main>
<section>
  <h2>Training</h2>
  <div class="sub">Per-epoch train and validation loss (validation uses the EMA weights). Dashed black: the rc3 parents'
  validation curves from the previous campaign (atm E66S06, which rc3 fine-tuned from at epoch 9; ocean Se50 = E72S01),
  same validation set. Ocean runs also score a short
  inline inference each epoch (time-mean SST RMSE, K). Every epoch's normal and EMA checkpoints are kept.</div>
  <div class="grid2" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px">
    <div id="p_atm" style="height:340px"></div><div id="p_ocn" style="height:340px"></div>
  </div>
  <table><thead><tr><th>run</th><th>progress</th><th>train loss</th><th>val loss</th><th>best val</th>
  <th>inline SST RMSE</th><th>last write</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
</section>
<section>
  <h2>Gates and release criteria</h2>
  <div class="sub">Same battery as the release (criteria (i)-(iv) of the previous campaign's
  <a href="../hist-v2026.10/criteria.html">criteria page</a>), run first on rc3 under this campaign's code as the
  reference. Success, defined before seeing results: see <code>notes/EVAL-PLAN.md</code>.</div>
  {res_html}
</section>
<section>
  <h2>Compute pools</h2>
  <table><thead><tr><th>job</th><th>nodes</th><th>state</th><th>elapsed</th><th>left</th><th>idle nodes</th><th>running</th></tr></thead>
  <tbody>{''.join(prow)}</tbody></table>
</section>
</main>
<script>
const D = {json.dumps(data, default=str)};
const PAL = ["#2f5fb3", "#d1495b", "#1f8a70", "#e09f3e", "#7b4fb3"];
for (const kind of ["atm", "ocn"]) {{
  const tr = [];
  Object.values(D.runs).filter(r => r.kind === kind).forEach((r, i) => {{
    const x = r.epochs.map(e => e.epoch);
    tr.push({{x, y: r.epochs.map(e => e.val), name: r.name + " val", mode: "lines+markers", line: {{color: PAL[i % 5]}}}});
    tr.push({{x, y: r.epochs.map(e => e.train), name: r.name + " train", mode: "lines", line: {{color: PAL[i % 5], dash: "dot"}}}});
  }});
  for (const [label, c] of Object.entries(D.ref || {{}})) {{
    if (c.kind !== kind) continue;
    const xs = Object.keys(c.val).map(Number).filter(e => kind === "ocn" || e <= 10).sort((a, b) => a - b);
    tr.push({{x: xs, y: xs.map(e => c.val[e]), name: label + " val", mode: "lines", line: {{color: "#000", dash: "dash", width: 1.5}}}});
  }}
  Plotly.newPlot("p_" + kind, tr, {{title: kind === "atm" ? "Atmosphere (ACE)" : "Ocean (Samudra)",
    xaxis: {{title: "epoch"}}, yaxis: {{title: "loss"}}, margin: {{t: 40, r: 10, b: 40, l: 50}}, legend: {{font: {{size: 10}}}}}},
    {{responsive: true, displaylogo: false}});
}}

const OLD = D.old_e66 || {{}};
const tk = [["t_damp", "probe/damping", r => r.probe.damping, "damping (W m-2 K-1)"],
            ["t_l6", "l6/day1", r => r.l6.day1, "L6 day 1 (K)"],
            ["t_t2k", "probe/t2m_per_k", r => r.probe.t2m_per_k, "T2m per K SST"]];
for (const [div, ok, f, lab] of tk) {{
  const tr = [];
  const lo = [], hi = [], xs = [];
  for (let e = 1; e <= 10; e++) {{
    const v = Object.values(OLD).map(r => (r[e] || {{}})[ok]).filter(v => v !== null && v !== undefined);
    if (v.length) {{ xs.push(e); lo.push(Math.min(...v)); hi.push(Math.max(...v)); }}
  }}
  tr.push({{x: xs, y: lo, mode: "lines", line: {{width: 0}}, showlegend: false, hoverinfo: "skip"}});
  tr.push({{x: xs, y: hi, mode: "lines", line: {{width: 0}}, fill: "tonexty", fillcolor: "rgba(0,0,0,0.12)", name: "old E66 S01-S10"}});
  for (let s = 1; s <= 5; s++) {{
    const x = [], y = [];
    for (let e = 1; e <= 10; e++) {{ const r = D.results["gates-a" + s + "e" + e]; if (r) {{ x.push(e); y.push(f(r)); }} }}
    tr.push({{x, y, name: "atm-s" + s, mode: "lines+markers", line: {{color: PAL[s - 1]}}}});
  }}
  for (const [ref, dash] of [["arc3", "dash"], ["aE66S06e9", "dot"]]) {{
    const r = D.results["gates-" + ref];
    let v = null; try {{ v = f(r); }} catch (e) {{}}
    if (r && v !== null && v !== undefined) tr.push({{x: [1, 10], y: [v, v], name: ref.slice(1), mode: "lines", line: {{color: "#000", dash, width: 1}}}});
  }}
  Plotly.newPlot(div, tr, {{title: lab, xaxis: {{title: "epoch", dtick: 1}}, margin: {{t: 36, r: 10, b: 40, l: 50}},
    legend: {{font: {{size: 9}}}}}}, {{responsive: true, displaylogo: false}});
}}
</script>
</body>
</html>
"""
    os.makedirs(out, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=out, prefix=".build-")
    open(os.path.join(tmp, "index.html"), "w").write(page)
    json.dump(data, open(os.path.join(tmp, "data.json"), "w"), default=str)
    try:  # static diagnostics pages (tools/diag_pages.py; eval/diag/out)
        import diag_pages
        diag_pages.write(tmp)
    except Exception as e:  # noqa: BLE001  (never block the main dashboard)
        print(f"diag pages skipped: {e!r}")
    if os.path.exists(os.path.join(OLD_WEB, "common.css")):
        shutil.copy(os.path.join(OLD_WEB, "common.css"), os.path.join(tmp, "common.css"))
    for sub, pat in (("co2", "co2-*.md"), ("s2d", "s2d-*.md")):
        os.makedirs(os.path.join(tmp, sub), exist_ok=True)
        for f in glob.glob(os.path.join(C, "eval", "results", pat)):
            shutil.copy(f, os.path.join(tmp, sub, os.path.basename(f)[len(sub) + 1:] if sub == "co2" else os.path.basename(f)) + ".txt")
    for f in os.listdir(tmp):
        src, dst = os.path.join(tmp, f), os.path.join(out, f)
        if os.path.isdir(src):
            os.chmod(src, 0o775)
            for g in os.listdir(src):
                os.chmod(os.path.join(src, g), 0o664)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
        else:
            os.chmod(src, 0o664)
        os.replace(src, dst)
    os.rmdir(tmp)
    print(f"wrote {out}/index.html ({len(runs)} runs, {len(pools)} pools, {len(results)} results)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    build(ap.parse_args().out)
