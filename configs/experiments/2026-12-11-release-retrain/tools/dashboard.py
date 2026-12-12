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
MAX_EPOCHS = {"atm": 10, "ocn": 50}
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
             ("Ocean seeds", sum(r["kind"] == "ocn" for r in runs.values()), f"all past epoch {ocn_ep} of 50"),
             ("Pool nodes running", n_run, f"{n_free} idle"),
             ("Gate results", len(results), "rc3 reference first")]
    tiles_html = "".join(f'<div class="tile"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>'
                         f'<div class="s">{esc(s)}</div></div>' for k, v, s in tiles)
    res_html = "<p>No gate results yet. The rc3 reference battery runs first (same code and environment as the retrain);" \
               " each new epoch's screening results appear here as they land.</p>"
    if results:
        res_html = "<ul>" + "".join(f"<li><code>{esc(k)}</code>: {esc(json.dumps(v)[:300])}</li>" for k, v in results.items()) + "</ul>"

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
  <div class="sub">From-scratch stochastic ACE (5 seeds, 10 epochs) and stochastic Samudra (3 seeds, 50 epochs) on members
  0101, 0201 and 0301, with the release configuration (correctors, sea-ice ramp); then coupled and judged against rc3
  with the same gates. Updated <b>{now}</b> (hourly). Branch <code>e3sm/exps/final-hist-v2026.10.0</code>,
  campaign <code>configs/experiments/2026-12-11-release-retrain</code>. Previous campaign:
  <a href="../hist-v2026.10/">hist-v2026.10</a>.</div>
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
</script>
</body>
</html>
"""
    os.makedirs(out, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=out, prefix=".build-")
    open(os.path.join(tmp, "index.html"), "w").write(page)
    json.dump(data, open(os.path.join(tmp, "data.json"), "w"), default=str)
    if os.path.exists(os.path.join(OLD_WEB, "common.css")):
        shutil.copy(os.path.join(OLD_WEB, "common.css"), os.path.join(tmp, "common.css"))
    for f in os.listdir(tmp):
        os.chmod(os.path.join(tmp, f), 0o664)
        os.replace(os.path.join(tmp, f), os.path.join(out, f))
    os.rmdir(tmp)
    print(f"wrote {out}/index.html ({len(runs)} runs, {len(pools)} pools, {len(results)} results)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    build(ap.parse_args().out)
