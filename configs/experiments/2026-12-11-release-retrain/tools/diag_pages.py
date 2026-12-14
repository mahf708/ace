"""Static diagnostics pages of the release-retrain dashboard (notes/DIAG-PORT-PLAN.md: W' enso.html, budget.html).

    write(tmp_dir)   called by tools/dashboard.py build(); stdlib only.
Sources (small files written by the eval/diag scripts): eval/diag/out/enso/e1.md + e1_*.png (E1),
eval/diag/out/s2d_paper/summary.md + <set>/a{1,4,7}*.png (E10/E11/E13/C16), eval/diag/out/budget/summary.md + *.png
(B2/B4/B8/C11/C13). Markdown is rendered with a tiny converter (headings, tables, paragraphs, bullets, code spans).
Public-safe: absolute file-system paths and user names are scrubbed from every text.
"""
import html
import os
import re
import shutil

C = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(C, "eval", "diag", "out")
S2D_SETS = ["rc3", "a3e6-orc3", "a3e6-o1e50"]


def _scrub(s):
    s = re.sub(r"/(?:pscratch|global|home|tmp)/[^\s`'\"|)]*", "<path>", s)
    s = re.sub(r"\bmahf708\b", "user", s)
    return s


def _inline(s):
    s = html.escape(_scrub(s))
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)


def md2html(text):
    out, para, rows, items = [], [], [], []

    def flush():
        if para:
            out.append("<p>" + _inline(" ".join(para)) + "</p>")
            para.clear()
        if rows:
            body = [r for r in rows if not re.fullmatch(r"\|?[\s:|-]+\|?", r)]
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in body]
            h = "".join(f"<th>{_inline(c)}</th>" for c in cells[0])
            b = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f"<table class='tbl'><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>")
            rows.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in items) + "</ul>")
            items.clear()
    for line in text.splitlines():
        if line.startswith("|"):
            if para or items:
                flush()
            rows.append(line)
            continue
        if rows:
            flush()
        m = re.match(r"(#+)\s+(.*)", line)
        if m:
            flush()
            n = min(len(m.group(1)) + 1, 4)
            out.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
        elif re.match(r"\s*[-*]\s+", line):
            if para:
                flush()
            items.append(re.sub(r"^\s*[-*]\s+", "", line))
        elif not line.strip():
            flush()
        else:
            para.append(line.strip())
    flush()
    return "\n".join(out)


def _read(p):
    return open(p).read() if os.path.exists(p) else ""


def _imgs(dst, pairs):
    """copy (src, name, caption) PNGs into dst; return figure HTML."""
    h = []
    for src, name, cap in pairs:
        if os.path.exists(src):
            shutil.copy(src, os.path.join(dst, name))
            h.append(f"<figure><a href='diag/{name}'><img src='diag/{name}' style='max-width:100%'></a>"
                     f"<figcaption>{_inline(cap)}</figcaption></figure>")
    return "\n".join(h)


def _page(title, sub, body):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><link rel="stylesheet" href="common.css">
<style>table.tbl{{border-collapse:collapse;font-size:12px;margin:8px 0}} table.tbl td,table.tbl th{{border:1px solid #ccc;padding:2px 6px}}
figure{{margin:12px 0}} figcaption{{font-size:12px;color:#555}}</style></head>
<body><header class="page"><h1>{html.escape(title)}</h1><div class="sub">{sub} <a href="index.html">back to the dashboard</a>.</div></header>
<main><section>{body}</section></main></body></html>
"""


def write(tmp):
    dst = os.path.join(tmp, "diag")
    os.makedirs(dst, exist_ok=True)
    E = os.path.join(D, "enso")
    body = "<h2>Free-running ENSO (E1, tier-2 criteria ensembles)</h2>" + md2html(_read(os.path.join(E, "e1.md")))
    body += _imgs(dst, [(os.path.join(E, "e1_amp.png"), "e1_amp.png", "Nino3.4 s.d., skewness and spectral peak per start: member median and range; black bar = E3SM target; shading = LE / piControl 40-yr chunk range"),
                        (os.path.join(E, "e1_spectra.png"), "e1_spectra.png", "Nino3.4 power spectra (20-yr Welch, member mean)"),
                        (os.path.join(E, "e1_phase.png"), "e1_phase.png", "Phase locking: Nino3.4 s.d. by calendar month")])
    S = os.path.join(D, "s2d_paper")
    body += "<h2>Initialized ENSO skill (S2D hindcasts: E10, E11, E13, C16)</h2>" + md2html(_read(os.path.join(S, "summary.md")))
    figs = []
    for s in S2D_SETS:
        for f, cap in (("a4_spring_barrier.png", "spring barrier (ACC by target month)"),
                       ("a1_heatmap.png", "skill scorecard vs E3SM"), ("a7_teleconnections.png", "hindcast teleconnections")):
            figs.append((os.path.join(S, s, f), f"s2d_{s}_{f}", f"{s}: {cap}"))
    body += _imgs(dst, figs)
    sub = ("Nino3.4 amplitude, asymmetry, period and seasonality of the free-running coupled emulator, and its "
           "initialized seasonal-to-decadal ENSO skill, for rc3 and the retrain candidates.")
    open(os.path.join(tmp, "enso.html"), "w").write(_page("ENSO diagnostics", sub, body))
    B = os.path.join(D, "budget")
    body = md2html(_read(os.path.join(B, "summary.md")))
    body += _imgs(dst, [(os.path.join(B, f), f"budget_{f}", f) for f in
                        ("ohc_1990.png", "ohc_1950.png", "ohc_2040.png", "ohc_0201.png", "toa_vs_le.png", "pinatubo.png",
                         "strat_T0_residual.png")])
    sub = "Ocean heat uptake by layer, global energy and water budget, TOA imbalance, Pinatubo and stratospheric temperature."
    open(os.path.join(tmp, "budget.html"), "w").write(_page("Energy budget and ocean heat uptake", sub, body))
    return ["enso.html", "budget.html"]
