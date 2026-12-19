"""Simple TempestExtremes-like tropical cyclone tracker for the 6-hourly TC block (PS, Uat10m, Vat10m, TS).

Detection (McGibbon et al. App. A.4 / Watt-Meyer et al. 2025 criteria, minus the warm core):
  candidate = PS minimum within +-5 deg (11x11 minimum filter), |lat| <= 50;
  closed contour: the connected region of PS < PSmin + 200 Pa containing the centre stays within 5.5 deg (great circle);
  candidates within 6 deg merged (lowest PS kept);
  NO warm-core test: the block has no upper-air temperature (TS over ocean is SST). Recorded instead: the TS anomaly
  (centre minus 5.5-deg annulus mean), reported but not used.
Stitching: nearest candidate within 8 deg per step, gaps up to 24 h; a track must last >= 54 h and have >= 10 points
with max 10-m wind within 2 deg >= 10 m/s, |lat| <= 50 and surface height < 150 m (PHIS / g).
PS is surface pressure, not sea-level pressure: identical over ocean, where TCs are scored (zs < 150 m).
"""
import argparse
import time

import netCDF4 as nc
import numpy as np
from scipy import ndimage

R_CC, D_MERGE, R_WIND, R_STEP = 5.5, 6.0, 2.0, 8.0
G = 9.80616


def gcdist(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon2 - lon1)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return np.rad2deg(np.arccos(np.clip(c, -1, 1)))


def detect(ps, ws, ts, lat, lon, zs, cand_mask):
    ny, nx = ps.shape
    mf = ndimage.minimum_filter(ps, size=(11, 11), mode=('nearest', 'wrap'))
    ci, cj = np.where((ps == mf) & cand_mask)
    W = 8  # window half-width in cells (> 5.5 deg at the equator; in lon scaled below)
    out = []
    for i, j in zip(ci, cj):
        wj = int(min(nx // 2 - 1, np.ceil(W / max(np.cos(np.deg2rad(lat[i])), 0.2))))
        i0, i1 = max(0, i - W), min(ny, i + W + 1)
        jj = np.arange(j - wj, j + wj + 1) % nx
        sub = ps[i0:i1][:, jj]
        dist = gcdist(lat[i], lon[j], lat[i0:i1][:, None], lon[jj][None, :])
        thr = ps[i, j] + 200.0
        lab, _ = ndimage.label(sub < thr)
        c = lab[i - i0, wj]
        reg = lab == c
        if (dist[reg] >= R_CC).any() or i - W < 0 or i + W >= ny:
            continue
        wmax = np.nanmax(np.where(dist <= R_WIND, ws[i0:i1][:, jj], -np.inf))
        ring = (dist > 3.0) & (dist <= R_CC)
        tsa = ts[i, j] - np.nanmean(ts[i0:i1][:, jj][ring])
        out.append((lat[i], lon[j], ps[i, j], wmax, zs[i, j], tsa))
    if not out:
        return np.zeros((0, 6))
    out = np.array(out)
    out = out[np.argsort(out[:, 2])]
    keep = []
    for k in range(len(out)):
        if all(gcdist(out[k, 0], out[k, 1], out[m, 0], out[m, 1]) > D_MERGE for m in keep):
            keep.append(k)
    return out[keep]


def stitch(cands, maxgap=4, minlen=9, nthr=10):
    """cands: list per step of arrays (n, 6). Greedy nearest-neighbour stitching. minlen 9 points = 48 h span -> 54 h
    with TempestExtremes counting (mintime 54h means last-first >= 54 h -> >= 10 points); we use span >= 54 h."""
    active = []   # each: dict(pts=[(t, row)], last=t)
    done = []
    for t, c in enumerate(cands):
        used = np.zeros(len(c), bool)
        # extend active tracks, closest pairs first
        pairs = []
        for a_i, tr in enumerate(active):
            lt, lr = tr['pts'][-1]
            for k in range(len(c)):
                d = gcdist(lr[0], lr[1], c[k, 0], c[k, 1])
                if d <= R_STEP:
                    pairs.append((d, a_i, k))
        pairs.sort()
        ext = set()
        for d, a_i, k in pairs:
            if a_i in ext or used[k]:
                continue
            active[a_i]['pts'].append((t, c[k]))
            ext.add(a_i)
            used[k] = True
        still = []
        for a_i, tr in enumerate(active):
            if a_i in ext or t - tr['pts'][-1][0] <= maxgap:
                still.append(tr)
            else:
                done.append(tr)
        active = still
        for k in np.where(~used)[0]:
            active.append({'pts': [(t, c[k])]})
    done += active
    tracks = []
    for tr in done:
        ts_ = np.array([p[0] for p in tr['pts']])
        rows = np.array([p[1] for p in tr['pts']])
        if (ts_[-1] - ts_[0]) * 6 < 54:
            continue
        ok = (rows[:, 3] >= 10.0) & (np.abs(rows[:, 0]) <= 50) & (rows[:, 4] < 150.0)
        if ok.sum() < nthr:
            continue
        tracks.append(np.column_stack([ts_, rows]))
    return tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file', required=True)
    ap.add_argument('--phis', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--maxsteps', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    d = nc.Dataset(a.file)
    lat = np.asarray(d['lat'][:], float)
    lon = np.asarray(d['lon'][:], float)
    p = nc.Dataset(a.phis)
    zs = np.asarray(p['PHIS'][0], float) / G
    assert zs.shape == (lat.size, lon.size)
    vt = d['valid_time'][0, :]
    dates = nc.num2date(vt, d['valid_time'].units, d['valid_time'].calendar)
    nt = len(vt) if not a.maxsteps else a.maxsteps
    cand_mask = (np.abs(lat) <= 50)[:, None] & np.ones((1, lon.size), bool)
    cands = []
    CH = 120
    for s in range(0, nt, CH):
        e = min(nt, s + CH)
        ps = np.ma.filled(d['PS'][0, s:e].astype(np.float32), np.nan)
        u = np.ma.filled(d['Uat10m'][0, s:e].astype(np.float32), np.nan)
        v = np.ma.filled(d['Vat10m'][0, s:e].astype(np.float32), np.nan)
        ts = np.ma.filled(d['TS'][0, s:e].astype(np.float32), np.nan)
        ws = np.hypot(u, v)
        for k in range(e - s):
            cands.append(detect(ps[k], ws[k], ts[k], lat, lon, zs, cand_mask))
        if (s // CH) % 10 == 0:
            print(f'step {e}/{nt} {time.time() - t0:.0f}s ncand {np.mean([len(c) for c in cands[-CH:]]):.1f}', flush=True)
    tracks = stitch(cands)
    years = np.array([dt.year for dt in dates[:nt]])
    months = np.array([dt.month for dt in dates[:nt]])
    ny = len(np.unique(years))
    allpts = np.concatenate(tracks) if tracks else np.zeros((0, 7))
    tid = np.concatenate([np.full(len(tr), i) for i, tr in enumerate(tracks)]) if tracks else np.zeros(0)
    gen = np.array([tr[0] for tr in tracks]) if tracks else np.zeros((0, 7))
    np.savez_compressed(a.out, pts=allpts, tid=tid, gen=gen, ntrack=len(tracks), nyears=ny,
                        years=years, months=months, ncand=np.array([len(c) for c in cands]),
                        cols=np.array(['t', 'lat', 'lon', 'ps', 'wmax', 'zs', 'tsanom']))
    print(f'done {len(tracks)} tracks over {ny} yr ({len(tracks) / ny:.1f}/yr) {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
