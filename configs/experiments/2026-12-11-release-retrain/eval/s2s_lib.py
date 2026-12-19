"""W9 S2S diagnostics library (11-30): AR detection, MJO RMM / Wheeler-Kiladis spectra / propagation, BSISO, BAM.
Methods as pre-registered in notes/fixes-20261130/PREREG-W9-S2S.txt. Pure numpy/scipy; arrays are (time, lat, lon)
with lat ascending, lon 0..360 ascending unless stated.
"""
import numpy as np
from scipy import ndimage, signal

R_EARTH = 6371.0  # km
G = 9.80665


# ----------------------------------------------------------------------------------------------- helpers
def harmonic_clim(x, doy, nharm=3, period=365.0):
    """Mean + first nharm annual harmonics fitted by least squares; x (time, ...), doy (time,) day of year."""
    t = 2 * np.pi * np.asarray(doy, float) / period
    cols = [np.ones_like(t)]
    for k in range(1, nharm + 1):
        cols += [np.cos(k * t), np.sin(k * t)]
    A = np.stack(cols, 1)
    sh = x.shape
    coef, *_ = np.linalg.lstsq(A, x.reshape(sh[0], -1), rcond=None)
    return coef, A


def harmonic_eval(coef, doy, nharm=3, period=365.0):
    t = 2 * np.pi * np.asarray(doy, float) / period
    cols = [np.ones_like(t)]
    for k in range(1, nharm + 1):
        cols += [np.cos(k * t), np.sin(k * t)]
    return np.stack(cols, 1) @ coef


def anomalies(x, doy, nharm=3):
    coef, A = harmonic_clim(x, doy, nharm)
    return x - (A @ coef).reshape(x.shape), coef


def remove_prev_mean(x, n=120):
    """x (time, ...): subtract the mean of the previous n days (first n days: mean of what exists, >= 30 d else nan)."""
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x], 0), 0)
    out = np.full_like(x, np.nan, dtype=float)
    for i in range(x.shape[0]):
        lo = max(0, i - n)
        if i - lo >= min(n, 30):
            out[i] = x[i] - (c[i] - c[lo]) / (i - lo)
    return out


def lat_band_mean(x, lat, lo, hi):
    m = (lat >= lo) & (lat <= hi)
    w = np.cos(np.deg2rad(lat[m]))
    return np.tensordot(x[..., m, :], w / w.sum(), axes=([-2], [0]))


def to_lon(x, lon, newlon):
    """Periodic linear interpolation along the last axis."""
    lon_ext = np.concatenate([lon - 360, lon, lon + 360])
    x_ext = np.concatenate([x, x, x], -1)
    f = np.empty(x.shape[:-1] + (len(newlon),))
    flat = x_ext.reshape(-1, x_ext.shape[-1])
    fo = f.reshape(-1, len(newlon))
    for i in range(flat.shape[0]):
        fo[i] = np.interp(newlon, lon_ext, flat[i])
    return f


def lanczos_bandpass(x, lo_days, hi_days, nwts=201, axis=0):
    """Lanczos band-pass (periods lo..hi days) along axis; ends are nan (half window)."""
    def lowpass_w(fc):
        n = nwts // 2
        k = np.arange(-n, n + 1)
        sigma = np.sinc(k / n)
        w = 2 * fc * np.sinc(2 * fc * k) * sigma
        return w
    w = lowpass_w(1.0 / lo_days) - lowpass_w(1.0 / hi_days)
    y = ndimage.convolve1d(np.nan_to_num(x), w, axis=axis, mode="constant")
    n = nwts // 2
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(0, n)
    y[tuple(sl)] = np.nan
    sl[axis] = slice(-n, None)
    y[tuple(sl)] = np.nan
    return y


# ----------------------------------------------------------------------------------------------- MJO RMM
RMM_LON = np.arange(0, 360, 2.5)


def rmm_fields(olr, u850, u200, lat, lon):
    """Daily anomaly fields (time, lat, lon) -> 15S-15N means on RMM_LON: (time, 144) each."""
    return [to_lon(lat_band_mean(f, lat, -15, 15), lon, RMM_LON) for f in (olr, u850, u200)]


def rmm_eofs(fields):
    """fields: list of 3 (time, 144) anomaly arrays (120-d mean removed), obs. Returns dict with normalisation
    factors, EOF1/2 (432,), PC s.d., variance fractions."""
    ok = np.all([np.isfinite(f).all(1) for f in fields], 0)
    norms = [np.sqrt(np.nanmean(f[ok] ** 2)) for f in fields]  # field-wide s.d.
    X = np.concatenate([f[ok] / s for f, s in zip(fields, norms)], 1)
    U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    ev = S ** 2 / (S ** 2).sum()
    eofs = Vt[:2]
    pcs = X @ eofs.T
    sd = pcs.std(0)
    # sign convention as WH04: EOF1 has negative OLR (enhanced convection) over the Maritime Continent/W Pacific
    # region (100-150E) ... choose: EOF1 OLR at 120E < 0 ; EOF2 OLR at 150E... use WH04: EOF2 OLR negative over IO
    i120, i80 = np.argmin(abs(RMM_LON - 120)), np.argmin(abs(RMM_LON - 80))
    if eofs[0, i120] > 0:
        eofs[0] *= -1
    if eofs[1, i80] > 0:
        eofs[1] *= -1
    pcs = X @ eofs.T
    return {"norms": np.array(norms), "eofs": eofs, "pc_sd": pcs.std(0), "varfrac": ev[:4]}


def rmm_project(fields, E):
    X = np.concatenate([f / s for f, s in zip(fields, E["norms"])], -1)
    return (X @ E["eofs"].T) / E["pc_sd"]


def rmm_phase_amp(r1, r2):
    amp = np.hypot(r1, r2)
    ang = np.arctan2(r2, r1)  # phase 1 at angle in (-pi, -3pi/4] ... WH04: phase 1 = (-180,-135] deg
    phase = (np.floor((np.rad2deg(ang) + 180) / 45).astype(int) % 8) + 1
    return phase, amp


def bivariate_cor_rmse(f1, f2, o1, o2):
    """f*, o* (n_cases,) at one lead: WH-style bivariate correlation and RMSE."""
    num = np.nansum(o1 * f1 + o2 * f2)
    den = np.sqrt(np.nansum(o1 ** 2 + o2 ** 2)) * np.sqrt(np.nansum(f1 ** 2 + f2 ** 2))
    rmse = np.sqrt(np.nanmean((o1 - f1) ** 2 + (o2 - f2) ** 2))
    return num / den, rmse


# ----------------------------------------------------------------------------------------------- WK spectra
def wk_spectrum(x, lat, lon, seg=96, overlap=65, latmax=15.0):
    """Symmetric WK raw power. x (time, lat, lon) daily anomalies. Returns (freq cpd, wavenumber, power[freq, k])
    with positive k = EASTWARD propagation for positive frequency (verified with a synthetic wave in self-test)."""
    m = (lat >= -latmax) & (lat <= latmax)
    xs = x[:, m]
    la = lat[m]
    # symmetric part: average with the latitude-mirrored field (interpolated to -lat)
    mir = np.stack([np.array([np.interp(-l, la, xs[t, :, j]) for l in la]).T for t in range(0)], 0) if False else None
    if np.allclose(la, -la[::-1], atol=1e-3):
        flip = xs[:, ::-1]  # latitudes symmetric about the equator: mirror = reversal
    else:
        flip = np.empty_like(xs)
        for j in range(xs.shape[2]):
            for t in range(xs.shape[0]):
                flip[t, :, j] = np.interp(-la, la, xs[t, :, j])
    sym = 0.5 * (xs + flip)
    nt = sym.shape[0]
    step = seg - overlap
    taper = signal.windows.tukey(seg, 0.2)[:, None, None]
    P = 0
    nseg = 0
    for s0 in range(0, nt - seg + 1, step):
        blk = sym[s0:s0 + seg]
        if not np.isfinite(blk).all():
            continue
        blk = signal.detrend(blk, axis=0) * taper
        F = np.fft.fft(np.fft.fft(blk, axis=2), axis=0)  # time freq index m, zonal index n
        P = P + (np.abs(F) ** 2).sum(1)
        nseg += 1
    P = P / max(nseg, 1)
    nlon = sym.shape[2]
    freq = np.fft.fftfreq(seg, d=1.0)
    k = np.fft.fftfreq(nlon, d=1.0 / nlon)
    # numpy: exp(-i(w t + k' x)); an eastward wave exp(i(k x - w t)) appears at (freq=-w... ) -> map so that
    # output k>0, f>0 means eastward: take f>0 rows and flip the sign of k.
    pos = freq > 0
    Pf = P[pos][:, :]
    kk = -k
    order = np.argsort(kk)
    return freq[pos], kk[order], Pf[:, order], nseg


def east_west_ratio(freq, k, P, kmin=1, kmax=3, pmin=30, pmax=96):
    fm = (freq >= 1.0 / pmax) & (freq <= 1.0 / pmin)
    e = P[np.ix_(fm, (k >= kmin) & (k <= kmax))].sum()
    w = P[np.ix_(fm, (k <= -kmin) & (k >= -kmax))].sum()
    return e / w, e, w


# ----------------------------------------------------------------------------------------------- BSISO
def bsiso_domain(x, lat, lon):
    ml = (lat >= -10) & (lat <= 40)
    mo = (lon >= 40) & (lon <= 160)
    return x[:, ml][:, :, mo], lat[ml], lon[mo]


def mv_eof(fields, w, n=2):
    """fields: list of (time, npts) anomaly arrays; w (npts,) sqrt-area weights. Returns EOFs, norms, varfrac, pc sd."""
    norms = [np.sqrt(np.nanmean(f ** 2)) for f in fields]
    X = np.concatenate([f / s * w for f, s in zip(fields, norms)], 1)
    ok = np.isfinite(X).all(1)
    U, S, Vt = np.linalg.svd(X[ok] - X[ok].mean(0), full_matrices=False)
    ev = S ** 2 / (S ** 2).sum()
    pcs = X[ok] @ Vt[:n].T
    return {"eofs": Vt[:n], "norms": np.array(norms), "w": w, "varfrac": ev[:4], "pc_sd": pcs.std(0)}


def mv_project(fields, E):
    X = np.concatenate([f / s * E["w"] for f, s in zip(fields, E["norms"])], 1)
    return X @ E["eofs"].T, X


def explained_by(X, eofs):
    """Fraction of total variance of X (time, npts; already normalised/weighted) captured by projection on eofs."""
    ok = np.isfinite(X).all(1)
    Xc = X[ok] - X[ok].mean(0)
    pcs = Xc @ eofs.T
    return (pcs ** 2).sum() / (Xc ** 2).sum()


# ----------------------------------------------------------------------------------------------- BAM
def layer_wind_300(u3, u4):
    """dp-weighted mean of layers 3 (120-323 hPa) and 4 (323-508 hPa) for a 1000 hPa column."""
    return (203.0 * u3 + 185.0 * u4) / 388.0


def zonal_eke(u, v):
    us = u - u.mean(-1, keepdims=True)
    vs = v - v.mean(-1, keepdims=True)
    return 0.5 * (us ** 2 + vs ** 2).mean(-1)  # (time, lat)


def bam_eof(eke_anom, lat):
    """eke_anom (time, lat) 20-70S anomalies; returns EOF1 (cos-lat weighted), PC1 (standardised), varfrac."""
    m = (lat >= -70) & (lat <= -20)
    w = np.sqrt(np.cos(np.deg2rad(lat[m])))
    X = eke_anom[:, m] * w
    ok = np.isfinite(X).all(1)
    U, S, Vt = np.linalg.svd(X[ok] - X[ok].mean(0), full_matrices=False)
    e1 = Vt[0]
    if e1.mean() < 0:
        e1 = -e1
    pc = np.full(eke_anom.shape[0], np.nan)
    pc[ok] = (X[ok] - X[ok].mean(0)) @ e1
    sd = np.nanstd(pc)
    return {"eof": e1, "w": w, "mask": m, "pc": pc / sd, "pc_sd": sd, "mean": X[ok].mean(0),
            "varfrac": (S ** 2 / (S ** 2).sum())[:3]}


def bam_project(eke_anom, E):
    X = eke_anom[:, E["mask"]] * E["w"]
    return ((X - E["mean"]) @ E["eof"]) / E["pc_sd"]


def spectrum_peak(pc, nseg=256, band=(10, 50)):
    """Welch spectrum of a daily series (nan gaps split into segments); returns period of max power in band,
    the AR(1) red-noise 95% bound ratio at that period, freq, power, red."""
    x = np.asarray(pc, float)
    ok = np.isfinite(x)
    x = np.where(ok, x, 0.0)
    f, p = signal.welch(x - x[ok].mean(), fs=1.0, nperseg=nseg, detrend="linear")
    r1 = np.corrcoef(x[ok][:-1], x[ok][1:])[0, 1]
    red = (1 - r1 ** 2) / (1 - 2 * r1 * np.cos(2 * np.pi * f) + r1 ** 2)
    red = red * p[1:].mean() / red[1:].mean()
    dof = 2 * (2 * len(x) / nseg - 1)
    from scipy.stats import chi2
    bound = red * chi2.ppf(0.95, dof) / dof
    per = np.where(f > 0, 1 / np.maximum(f, 1e-9), np.inf)
    mb = (per >= band[0]) & (per <= band[1])
    i = np.where(mb)[0][np.argmax(p[mb])]
    return {"period": float(per[i]), "ratio_to_95": float(p[i] / bound[i]), "r1": float(r1), "f": f, "p": p,
            "bound": bound}


def acf(x, maxlag=40):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    xm = x - x[ok].mean()
    out = []
    for L in range(maxlag + 1):
        a, b = xm[:len(x) - L], xm[L:]
        m = np.isfinite(a) & np.isfinite(b)
        out.append(np.sum(a[m] * b[m]) / np.sqrt(np.sum(a[m] ** 2) * np.sum(b[m] ** 2)))
    return np.array(out)


# ----------------------------------------------------------------------------------------------- AR detection
def ivt_thresholds(ivt, months, floor=100.0, q=85.0):
    """ivt (time, lat, lon) daily climatology sample; months (time,) 1..12. 85th percentile per calendar month from a
    5-month window centred on the month; floor 100 kg/m/s. Returns (12, lat, lon)."""
    thr = np.empty((12,) + ivt.shape[1:], np.float32)
    for m in range(1, 13):
        win = [((m - 1 + d) % 12) + 1 for d in (-2, -1, 0, 1, 2)]
        sel = np.isin(months, win)
        thr[m - 1] = np.maximum(np.nanpercentile(ivt[sel], q, axis=0), floor)
    return thr


_STRUCT8 = np.ones((3, 3), bool)


def _label_periodic(mask):
    lab, n = ndimage.label(mask, structure=_STRUCT8)
    if n == 0:
        return lab, 0
    # merge labels across the dateline (columns 0 and -1, 8-connectivity)
    parent = np.arange(n + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    L, Rr = lab[:, 0], lab[:, -1]
    ny = mask.shape[0]
    for i in range(ny):
        if L[i] == 0:
            continue
        for di in (-1, 0, 1):
            j = i + di
            if 0 <= j < ny and Rr[j]:
                a, b = find(L[i]), find(Rr[j])
                if a != b:
                    parent[max(a, b)] = min(a, b)
    roots = np.array([find(a) for a in range(n + 1)])
    return roots[lab], n


def detect_ars(ivtu, ivtv, thr, lat, lon, min_len=2000.0, min_ratio=2.0, max_angle=45.0, min_pole=50.0,
               fixed=None):
    """One day: ivtu/ivtv (lat, lon); thr (lat, lon) threshold (or fixed scalar when `fixed`). Returns AR mask (bool)
    and list of object dicts (centroid lat/lon, length km, width km, mean IVT)."""
    ivt = np.hypot(ivtu, ivtv)
    cand = ivt > (fixed if fixed is not None else thr)
    cand[np.abs(lat) < 10] = False  # no tropical ARs (GW use a similar coherence/latitude screen)
    lab, n = _label_periodic(cand)
    out = np.zeros_like(cand)
    objs = []
    if n == 0:
        return out, objs
    lat2 = np.broadcast_to(lat[:, None], ivt.shape)
    lon2 = np.broadcast_to(lon[None, :], ivt.shape)
    dlat = np.deg2rad(np.gradient(lat))[:, None]
    dlon = np.deg2rad(360.0 / len(lon))
    area = (R_EARTH ** 2) * np.cos(np.deg2rad(lat2)) * dlat * dlon
    sl = ndimage.find_objects(lab)
    for idx in np.unique(lab[lab > 0]):
        s0 = sl[idx - 1]  # bounding box (whole lon range for dateline-merged objects); same cells as lab == idx
        ms = lab[s0] == idx
        ncell = ms.sum()
        if ncell < 10:
            continue
        m = np.zeros_like(cand)
        m[s0] = ms
        la, lo = lat2[s0][ms], lon2[s0][ms]
        # local tangent plane around the circular-mean longitude
        lo0 = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(lo)).mean()))
        dlo = (lo - lo0 + 180) % 360 - 180
        la0 = la.mean()
        x = R_EARTH * np.cos(np.deg2rad(la)) * np.deg2rad(dlo)
        y = R_EARTH * np.deg2rad(la - la0)
        X = np.stack([x - x.mean(), y - y.mean()], 1)
        cov = X.T @ X / len(X)
        evals, evecs = np.linalg.eigh(cov)
        ax = evecs[:, 1]
        proj = X @ ax
        length = proj.max() - proj.min()
        a = area[s0][ms].sum()
        width = a / max(length, 1e-6)
        if length < min_len or length / width <= min_ratio:
            continue
        mu, mv = ivtu[s0][ms].mean(), ivtv[s0][ms].mean()
        ang = np.rad2deg(np.arccos(abs(mu * ax[0] + mv * ax[1]) / max(np.hypot(mu, mv), 1e-9)))
        if ang > max_angle:
            continue
        pole = mv * np.sign(la0)
        if pole < min_pole:
            continue
        out |= m
        objs.append({"lat": float(la0), "lon": float(lo0 % 360), "length": float(length), "width": float(width),
                     "ivt": float(ivt[s0][ms].mean()), "area": float(a)})
    return out, objs


def self_test():
    # WK sign: an eastward wave cos(k x - w t), k=2, period 40 d must land at k=+2, f=1/40 (nearest bin)
    t = np.arange(960)
    lon = np.arange(0, 360, 2.5)
    lat = np.arange(-15, 15.1, 2.5)
    x = np.cos(2 * np.deg2rad(lon)[None, None, :] - 2 * np.pi * t[:, None, None] / 48.0) * np.ones((1, len(lat), 1))
    f, k, P, _ = wk_spectrum(x, lat, lon)
    i, j = np.unravel_index(np.argmax(P), P.shape)
    assert k[j] == 2 and abs(1 / f[i] - 48) < 3, (k[j], 1 / f[i])
    r, *_ = east_west_ratio(f, k, P, pmin=30, pmax=96)
    assert r > 100
    # AR: a long tilted band of strong poleward IVT at 30-50N must be found, a round blob not
    lat = np.linspace(-89.5, 89.5, 180)
    lon = np.arange(0.5, 360, 1.0)
    u = np.zeros((180, 360))
    v = np.zeros((180, 360))
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    band = (np.abs((LA - 30) - 0.5 * (LO - 200)) < 2) & (LO > 200) & (LO < 240)
    u[band], v[band] = 300.0, 300.0
    blob = (LA + 40) ** 2 + (LO - 100) ** 2 < 9
    u[blob], v[blob] = 0.0, -400.0
    m, objs = detect_ars(u, v, np.full((180, 360), 100.0), lat, lon)
    assert len(objs) == 1 and objs[0]["lat"] > 30, objs
    print("s2s_lib self-test ok")


if __name__ == "__main__":
    self_test()
