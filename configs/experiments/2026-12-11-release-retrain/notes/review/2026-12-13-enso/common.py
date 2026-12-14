"""Shared ENSO-feedback helpers (CLIVAR 2020 / Planton et al. 2021 definitions, re-implemented as in the old
campaign's W3 analysis, whose scripts no longer exist on disk).

Boxes (lat, lon E):  Nino3 5S-5N 210-270, Nino3.4 5S-5N 190-240, Nino4 5S-5N 160-210,
eq. Pacific (WWV proxy, SSH) 5S-5N 120-280.  Maps: 20S-20N, 120-290E.
Anomalies: remove the monthly climatology, then a linear trend (as eval/metrics.py _nino_stats).
"""
import numpy as np

BOXES = {"n3": (-5, 5, 210, 270), "n34": (-5, 5, 190, 240), "n4": (-5, 5, 160, 210), "eqp": (-5, 5, 120, 280)}
MAP = (-20, 20, 120, 290)


def box_index(lat, lon, b):
    la = np.flatnonzero((lat >= b[0]) & (lat <= b[1]))
    lo = np.flatnonzero((lon >= b[2]) & (lon <= b[3]))
    return la, lo


def wmean(x, lat):
    """area mean over the last two dims (lat, lon) with cos(lat) weights, NaN-aware."""
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(x.shape[-1])[None, :]
    m = np.isfinite(x)
    return np.nansum(np.where(m, x, 0) * w, axis=(-2, -1)) / np.sum(m * w, axis=(-2, -1))


def anom(x):
    """x (time, ...) monthly starting in January; returns anomalies, trend removed; time trimmed to whole years."""
    n = x.shape[0] // 12 * 12
    x = x[:n]
    y = x.reshape((n // 12, 12) + x.shape[1:])
    a = (y - np.nanmean(y, 0)).reshape(x.shape)
    t = np.arange(n) - (n - 1) / 2
    sh = (n,) + (1,) * (x.ndim - 1)
    tt = t.reshape(sh)
    am = np.where(np.isfinite(a), a, 0.0)
    b = (am * tt).sum(0) / (tt ** 2).sum()
    return a - b * tt


def reg(y, x):
    x = x - x.mean()
    y = y - np.nanmean(y, 0)
    return np.nansum(y * x.reshape((-1,) + (1,) * (y.ndim - 1)), 0) / (x ** 2).sum()


def lagcorr(a, b, lags):
    """corr(a(t), b(t+lag)): positive lag = a leads b."""
    out = []
    for L in lags:
        if L >= 0:
            x, y = a[: len(a) - L], b[L:]
        else:
            x, y = a[-L:], b[: len(b) + L]
        out.append(np.corrcoef(x, y)[0, 1])
    return np.array(out)


def period_stats(a):
    """a = Nino3.4 anomaly series. spectral peak (yr, 1.2-10 yr), AR(2)-implied period (yr), lag of ACF minimum (mo),
    first zero crossing of ACF (mo), lag-12 autocorrelation, fraction of variance at periods > 4 yr."""
    n = len(a)
    f = np.fft.rfftfreq(n, 1 / 12)
    s = np.abs(np.fft.rfft(a - a.mean())) ** 2
    k = (f > 1 / 10) & (f < 1 / 1.2)
    peak = 1 / f[k][np.argmax(s[k])]
    lo = s[(f > 0) & (f < 1 / 4)].sum() / s[(f > 1 / 10) & (f < 1 / 1.2)].sum()  # >4 yr share within 1.2-10 yr band
    acf = lagcorr(a, a, range(0, 61))
    zc = int(np.argmax(acf < 0)) if (acf < 0).any() else np.nan
    amin = int(np.argmin(acf[1:]) + 1)
    # AR(2) on a 3-month mean series sampled monthly -> use monthly Yule-Walker on 3-mo running mean
    r1, r2 = acf[1], acf[2]
    phi1 = r1 * (1 - r2) / (1 - r1 ** 2)
    phi2 = (r2 - r1 ** 2) / (1 - r1 ** 2)
    disc = phi1 ** 2 + 4 * phi2
    if disc < 0:
        per = 2 * np.pi / np.arccos(phi1 / (2 * np.sqrt(-phi2))) / 12
    else:
        per = np.nan
    return dict(peak_yr=float(peak), ar2_period_yr=float(per), acf_min_lag_mo=amin, acf_zero_mo=zc,
                acf12=float(acf[12]), acf24=float(acf[24]), lowfreq_frac=float(lo), acf=acf)
