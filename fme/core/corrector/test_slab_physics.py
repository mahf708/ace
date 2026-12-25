"""Optional slab physics (anomaly transport, entrainment, damping; FLUS from the start SST)."""

import os

import numpy as np
import pytest
import torch

from fme.core.corrector.ocean import OceanCorrector, OceanCorrectorConfig
from fme.core.corrector.slab import (
    SlabDampingConfig,
    SlabEntrainmentConfig,
    SlabHeatingConfig,
    SlabHeatingCorrection,
    SlabTransportConfig,
    mixed_layer_depth,
    slab_increments,
)
from fme.core.distributed import Distributed
from fme.core.distributed.distributed import SpatialParallelismNotImplemented

IFACES = [0.0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410]
N = len(IFACES) - 1
DT = 432000.0
RE = 6.371e6
FIXTURE = "/lcrc/group/e3sm/ac.ngmahfouz/hr-work/redesign/ceiling/slab_fixture_1972-03.npz"


def _physics(**kw):
    return dict(
        transport=SlabTransportConfig(advection_coefficient=kw.get("a", 0.3), diffusivity=kw.get("kappa", 300.0)),
        entrainment=SlabEntrainmentConfig(coefficient=kw.get("ce", 0.2)),
        damping=SlabDampingConfig(extratropical_rate=kw.get("lext", 0.05), tropical_rate=kw.get("ltrop", 0.0)),
    )


def _grid(ny=30, nx=72):
    lat = np.linspace(-58.0, 58.0, ny)
    return lat, nx


def _case(seed=0, ny=30, nx=72, batch=2):
    """Synthetic state/forcing on a small global lat-lon grid with a land block and a
    shallow shelf (dry deep levels)."""
    rng = np.random.default_rng(seed)
    lat, nx = _grid(ny, nx)
    shape = (batch, ny, nx)
    land = np.zeros((ny, nx), bool); land[10:16, 20:30] = True
    shelf = np.zeros((ny, nx), bool); shelf[5:8, 40:50] = True
    sst = 15 + 12 * np.cos(np.deg2rad(lat))[None, :, None] + rng.normal(0, 1.0, shape)
    sst[:, :, 30:34] += 3.0  # a front
    rate = rng.uniform(0.005, 0.06, shape)
    temps = []
    for i in range(N):
        zc = 0.5 * (IFACES[i] + IFACES[i + 1])
        t = sst - rate * max(zc - 15.0, 0) + rng.normal(0, 0.05, shape)
        t[:, land] = np.nan
        if i >= 4:
            t[:, shelf] = np.nan
        temps.append(t.astype(np.float32))
    sst[:, land] = np.nan
    temps[0] = np.where(np.isnan(sst), np.nan, temps[0]).astype(np.float32)
    data = {f"temperatureCoarsened_{i}": torch.tensor(temps[i]) for i in range(N)}
    data["sst"] = torch.tensor(sst.astype(np.float32))
    ice = np.zeros(shape, np.float32); ice[:, :2] = 0.5
    data["ocean_sea_ice_fraction"] = torch.tensor(ice)
    data["velocityZonalCoarsened_0"] = torch.tensor(rng.normal(0, 0.4, shape).astype(np.float32))
    data["velocityMeridionalCoarsened_0"] = torch.tensor(rng.normal(0, 0.2, shape).astype(np.float32))
    z = np.zeros(shape, np.float32)
    f = {}
    for sfx in ("", "_prev"):
        f["FSNS" + sfx] = z + 200 + rng.normal(0, 30, shape).astype(np.float32)
        f["FLDS" + sfx] = z + 380 + rng.normal(0, 20, shape).astype(np.float32)
        f["FLUS" + sfx] = z + 420 + rng.normal(0, 10, shape).astype(np.float32)
        f["LHFLX" + sfx] = z + 100 + rng.normal(0, 20, shape).astype(np.float32)
        f["SHFLX" + sfx] = z + 10 + rng.normal(0, 5, shape).astype(np.float32)
        f["slab_fsns_clim" + sfx] = z + 200
        f["slab_qnonsw_clim" + sfx] = z + (380 - 420 - 100 - 10)
    f["slab_dsst_clim"] = z + rng.normal(0, 0.02, shape).astype(np.float32)
    f["TAUX"] = (rng.normal(0, 0.1, shape) + 0.05).astype(np.float32)
    f["TAUY"] = rng.normal(0, 0.05, shape).astype(np.float32)
    f["slab_transport_clim"] = rng.normal(0, 0.02, shape).astype(np.float32)
    f["slab_entr_clim"] = -np.abs(rng.normal(0, 0.05, shape)).astype(np.float32)
    f["slab_sst_clim_start"] = (sst + rng.normal(0, 0.5, shape)).astype(np.float32)
    forcing = {k: torch.tensor(np.asarray(v, np.float32)) for k, v in f.items()}
    return data, forcing, torch.tensor(lat)


# ---------------- independent numpy reference (same semantics as the analysis code) ----------------
def _np_transport(sst, U, V, kappa, lat, cutoff=80.0, max_cfl=0.8, max_dn=0.2, max_n=200):
    LA = lat[:, None] * np.ones((1, sst.shape[-1]))
    T = sst.astype(np.float64).copy(); wet = np.isfinite(T)
    dx = RE * np.cos(np.deg2rad(LA)) * (2 * np.pi / sst.shape[-1])
    dy = (RE * np.gradient(np.deg2rad(lat)))[:, None] * np.ones_like(T)
    U = np.where(wet, np.nan_to_num(U), 0); V = np.where(wet, np.nan_to_num(V), 0)
    sel = wet & (np.abs(LA) <= cutoff)
    cfl = np.max((np.abs(U) / dx + np.abs(V) / dy)[sel]) * DT
    dif = kappa * DT * np.max((1 / dx ** 2 + 1 / dy ** 2)[sel])
    n = int(min(max(np.ceil(cfl / max_cfl), np.ceil(dif / max_dn), 1), max_n)); h = DT / n
    U = np.where(np.abs(LA) <= cutoff, U, 0); kap = np.where(np.abs(LA) <= cutoff, kappa, 0)
    for _ in range(n):
        Tf = np.where(wet, T, 0.0)
        def nb(a, sh, ax):
            if ax == 1:
                r = np.roll(a, sh, 1); ok = np.roll(wet, sh, 1)
            else:
                r = np.empty_like(a); ok = np.zeros_like(wet)
                if sh == 1:
                    r[1:] = a[:-1]; ok[1:] = wet[:-1]; r[0] = a[0]
                else:
                    r[:-1] = a[1:]; ok[:-1] = wet[1:]; r[-1] = a[-1]
            return np.where(ok, r, a)
        Tw, Te, Ts, Tn = nb(Tf, 1, 1), nb(Tf, -1, 1), nb(Tf, 1, 0), nb(Tf, -1, 0)
        gx = np.where(U > 0, Tf - Tw, Te - Tf) / dx; gy = np.where(V > 0, Tf - Ts, Tn - Tf) / dy
        lp = (Te + Tw - 2 * Tf) / dx ** 2 + (Tn + Ts - 2 * Tf) / dy ** 2
        T = np.where(wet, Tf + h * (-U * gx - V * gy + kap * lp), np.nan)
    return np.nan_to_num(T - sst)


def _np_entr(T, h, tx, ty, ifaces):
    cent = 0.5 * (np.array(ifaces[:-1]) + np.array(ifaces[1:]))[: T.shape[0]]
    wet = np.isfinite(T); nwet = wet.sum(0)
    istar = np.minimum(np.argmax(cent[:, None, None] > h[None], axis=0) + 1, np.maximum(nwet - 1, 0))
    Tb = np.take_along_axis(np.nan_to_num(T), istar[None], 0)[0]
    with np.errstate(invalid="ignore"):
        dTb = np.where(nwet > 1, np.maximum(T[0] - Tb, 0), 0)
        e = -(np.hypot(tx, ty) / 1025.0) ** 1.5 / (9.81 * 2e-4 * h ** 2) * DT * (dTb > 0)
    return np.nan_to_num(e)


def _np_physics_c(data, forcing, lat, b, a, kappa, ce, lext, ltrop, h):
    """SST increment c of the optional physics for batch member b."""
    g = lambda k: data[k][b].numpy().astype(np.float64)  # noqa: E731
    fo = lambda k: forcing[k][b].numpy().astype(np.float64)  # noqa: E731
    sst = g("sst"); T = np.stack([g(f"temperatureCoarsened_{i}") for i in range(N)])
    A = _np_transport(sst, a * g("velocityZonalCoarsened_0"), a * g("velocityMeridionalCoarsened_0"), kappa, lat)
    E = _np_entr(T, h, -fo("TAUX"), -fo("TAUY"), IFACES)
    wt = np.clip((25 - np.abs(lat)) / 10, 0, 1)[:, None]
    ssta = np.nan_to_num(sst - fo("slab_sst_clim_start"))
    c = A - fo("slab_transport_clim") + ce * (E - fo("slab_entr_clim")) - (lext * (1 - wt) + ltrop * wt) * ssta
    return np.where(np.isfinite(sst), c, 0)


def _overlap(h):
    a = np.array(IFACES[:-1])[:, None, None]; bb = np.array(IFACES[1:])[:, None, None]
    return np.clip(np.minimum(h[None], bb) - a, 0, None) / (bb - a)


def _cfg(**kw):
    return SlabHeatingConfig(interfaces=IFACES, n_levels=N, h_min=20.0, **kw)


# ---------------- tests ----------------
def test_defaults_are_off_and_unchanged():
    base = _cfg()
    assert not base.has_physics and not base.flus_from_start_sst
    assert "TAUX" not in base.forcing_names and "slab_transport_clim" not in base.forcing_names
    data, forcing, lat = _case()
    a = slab_increments(data, forcing, base, DT)
    b = slab_increments(data, forcing, base, DT, lat_deg=lat)  # latitudes are ignored when off
    for k in a:
        torch.testing.assert_close(a[k], b[k], equal_nan=True)


def test_forcing_names_when_on():
    names = _cfg(**_physics()).forcing_names
    for n in ("slab_transport_clim", "slab_entr_clim", "slab_sst_clim_start", "TAUX", "TAUY"):
        assert n in names


@pytest.mark.parametrize("ltrop", [0.0, 0.03])
def test_synthetic_matches_numpy(ltrop):
    data, forcing, lat = _case(seed=1)
    kw = dict(a=0.5, kappa=600.0, ce=0.2, lext=0.05, ltrop=ltrop)
    on = slab_increments(data, forcing, _cfg(**_physics(**kw)), DT, lat_deg=lat)
    off = slab_increments(data, forcing, _cfg(), DT)
    temps = torch.stack([data[f"temperatureCoarsened_{i}"] for i in range(N)])
    h = mixed_layer_depth(temps, torch.tensor(IFACES), _cfg()).numpy().astype(np.float64)
    for b in range(temps.shape[1]):
        c = _np_physics_c(data, forcing, lat.numpy(), b, kw["a"], kw["kappa"], kw["ce"], kw["lext"], ltrop, h[b])
        np.testing.assert_allclose((on["sst"] - off["sst"])[b].numpy(), c, rtol=1e-5, atol=2e-6)
        ov = _overlap(h[b])
        for i in range(N):
            exp = np.where(np.isfinite(data[f"temperatureCoarsened_{i}"][b].numpy()), ov[i] * c, 0)
            got = (on[f"temperatureCoarsened_{i}"] - off[f"temperatureCoarsened_{i}"])[b].numpy()
            np.testing.assert_allclose(got, exp, rtol=1e-5, atol=2e-6)
    assert float((on["sst"] - off["sst"]).abs().max()) > 1e-3  # the physics did something


def test_flus_from_start_sst_matches_numpy():
    data, forcing, lat = _case(seed=2)
    cfg = _cfg(flus_from_start_sst=True, sst_kelvin_offset=273.15, flus_emissivity=0.98)
    got = slab_increments(data, forcing, cfg, DT)
    f2 = dict(forcing)
    ice = data["ocean_sea_ice_fraction"]
    ref_flus = 0.98 * 5.670374e-8 * (data["sst"].double() + 273.15) ** 4 + 0.02 * forcing["FLDS"].double()
    f2["FLUS"] = torch.where(ice < 0.01, ref_flus.float(), forcing["FLUS"])
    ref = slab_increments(data, f2, _cfg(), DT)
    for k in ref:
        torch.testing.assert_close(got[k], ref[k], equal_nan=True)
    assert not torch.allclose(torch.nan_to_num(got["sst"]), torch.nan_to_num(slab_increments(data, forcing, _cfg(), DT)["sst"]))


def test_batch_members_independent():
    data, forcing, lat = _case(seed=3, batch=2)
    data["velocityZonalCoarsened_0"][1] *= 4.0  # more sub-steps for member 1 only
    cfg = _cfg(**_physics(a=1.0, kappa=150.0))
    both = slab_increments(data, forcing, cfg, DT, lat_deg=lat)
    one = slab_increments({k: v[:1] for k, v in data.items()}, {k: v[:1] for k, v in forcing.items()}, cfg, DT, lat_deg=lat)
    for k in one:
        torch.testing.assert_close(both[k][:1], one[k], equal_nan=True)


def test_stable_over_30_days():
    """6 autoregressive steps with strong currents (single-step CFL >> 1) and large
    diffusivity: the transport-only SST stays finite and within the initial range."""
    data, forcing, lat = _case(seed=4, batch=1)
    data["velocityZonalCoarsened_0"] = data["velocityZonalCoarsened_0"] * 5.0  # ~2 m/s
    data["velocityMeridionalCoarsened_0"] = data["velocityMeridionalCoarsened_0"] * 5.0
    for k in list(forcing):
        if k.startswith(("FSNS", "FLDS", "FLUS", "LHFLX", "SHFLX", "slab_")):
            forcing[k] = torch.zeros_like(forcing[k])
    # zero net flux anomalies: clim = flux
    forcing["slab_fsns_clim"] = forcing["FSNS"]; forcing["slab_fsns_clim_prev"] = forcing["FSNS_prev"]
    cfg = _cfg(transport=SlabTransportConfig(advection_coefficient=1.0, diffusivity=1000.0))
    lo, hi = float(np.nanmin(data["sst"].numpy())), float(np.nanmax(data["sst"].numpy()))
    st = {k: v.clone() for k, v in data.items()}
    for _ in range(6):
        inc = slab_increments(st, forcing, cfg, DT, lat_deg=lat)
        for k, v in inc.items():
            st[k] = st[k] + v
    s = st["sst"].numpy(); wet = np.isfinite(data["sst"].numpy())
    assert np.all(np.isfinite(s[wet]))
    assert s[wet].min() >= lo - 1e-3 and s[wet].max() <= hi + 1e-3
    assert np.abs(s - data["sst"].numpy())[wet].max() > 0.1  # it moved


def test_refuses_spatially_split_fields(monkeypatch):
    data, forcing, lat = _case(seed=5)
    cfg = _cfg(**_physics())
    with pytest.raises(ValueError):  # a tile: fewer rows than latitudes
        slab_increments({k: v[:, :10] for k, v in data.items()}, {k: v[:, :10] for k, v in forcing.items()}, cfg, DT, lat_deg=lat)
    with pytest.raises(ValueError):  # no latitudes
        slab_increments(data, forcing, cfg, DT)
    dist = Distributed.get_instance()
    monkeypatch.setattr(type(dist), "has_spatial_parallelism", property(lambda self: True))
    with pytest.raises(SpatialParallelismNotImplemented):
        slab_increments(data, forcing, cfg, DT, lat_deg=lat)
    # entrainment/damping alone are column-local and allowed
    slab_increments(data, forcing, _cfg(entrainment=SlabEntrainmentConfig(coefficient=0.2)), DT, lat_deg=lat)


def test_filled_dry_cells_with_wet_masks():
    data, forcing, lat = _case(seed=6)
    cfg = _cfg(**_physics())
    wet = [torch.isfinite(data[f"temperatureCoarsened_{i}"]).float() for i in range(N)]
    filled = {k: torch.nan_to_num(v, nan=0.0) for k, v in data.items()}
    a = slab_increments(data, forcing, cfg, DT, lat_deg=lat)
    b = slab_increments(filled, forcing, cfg, DT, wet, lat_deg=lat)
    for k in a:
        torch.testing.assert_close(a[k], b[k])


def test_through_ocean_corrector_build():
    from fme.core.gridded_ops import LatLonOperations
    import datetime

    data, forcing, lat = _case(seed=7)
    cfg = _cfg(**_physics())
    ops = LatLonOperations(torch.ones(lat.numel(), 72))
    corr = OceanCorrectorConfig(slab_heating=cfg)._build(ops, None, datetime.timedelta(seconds=DT), lat_deg=lat)
    gen = {k: v + 0.1 for k, v in data.items()}
    out = corr(data, gen, forcing, None).corrected
    inc = slab_increments(data, forcing, cfg, DT, lat_deg=lat)
    for k, v in inc.items():
        torch.testing.assert_close(out[k], gen[k] + v, equal_nan=True)
    direct, _ = SlabHeatingCorrection(cfg, DT, None, lat)(data, gen, forcing, None)
    torch.testing.assert_close(direct["sst"], out["sst"], equal_nan=True)


@pytest.mark.skipif(not os.path.exists(FIXTURE), reason="real 0.25-deg fixture not available")
@pytest.mark.parametrize("variant", ["std", "flus0"])
def test_real_quarter_degree_sample_matches_analysis_code(variant):
    """One 1972-03 start at 0.25 deg (720 x 1440, 19 levels) against the numpy analysis
    code that selected the coefficients (redesign/ceiling, stab2 step 1)."""
    d = np.load(FIXTURE)
    a, kappa, ce, lext = (float(x) for x in d["coef"])
    ifaces = [0., 20, 30, 40, 50, 80, 110, 140, 170, 230, 410, 530, 1020, 1080, 1720, 1980, 2820, 3380, 4620, 6380]
    cfg = SlabHeatingConfig(
        interfaces=ifaces, n_levels=19, h_min=20.0,
        transport=SlabTransportConfig(advection_coefficient=a, diffusivity=kappa),
        entrainment=SlabEntrainmentConfig(coefficient=ce),
        damping=SlabDampingConfig(extratropical_rate=lext),
        flus_from_start_sst=(variant == "flus0"), flus_emissivity=float(d["eps"]), sst_kelvin_offset=273.15,
    )
    t = lambda x: torch.from_numpy(np.asarray(x, np.float32))[None]  # noqa: E731
    data = {f"temperatureCoarsened_{i}": t(d["T"][i]) for i in range(19)}
    data.update(sst=t(d["sst"]), ocean_sea_ice_fraction=t(d["ice"]), velocityZonalCoarsened_0=t(d["u"]),
                velocityMeridionalCoarsened_0=t(d["v"]))
    forcing = {k[2:]: t(d[k]) for k in d.files if k.startswith("f_")}
    for k in ("slab_transport_clim", "slab_entr_clim", "slab_sst_clim_start"):
        forcing[k] = t(d[k])
    inc = slab_increments(data, forcing, cfg, DT, lat_deg=torch.from_numpy(d["lat"]))
    ok = np.isfinite(d["sst"])
    np.testing.assert_allclose(inc["sst"][0].numpy()[ok], d[f"exp_sst_{variant}"][ok], rtol=1e-4, atol=2e-5)
    for i in range(19):
        okl = np.isfinite(d["T"][i])
        np.testing.assert_allclose(inc[f"temperatureCoarsened_{i}"][0].numpy()[okl], d[f"exp_T_{variant}"][i][okl], rtol=1e-4, atol=2e-5)


def test_latitudes_from_dataset_info():
    import datetime

    from fme.core.coordinates import LatLonCoordinates
    from fme.core.corrector.ocean import _slab_physics_latitudes
    from fme.core.dataset_info import DatasetInfo

    lat = torch.linspace(-60, 60, 7); lon = torch.arange(36) * 10.0 + 5.0
    info = DatasetInfo(horizontal_coordinates=LatLonCoordinates(lat=lat, lon=lon), timestep=datetime.timedelta(days=5))
    torch.testing.assert_close(_slab_physics_latitudes(info), lat.double())
    bad = DatasetInfo(horizontal_coordinates=LatLonCoordinates(lat=lat, lon=lon[:20]), timestep=datetime.timedelta(days=5))
    with pytest.raises(ValueError):
        _slab_physics_latitudes(bad)


def test_smoothed_stress_entrainment():
    """With previous-window stress names set, entrainment sees (1-w) tau_k + w tau_{k-1};
    equal windows give the unsmoothed result, and the prev names become forcings."""
    data, forcing, lat = _case()
    plain = _cfg(entrainment=SlabEntrainmentConfig(coefficient=0.2))
    smooth_e = SlabEntrainmentConfig(
        coefficient=0.2, zonal_stress_prev_name="TAUX_prev", meridional_stress_prev_name="TAUY_prev"
    )
    smooth = _cfg(entrainment=smooth_e)
    assert "TAUX_prev" in smooth.forcing_names and "TAUY_prev" in smooth.forcing_names
    assert "TAUX_prev" not in plain.forcing_names
    same = dict(forcing, TAUX_prev=forcing["TAUX"], TAUY_prev=forcing["TAUY"])
    a = slab_increments(data, forcing, plain, DT, lat_deg=lat)
    b = slab_increments(data, same, smooth, DT, lat_deg=lat)
    for k in a:
        torch.testing.assert_close(a[k], b[k], equal_nan=True)
    # a 10-day mean equals the plain result driven by the averaged stress
    prev = dict(forcing, TAUX_prev=-forcing["TAUX"] + 0.03, TAUY_prev=0.5 * forcing["TAUY"])
    avg = dict(forcing, TAUX=0.5 * (forcing["TAUX"] + prev["TAUX_prev"]), TAUY=0.5 * (forcing["TAUY"] + prev["TAUY_prev"]))
    c = slab_increments(data, prev, smooth, DT, lat_deg=lat)
    d = slab_increments(data, avg, plain, DT, lat_deg=lat)
    for k in c:
        torch.testing.assert_close(c[k], d[k], equal_nan=True)
    assert any(not torch.allclose(torch.nan_to_num(a[k]), torch.nan_to_num(c[k])) for k in a)
    with pytest.raises(ValueError, match="both"):
        SlabEntrainmentConfig(coefficient=0.2, zonal_stress_prev_name="TAUX_prev")
