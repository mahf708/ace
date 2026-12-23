import numpy as np
import pytest
import torch

from fme.core.corrector.ocean import OceanCorrectorConfig
from fme.core.corrector.slab import (
    SlabHeatingConfig,
    SlabHeatingCorrection,
    mixed_layer_depth,
    shortwave_transmission,
    slab_increments,
)

INTERFACES = [0, 20, 30, 40, 50, 80, 110, 140, 170, 230, 410]
N = len(INTERFACES) - 1
DT = 432000.0
RC = 1025.0 * 3990.0


def _config(**kw):
    return SlabHeatingConfig(interfaces=[float(x) for x in INTERFACES], n_levels=N, **kw)


def _state(shape=(2, 3, 4), seed=0, profile=None):
    g = torch.Generator().manual_seed(seed)
    if profile is None:
        # warm top, cooling with depth at a random rate
        rate = torch.rand(shape, generator=g) * 0.05
        temps = [20.0 - rate * (0.5 * (INTERFACES[i] + INTERFACES[i + 1])) for i in range(N)]
    else:
        temps = [torch.full(shape, float(v)) for v in profile]
    data = {f"temperatureCoarsened_{i}": t for i, t in enumerate(temps)}
    data["sst"] = temps[0] + 273.15
    data["ocean_sea_ice_fraction"] = torch.zeros(shape)
    return data


def _forcing(shape=(2, 3, 4), sw=0.0, ns=0.0, sw_prev=0.0, ns_prev=0.0, dsst=0.0):
    z = torch.zeros(shape)
    f = {"FSNS": z + 200 + sw, "slab_fsns_clim": z + 200, "FLDS": z + 400 + ns, "FLUS": z + 450,
         "LHFLX": z + 100, "SHFLX": z + 10, "slab_qnonsw_clim": z + (400 - 450 - 100 - 10), "slab_dsst_clim": z + dsst}
    f.update({"FSNS_prev": z + 200 + sw_prev, "slab_fsns_clim_prev": z + 200, "FLDS_prev": z + 400 + ns_prev, "FLUS_prev": z + 450,
              "LHFLX_prev": z + 100, "SHFLX_prev": z + 10, "slab_qnonsw_clim_prev": z + (400 - 450 - 100 - 10)})
    return f


def _reference(state, forcing, cfg):
    """Independent numpy implementation of the slab (module docstring)."""
    T = np.stack([state[f"temperatureCoarsened_{i}"].numpy() for i in range(N)]).astype(np.float64)
    zi = np.array(INTERFACES, float); zc = 0.5 * (zi[:-1] + zi[1:])
    out_h = np.empty(T.shape[1:])
    for idx in np.ndindex(*T.shape[1:]):
        col = T[(slice(None),) + idx]; wet = np.isfinite(col); bottom = zi[1:][wet][-1] if wet.any() else 0.0
        h = min(bottom, cfg.h_max)
        for i in range(1, N):
            if wet[i] and wet[i - 1] and col[0] - col[i] >= cfg.mld_threshold:
                a, b = col[0] - col[i - 1], col[0] - col[i]
                fr = np.clip((cfg.mld_threshold - a) / max(b - a, 1e-6), 0, 1); h = zc[i - 1] + fr * (zc[i] - zc[i - 1]); break
        out_h[idx] = min(min(max(h, cfg.h_min), cfg.h_max), max(bottom, cfg.h_min))
    f = {k: v.numpy().astype(np.float64) for k, v in forcing.items()}
    sw = 0.5 * ((f["FSNS"] - f["slab_fsns_clim"]) + (f["FSNS_prev"] - f["slab_fsns_clim_prev"]))
    ns = 0.5 * ((f["FLDS"] - f["FLUS"] - f["LHFLX"] - f["SHFLX"] - f["slab_qnonsw_clim"]) +
                (f["FLDS_prev"] - f["FLUS_prev"] - f["LHFLX_prev"] - f["SHFLX_prev"] - f["slab_qnonsw_clim_prev"]))
    op = 1 - np.clip(state["ocean_sea_ice_fraction"].numpy(), 0, 1); sw, ns = sw * op, ns * op
    R = lambda z: 0.58 * np.exp(-z / 0.35) + 0.42 * np.exp(-z / 23.0)
    h = out_h; dml = (ns + sw * (1 - R(h))) * DT / (RC * h)
    inc = {}
    for i in range(N):
        a, b = zi[i], zi[i + 1]
        ov = np.clip(np.minimum(h, b) - a, 0, None) / (b - a)
        below = np.clip(R(np.maximum(h, a)) - R(b), 0, None) * (h < b)
        inc[f"temperatureCoarsened_{i}"] = ov * dml + sw * below * DT / (RC * (b - a))
    inc["sst"] = dml + f["slab_dsst_clim"]
    return inc, h


def test_zero_residual_matches_reference():
    cfg = _config(); st = _state(); fo = _forcing(sw=30.0, ns=-20.0, sw_prev=10.0, ns_prev=5.0, dsst=0.01)
    got = slab_increments(st, fo, cfg, DT); ref, _ = _reference(st, fo, cfg)
    for k in ref:
        np.testing.assert_allclose(got[k].numpy(), ref[k], rtol=1e-5, atol=1e-8)
    gen = {k: v.clone() for k, v in st.items()}  # zero residual: generated = start
    out, _ = SlabHeatingCorrection(cfg, DT)(st, gen, fo, None)
    for k in ref:
        np.testing.assert_allclose((out[k] - st[k]).numpy(), ref[k], rtol=1e-5, atol=5e-5)  # float32 at ~293 K


def test_two_step_pulse_half_then_half():
    cfg = _config(); st = _state(profile=[20, 20, 20, 19.0, 18, 17, 16, 15, 14, 13])
    h = mixed_layer_depth(torch.stack([st[f"temperatureCoarsened_{i}"] for i in range(N)]),
                          torch.tensor(INTERFACES, dtype=torch.float32), cfg)
    first = slab_increments(st, _forcing(ns=100.0), cfg, DT)["temperatureCoarsened_0"]
    second = slab_increments(st, _forcing(ns_prev=100.0), cfg, DT)["temperatureCoarsened_0"]
    full = 100.0 * DT / (RC * h)
    torch.testing.assert_close(first, 0.5 * full); torch.testing.assert_close(second, 0.5 * full)


def test_wet_column_heat_conservation():
    cfg = _config(); st = _state(seed=3); fo = _forcing(sw=50.0, ns=-30.0, sw_prev=20.0, ns_prev=-10.0)
    inc = slab_increments(st, fo, cfg, DT)
    dz = torch.tensor(np.diff(INTERFACES), dtype=torch.float32)
    heat = sum(inc[f"temperatureCoarsened_{i}"] * dz[i] for i in range(N)) * RC
    sw, ns = 0.5 * (50 + 20), 0.5 * (-30 - 10)
    expected = (ns + sw * (1 - float(shortwave_transmission(torch.tensor(float(INTERFACES[-1])))))) * DT
    torch.testing.assert_close(heat, torch.full_like(heat, expected), rtol=1e-4, atol=1e-3)


def test_no_dependence_on_generated_state():
    cfg = _config(); st = _state(); fo = _forcing(sw=10.0, ns=10.0)
    corr = SlabHeatingCorrection(cfg, DT)
    g1 = {k: v + 0.0 for k, v in st.items()}; g2 = {k: v + 5.0 * torch.rand_like(v) for k, v in st.items()}
    o1, _ = corr(st, g1, fo, None); o2, _ = corr(st, g2, fo, None)
    for k in o1:
        torch.testing.assert_close(o1[k] - g1[k], o2[k] - g2[k])


def test_sea_ice_and_dry_levels():
    cfg = _config(); st = _state(); st["ocean_sea_ice_fraction"] = torch.ones_like(st["ocean_sea_ice_fraction"])
    inc = slab_increments(st, _forcing(sw=100.0, ns=100.0), cfg, DT)
    for i in range(N):
        assert torch.all(inc[f"temperatureCoarsened_{i}"] == 0)
    st = _state(); st["temperatureCoarsened_9"][:] = float("nan")
    inc = slab_increments(st, _forcing(sw=100.0, ns=100.0), cfg, DT)
    assert torch.all(inc["temperatureCoarsened_9"] == 0) and torch.all(torch.isfinite(inc["temperatureCoarsened_0"]))


def test_corrector_config_applies_slab_first():
    cfg = OceanCorrectorConfig(slab_heating=_config())
    assert "FSNS_prev" in cfg.slab_heating.forcing_names and "slab_dsst_clim" in cfg.slab_heating.forcing_names
    with pytest.raises(ValueError):
        SlabHeatingConfig(interfaces=[0.0, 10.0], n_levels=3)


def test_through_ocean_corrector_sequence():
    from fme.core.corrector.ocean import OceanCorrector

    cfg = _config(); st = _state(); fo = _forcing(sw=40.0, ns=-15.0, sw_prev=5.0, ns_prev=5.0, dsst=0.02)
    gen = {k: v + 0.1 for k, v in st.items()}
    result = OceanCorrector([SlabHeatingCorrection(cfg, DT)])(st, gen, fo, None)
    inc = slab_increments(st, fo, cfg, DT)
    for k, v in inc.items():
        torch.testing.assert_close(result.corrected[k], gen[k] + v)


def test_mixed_layer_depth_bounds():
    cfg = _config(h_min=20.0, h_max=100.0)
    # crossing deep in the column (would be ~320 m) must be capped at h_max
    prof = [20.0] * 9 + [10.0]
    st = _state(profile=prof)
    h = mixed_layer_depth(torch.stack([st[f"temperatureCoarsened_{i}"] for i in range(N)]), torch.tensor(INTERFACES, dtype=torch.float32), cfg)
    assert torch.all(h <= 100.0) and torch.all(h >= 20.0)
    # crossing right below the top layer is floored at h_min
    st = _state(profile=[20.0, 15.0] + [14.0] * 8)
    h = mixed_layer_depth(torch.stack([st[f"temperatureCoarsened_{i}"] for i in range(N)]), torch.tensor(INTERFACES, dtype=torch.float32), cfg)
    torch.testing.assert_close(h, torch.full_like(h, 20.0))


def test_filled_dry_cells_with_wet_masks():
    """The stepper fills dry cells with a finite value before the corrector; with the
    per-level wet masks the slab must equal the NaN-marked case."""
    cfg = _config(); st = _state(seed=5); fo = _forcing(sw=60.0, ns=-25.0, sw_prev=10.0, ns_prev=5.0)
    dry_from = 4  # levels >= 4 dry in the first column
    st_nan = {k: v.clone() for k, v in st.items()}; st_fill = {k: v.clone() for k, v in st.items()}
    wet = []
    for i in range(N):
        m = torch.ones_like(st["temperatureCoarsened_0"])
        if i >= dry_from:
            m[0, 0, 0] = 0.0
            st_nan[f"temperatureCoarsened_{i}"][0, 0, 0] = float("nan"); st_fill[f"temperatureCoarsened_{i}"][0, 0, 0] = 0.0
        wet.append(m)
    a = slab_increments(st_nan, fo, cfg, DT); b = slab_increments(st_fill, fo, cfg, DT, wet); c = slab_increments(st_fill, fo, cfg, DT)
    for k in a:
        torch.testing.assert_close(a[k], b[k])
    assert any(not torch.allclose(a[k], c[k]) for k in a)  # without masks the filled cells change the answer
