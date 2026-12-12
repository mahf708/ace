"""Compare restart (final state) and annual/monthly outputs of two runs: per-variable max|diff| and diff relative to field std."""
import sys, numpy as np, xarray as xr
a, b = sys.argv[1], sys.argv[2]
for comp in ("atmosphere", "ocean"):
    for f in ("restart.nc", "monthly_mean_predictions.nc"):
        try:
            x = xr.open_dataset(f"{a}/{comp}/{f}"); y = xr.open_dataset(f"{b}/{comp}/{f}")
        except FileNotFoundError:
            continue
        rows = []
        for v in x.data_vars:
            if v not in y or x[v].dtype.kind != "f": continue
            d = (x[v] - y[v]).values; s = float(np.nanstd(x[v].values)) or 1.0
            rows.append((float(np.nanmax(np.abs(d))) / s, v, float(np.nanmax(np.abs(d))), bool(np.array_equal(x[v].values, y[v].values, equal_nan=True))))
        rows.sort(reverse=True)
        n_eq = sum(r[3] for r in rows)
        print(f"{comp}/{f}: {len(rows)} vars, bitwise equal {n_eq}; largest max|diff|/std:")
        for r in rows[:4]: print(f"   {r[1]:28s} max|diff| {r[2]:.3e}  /std {r[0]:.3e}")
