"""Coupled CO2 runs, first 35 years: global T2m, shortwave, longwave and net TOA anomalies, rc3 against E3SM (EXPLORATORY)."""
import os, sys, numpy as np, xarray as xr
E="/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval"
sys.path.insert(0,E)
import suite_cpl as S
V={"t2m":("Tat2m",1),"sw":("FSUTOA",-1),"lw":("FLUT",-1),"toa":("net_energy_flux_toa_into_atmosphere",1)}
def g(run):
    r=f"{E}/runs/{run}"; r=f"{r}/segment_a" if os.path.isdir(f"{r}/segment_a") else r
    with xr.open_dataset(f"{r}/atmosphere/annual_diagnostics.nc") as d:
        d=d.sel(source="prediction") if "source" in d.dims else d
        return {k:s*d[v].isel(sample=0).values.astype(float)[:35] for k,(v,s) in V.items()}
def ref(d,y0):
    f=lambda v:S.glb(d,v,y0,y0+34)
    return {"t2m":f("TREFHT"),"sw":f("FSNTOA"),"lw":-f("FLUT")}
W=((0,1),(1,5),(5,10),(10,20),(20,35))
def show(n,a):
    a["toa"]=a["sw"]+a["lw"]
    print(f"{n:10s}"," | ".join(f"y{i+1}-{j}: T {a['t2m'][i:j].mean():+.2f} SW {a['sw'][i:j].mean():+.2f} LW {a['lw'][i:j].mean():+.2f} N {a['toa'][i:j].mean():+.2f}" for i,j in W))
pi=ref(S.PI,101)
for n,d in (("E3SM x4","x4-atm"),("E3SM 1%","1pct-atm")):
    x=ref(f"{S.REF}/{d}/{S.SUB}",1); show(n,{k:S.detr(x[k],pi[k]) for k in x})
C={m:g(S.CTL70[m]) for m in (5,6,7,8)}
for e,ms in (("x4",(5,6,7,8)),("x2",(5,6,7,8)),("x1p65",(5,6)),("pct1",(5,6,7,8))):
    R=[g(f"suite-{e}-rc3-m{m}") for m in ms]
    show("rc3 "+e,{k:np.mean([S.detr(r[k],C[m][k]) for r,m in zip(R,ms)],0) for k in ("t2m","sw","lw")})
