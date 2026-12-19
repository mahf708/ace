"""Step across the a|b cut against the ordinary year-to-year steps of the same run. usage: cutcheck.py EVALDIR hist|cpl"""
import sys, numpy as np
E=sys.argv[1]; sys.path.insert(0,E)
import suite_cpl as C
C.HALVES="ab"
if sys.argv[2]=="hist":
    R=[f"suite-{a}-rc3-m{m}" for a in ("co2held1950","histctl","co2step473","co2rev") for m in range(1,7)]+[f"suite-co2held1950-{a}-rc3-m{m}" for a in ("n0","n05") for m in range(1,4)]
else:
    R=[f"suite-{a}140-rc3-m{m}" for a in ("ctl","x2p2","x4","pct1","lin") for m in (11,12,13,14)]
zs=[]
for r in R:
    x=C.load_split(f"{E}/runs/{r}")
    if x is None: print("NOT DONE",r); continue
    import xarray as xr
    with xr.open_dataset(f"{E}/runs/{r}/segment_a/atmosphere/annual_diagnostics.nc") as d: k=d.sizes["year"]
    row=[]
    for v in ("t2m","sst","ntoa","ohc"):
        y=x[v]; assert np.isfinite(y).all(),(r,v)
        s=np.diff(y); i=k-1
        ref=np.r_[s[max(i-12,1):i],s[i+1:i+13]]
        z=(s[i]-np.median(ref))/ref.std(ddof=1); row.append(z)
    zs.append(row)
    print(f"{r:32s} {x['year'][0]}-{x['year'][-1]} cut after {x['year'][k-1]}  "+" ".join(f"{z:+5.1f}" for z in row)+f"  T2m {x['t2m'][1:6].mean():.2f} -> {x['t2m'][-5:].mean():.2f}")
zs=np.array(zs); print("columns t2m sst ntoa ohc; mean z",zs.mean(0).round(2),"s.d.",zs.std(0,ddof=1).round(2),"max |z|",abs(zs).max(0).round(1),"n",len(zs))
