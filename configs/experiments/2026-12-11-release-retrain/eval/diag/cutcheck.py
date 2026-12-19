"""Step across every restart cut against the ordinary year-to-year steps of the same run. usage: cutcheck.py EVALDIR hist|cpl [PIECES, default ab]"""
import sys, numpy as np
import xarray as xr
E=sys.argv[1]; sys.path.insert(0,E)
import suite_cpl as C
C.HALVES=sys.argv[3] if len(sys.argv)>3 else "ab"
if sys.argv[2]=="hist":
    R=[f"suite-{a}-rc3-m{m}" for a in ("co2held1950","histctl","co2step473","co2rev") for m in range(1,7)]+[f"suite-co2held1950-{a}-rc3-m{m}" for a in ("n0","n05") for m in range(1,4)]
else:
    R=[f"suite-{a}140-rc3-m{m}" for a in ("ctl","x2p2","x4","pct1","lin") for m in (11,12,13,14)]
Z={}
for r in R:
    x=C.load_split(f"{E}/runs/{r}")
    if x is None: print("NOT DONE",r); continue
    n=[]
    for s in C.pieces(f"{E}/runs/{r}"):
        with xr.open_dataset(f"{s}/atmosphere/annual_diagnostics.nc") as d: n.append(d.sizes["year"])
    cuts=np.cumsum(n)[:-1]
    for c,k in enumerate(cuts):
        row=[]
        for v in ("t2m","sst","ntoa","ohc"):
            y=x[v]; assert np.isfinite(y).all(),(r,v)
            s=np.diff(y); i=k-1
            j=np.setdiff1d(np.arange(max(i-12,1),min(i+13,len(s))),cuts-1)
            row.append((s[i]-np.median(s[j]))/s[j].std(ddof=1))
        Z.setdefault(c,[]).append(row)
        print(f"{r:32s} {x['year'][0]}-{x['year'][-1]} cut after {x['year'][k-1]}  "+" ".join(f"{z:+5.1f}" for z in row)+f"  T2m {x['t2m'][1:6].mean():.2f} -> {x['t2m'][-5:].mean():.2f}")
for c,z in Z.items():
    z=np.array(z); print(f"cut {c+1}: columns t2m sst ntoa ohc; mean z",z.mean(0).round(2),"s.d.",z.std(0,ddof=1).round(2),"max |z|",abs(z).max(0).round(1),"n",len(z))
