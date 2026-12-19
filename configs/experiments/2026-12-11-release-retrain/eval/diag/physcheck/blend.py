"""1979-2014 global trend, 2 m air temperature against an observation-style blend (2 m air temperature over land and where the model has sea ice in any year, SST elsewhere; annual anomalies, fixed mask from 0101)."""
import sys,json,numpy as np,netCDF4 as nc
sys.path.insert(0,"/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/diag/manuscript")
import ens25 as E
C=E.CACHE
with nc.Dataset("/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc") as f:
    v=f["LANDFRAC"]; lf=np.ma.filled(v[0] if v.ndim==3 else v[:],0).astype(float)
t=np.load(f"{C}/le-rc3-m1.target.npz"); lat=t["lat"]; Y=t["year"]; s=(Y>=1979)&(Y<=2014)
w=np.cos(np.deg2rad(lat))[:,None]*np.ones(360)
ice=(np.nan_to_num(t["ann_ice"][s])>.01).any(0)
def tr(T,S,w,lf,ice):
    T,S=T.astype(float),S.astype(float); ok=np.isfinite(S).all(0); A=T-T.mean(0); B=np.where(ok&~ice,S-np.nanmean(S,0),A)
    b=lf*A+(1-lf)*B; x=np.arange(len(T)); g=lambda q: 10*np.polyfit(x,(q*w).sum((1,2))/w.sum(),1)[0]
    return g(A),g(b)
r={"rc3":[],"0101":[tr(t["ann_t2m"][s],t["ann_sst"][s],w,lf,ice)]}
for m in range(1,26):
    d=np.load(f"{C}/le-rc3-m{m}.npz"); assert (d["year"]==Y).all(); r["rc3"].append(tr(d["ann_t2m"][s],d["ann_sst"][s],w,lf,ice))
X=np.load(E.LE_EXTRA); print({k:X[k].shape for k in X.files}, X["years"][[0,-1]])
ys=X["years"]; q=(ys>=1979)&(ys<=2014); n=X["t2m_ann2"].shape[-2:]; f=180//n[0]
co=lambda z: (z*w).reshape(n[0],f,n[1],f).sum((1,3))/w.reshape(n[0],f,n[1],f).sum((1,3))
lf2,ic2,w2=co(lf),co(ice.astype(float))>.5,w.reshape(n[0],f,n[1],f).sum((1,3))
if q.sum()==36: r["LE"]=[tr(X["t2m_ann2"][i][q],X["sst_ann2"][i][q],w2,lf2,ic2) for i in range(len(X["members"]))]
out={k:dict(n=len(v),t2m=float(np.mean([a for a,_ in v])),blend=float(np.mean([b for _,b in v])),blend_sd=float(np.std([b for _,b in v],ddof=1)) if len(v)>1 else None) for k,v in r.items()}
print(json.dumps(out,indent=1)); json.dump(out,open("blend.json","w"),indent=1)
