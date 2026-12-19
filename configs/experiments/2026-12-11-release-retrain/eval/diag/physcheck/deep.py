"""Depth split of the rc3 preindustrial heat gain; same reduction as eval/diag/pi_compare.py, layer by layer."""
import numpy as np, netCDF4 as nc, json, sys
from concurrent.futures import ProcessPoolExecutor
N="/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval"
E_=np.array([0,20,30,40,50,80,110,140,170,230,410,530,1020,1080,1720,1980,2820,3380,4620,6380.]); DZ=np.diff(E_); RC,AE=1026*3996.,5.101e14
frac=lambda a,b: np.clip(np.minimum(E_[1:],b)-np.maximum(E_[:-1],a),0,None)/DZ
B={"0-700":frac(0,700),"700-2000":frac(700,2000),">2000":frac(2000,1e5),"full":np.ones(19)}
def lev(j):
    m,src,k=j
    with nc.Dataset(f"{N}/runs/pi-rc3-m{m}/atmosphere/monthly_mean_{src}.nc") as a:
        t=nc.num2date(a["valid_time"][0,:],a["valid_time"].units,a["valid_time"].calendar); c=np.asarray(a["counts"][0,:],float)
    mo=np.array([x.month for x in t]); i0=int(np.where((mo==1)&(c>=.9*c.max()))[0][0]); n=(len(mo)-i0)//12*12
    if c[i0+n-1]<.9*c.max(): n-=12
    with nc.Dataset("/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc") as f:
        v=f["LANDFRAC"]; lf=np.ma.filled(v[0] if v.ndim==3 else v[:],0).astype(float)
    with nc.Dataset(f"{N}/runs/pi-rc3-m{m}/ocean/monthly_mean_{src}.nc") as o:
        lat=np.asarray(o["lat"][:],float); w=np.cos(np.deg2rad(lat))[:,None]*np.ones(360); cell=w/w.sum()*AE*(1-lf)
        x=np.ma.filled(o[f"temperatureCoarsened_{k}"][0,i0:i0+n].astype(np.float32),np.nan)
    return np.nansum(x*cell,(1,2),dtype=float).reshape(-1,12).mean(1)*DZ[k]*RC/AE
if __name__=="__main__":
    S=[(m,"predictions") for m in range(1,7)]+[(5,"target")]; J=[(m,s,k) for m,s in S for k in range(19)]
    with ProcessPoolExecutor(24) as ex: R=list(ex.map(lev,J))
    out={}
    for i,(m,s) in enumerate(S):
        h=np.array(R[19*i:19*i+19])[:,2:]
        o={b:float(np.polyfit(np.arange(h.shape[1]),(h*q[:,None]).sum(0),1)[0]/(365*86400)) for b,q in B.items()}; o["years"]=h.shape[1]
        out[f"m{m}.{s}"]=o; print(m,s,{a:round(b,3) for a,b in o.items()})
    json.dump(out,open("deep.json","w"),indent=1)
