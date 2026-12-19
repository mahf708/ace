"""Is the uniform freshwater heat term (IEFLX) inside archived SHFLX? Land-only, ice-free cells: atmosphere-side net surface flux should be ~ground uptake minus IEFLX."""
import numpy as np, netCDF4 as nc, json
from concurrent.futures import ProcessPoolExecutor
B="/global/cfs/cdirs/e3smdata/simulations/v3.XLE/v3.LR.historical_0101/archive/atm/hist/v3.LR.historical_0101.eam.h0.%04d-%02d.nc"
DM=np.array([31,28,31,30,31,30,31,31,30,31,30,31]); LF=3.337e5
def rd(ym):
    with nc.Dataset(B%ym) as d:
        g=lambda k: np.asarray(d[k][0],float).ravel()
        a=np.asarray(d["area"][:],float).ravel(); a=a/a.sum()
        snow=(g("PRECSC")+g("PRECSL"))*1e3*LF
        net=g("FSNS")-g("FLNS")-g("SHFLX")-g("LHFLX"); toa=g("FSNT")-g("FLNT")
        lat=np.asarray(d["lat"][:]).ravel(); lon=np.asarray(d["lon"][:]).ravel(); l,o,i=g("LANDFRAC"),g("OCNFRAC"),g("ICEFRAC")
        gr=(lat>59)&(lat<84)&(lon>286)&(lon<350)
        M={"land_noice":(l>.999)&(lat>-60)&~gr,"land_tropics":(l>.999)&(abs(lat)<25),"land_all":l,"ocean+ice":o+i,"globe":np.ones_like(a)}
        return {k:[(a*m).sum()]+[(a*m*x).sum() for x in (net,net-snow,toa,g("SHFLX"),snow)] for k,m in M.items()}
if __name__=="__main__":
    yr=range(1985,2015); J=[(y,m) for y in yr for m in range(1,13)]
    with ProcessPoolExecutor(64) as ex: R=list(ex.map(rd,J,chunksize=2))
    w=np.array([DM[m-1] for y,m in J],float); w/=w.sum(); out={}
    for k in R[0]:
        x=np.array([r[k] for r in R]); v=(x*w[:,None]).sum(0)
        out[k]=dict(area=v[0],**{n:v[j+1]/v[0] for j,n in enumerate(("net","net_minus_snow_fusion","toa","shflx","snow"))})
        ann=np.array([(x[i*12:i*12+12]*DM[:,None]/365).sum(0) for i in range(len(yr))]); out[k]["sd_annual_net_minus_snow"]=float((ann[:,2]/ann[:,0]).std(ddof=1))
        print(k,{a:round(b,3) for a,b in out[k].items()})
    json.dump(out,open("ieflx.json","w"),indent=1)
