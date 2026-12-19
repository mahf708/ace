"""0101, 1979-2014: ocean+ice share of the net surface flux (with snow fusion), per unit Earth area. Native ne30pg2 cells vs the same monthly fields on the emulator grid.
A native, flux x native ocean+ice fraction. B remapped product (flux x fraction). C remapped flux x remapped fraction. D remapped flux x (1 - landfrac5d.1990), the emulator's partition."""
import numpy as np, netCDF4 as nc, json
from scipy.sparse import csr_matrix
from concurrent.futures import ProcessPoolExecutor
B="/global/cfs/cdirs/e3smdata/simulations/v3.XLE/v3.LR.historical_0101/archive/atm/hist/v3.LR.historical_0101.eam.h0.%04d-%02d.nc"
G="/pscratch/sd/m/mahf708/e3sm-members/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.h0.%04d-%02d.nc"
DM=np.array([31,28,31,30,31,30,31,31,30,31,30,31]); LF=3.337e5
with nc.Dataset("/global/cfs/cdirs/e3sm/inputdata/fme/map_ne30pg2_to_gaussian_180by360_shifted_trintbilin.nc") as d:
    A=csr_matrix((np.asarray(d["S"][:]),(np.asarray(d["row"][:])-1,np.asarray(d["col"][:])-1)),shape=(64800,21600)); lat=np.asarray(d["yc_b"][:],float)
w=np.cos(np.deg2rad(lat)); w/=w.sum()
with nc.Dataset("/pscratch/sd/m/mahf708/e3sm-hist-inputs/landfrac5d/landfrac5d.1990.nc") as f:
    v=f["LANDFRAC"]; of5=1-np.ma.filled(v[0] if v.ndim==3 else v[:],0).astype(float).ravel()
def rd(ym):
    with nc.Dataset(B%ym) as d:
        g=lambda k: np.asarray(d[k][0],float).ravel(); a=np.asarray(d["area"][:],float).ravel(); a=a/a.sum()
        F=g("FSNS")-g("FLNS")-g("SHFLX")-g("LHFLX")-(g("PRECSC")+g("PRECSL"))*1e3*LF; o=1-g("LANDFRAC"); T=g("TREFHT")
    with nc.Dataset(G%ym) as d: Tg=np.asarray(d["TREFHT"][0],float).ravel()
    R=A@F; r=A@o
    return [(a*F).sum(),(a*o*F).sum(),(w*R).sum(),(w*(A@(o*F))).sum(),(w*r*R).sum(),(w*of5*R).sum(),(a*o).sum(),(w*r).sum(),(w*of5).sum(),np.abs(A@T-Tg).max()]
if __name__=="__main__":
    J=[(y,m) for y in range(1979,2015) for m in range(1,13)]
    with ProcessPoolExecutor(64) as ex: x=np.array(list(ex.map(rd,J,chunksize=2)))
    W=DM[[m-1 for _,m in J]]/365/36; n="global_native A_native global_remap B_remap_product C_remap_flux_x_remap_frac D_emulator_partition ofrac_native ofrac_remap ofrac_5d".split()
    o={k:float((x[:,i]*W).sum()) for i,k in enumerate(n)}; o["max_TREFHT_difference_LE_vs_rerun"]=float(x[:,-1].max()); print(json.dumps(o,indent=1)); json.dump(o,open("remap.json","w"),indent=1)
