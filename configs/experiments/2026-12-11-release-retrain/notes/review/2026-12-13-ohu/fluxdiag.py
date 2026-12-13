import xarray as xr, glob, numpy as np
print(list(xr.open_dataset('ens-rc3-1990-m1/atmosphere/annual_diagnostics.nc').data_vars)[:60])
for sysn in ['rc3','a3e6-orc3','a3e6-o1e50']:
  for st in ['1950','1990','2040','0201']:
    R=[]
    for p in sorted(glob.glob(f'ens-{sysn}-{st}-m*')):
        d=xr.open_dataset(p+'/atmosphere/annual_diagnostics.nc').isel(sample=0)
        n=len(d.year); y=slice(0,min(n,40))
        dT=(d.TS.sel(source='prediction')-d.TS.sel(source='target')).values
        dN=(d.net_energy_flux_toa_into_atmosphere.sel(source='prediction')-d.net_energy_flux_toa_into_atmosphere.sel(source='target')).values
        dO=(d.FLUT.sel(source='prediction')-d.FLUT.sel(source='target')).values
        dS=(d.FSUTOA.sel(source='prediction')-d.FSUTOA.sel(source='target')).values
        R.append([np.nanmean(dT[:10]),np.nanmean(dT[-10:]),np.nanmean(dN),np.nanmean(dO),np.nanmean(dS)])
    R=np.array(R).mean(0)
    print(f"{sysn:11s} {st} dTS y1-10 {R[0]:+.2f} last10 {R[1]:+.2f} | dN_toa {R[2]:+.2f} dOLR {R[3]:+.2f} dFSUTOA {R[4]:+.2f}")
