"""Daily extremes 1985-2009: SamudrACE runs vs the E3SM v3 large ensemble (25 members), with the seven E3SM members that have 6-hourly output (same sampling and grid as the emulator) as a check of sampling and regridding."""
import glob, json, os, numpy as np
RUNS = os.environ.get("EXT_RUNS", "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/ref/extremes/new"); B="/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/ref/extremes/ens-extremes"; O=os.environ.get("EXT_OUT", "/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/eval/ref/extremes/new")+"/score25"; os.makedirs(O,exist_ok=True)
G={g:{os.path.basename(f)[len(p):-4]:f for f in sorted(glob.glob(f"{RUNS if g=='S' else B}/red25/{p}*.npz")) if not f.endswith(".tmp.npz")} for g,p in (("LE","leg_"),("E7","e3sm_"),("S","run_"))}
def hp(h,q):
    c=np.cumsum(h)/h.sum(); i=np.searchsorted(c,q); return 10**((i-1+(q-c[i-1])/(c[i]-c[i-1]))/50-2)
def one(f):
    d=np.load(f); lf,lat=d["lf"],d["lat"]; cw=np.cos(np.deg2rad(lat))[:,None]*np.ones((180,360)); L=(lf>.5)&(abs(lat)[:,None]<60); T=(lf<.01)&(abs(lat)[:,None]<20)
    W=lambda k:d[k].mean(0) if d[k].ndim==3 else d[k]; M=lambda k,m:float(np.nansum(W(k)*cw*m)/np.nansum(cw*m*np.isfinite(W(k))))
    return {"Mean rain, land":M("prmean",L),"Wet days, land":M("wet",L),"Day-to-day temperature s.d., land, DJF":M("sd_day_DJF",L),"Day-to-day temperature s.d., land, JJA":M("sd_day_JJA",L),
     "Wettest day of the year, land":M("Rx1",L),"Wettest day of the year, tropical ocean":M("Rx1",T),"99.99th percentile of daily rain, land":hp(d["h_land"],.9999),"99.99th percentile of daily rain, tropical ocean":hp(d["h_tocn"],.9999),
     "Heat-wave days, land":M("HWdays",L),"Heat-wave length, land":M("HWlen",L),"Year-to-year temperature s.d., land, DJF":M("sd_ia_DJF",L),"Year-to-year temperature s.d., land, JJA":M("sd_ia_JJA",L),
     "Year-to-year temperature s.d., tropical ocean, DJF":M("sd_ia_DJF",T),"Year-to-year temperature s.d., tropical ocean, JJA":M("sd_ia_JJA",T),"TXx land":M("TXx",L),"TNn land":M("TNn",L)}
R={g:[one(f) for f in G[g].values()] for g in G}; n={g:len(R[g]) for g in R}; K=list(R["LE"][0]); V={g:{k:np.array([r[k] for r in R[g]]) for k in K} for g in R}
L=[f"1985-2009; LE n={n['LE']}, E3SM 6-hourly members n={n['E7']}, SamudrACE n={n['S']}","quantity | LE mean [min, max] | 7 members | SamudrACE mean [min, max] | SamudrACE/LE | SamudrACE/7 | 7/LE | runs inside LE range"]
f=lambda x:f"{x.mean():.3f} [{x.min():.3f}, {x.max():.3f}]"
for k in K:
    a,b,c=V["LE"][k],V["E7"][k],V["S"][k]; L.append(f"{k} | {f(a)} | {f(b)} | {f(c)} | {c.mean()/a.mean():.3f} ({c.mean()-a.mean():+.3f}) | {c.mean()/b.mean():.3f} ({c.mean()-b.mean():+.3f}) | {b.mean()/a.mean():.3f} | {((c>=a.min())&(c<=a.max())).sum()}/{n['S']}")
open(f"{O}/summary.txt","w").write("\n".join(L)+"\n"); json.dump({g:{k:v.tolist() for k,v in V[g].items()} for g in V},open(f"{O}/score.json","w"),indent=1); print("\n".join(L))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False}); fig,ax=plt.subplots(figsize=(11,6.6)); CE,CS="#7f7f7f","#0b7285"; y=0; T=[]; N=[]
SIX=("Day-to-day temperature s.d., land, DJF","Day-to-day temperature s.d., land, JJA","Heat-wave days, land","Heat-wave length, land")   # need 6-hourly sampling: compared with the 7 members that have it
OR=["Mean rain, land","Wet days, land",SIX[0],SIX[1],None,*K[4:8],None,SIX[2],SIX[3],None,*K[10:14]]; seen=set()
for k in OR:
    if k is None: y-=.6; continue
    g="E7" if k in SIX else "LE"; a,c=V[g][k],V["S"][k]; m=a.mean()
    for x,o,col,fc,lab in ((a,.15,CE,"none" if g=="E7" else CE,f"E3SM, {n[g]} members"+(" (6-hourly output)" if g=="E7" else "")),(c,-.15,CS,CS,f"SamudrACE, {n['S']} runs")):
        ax.barh(y+o,100*x.mean()/m,height=.28,color=col,alpha=.28); ax.scatter(100*x/m,[y+o]*len(x),s=14,edgecolor=col,facecolor=fc,lw=.9,zorder=3,label=None if lab in seen else lab); seen.add(lab)
    ax.text(136,y,f"{100*c.mean()/m:.0f}%",va="center",ha="right",color=CS); T.append(y); N.append(k); y-=1
ax.set_yticks(T,N); ax.axvline(100,color="k",lw=.8); ax.set_xlim(0,137); ax.set_xticks(range(0,126,25)); ax.grid(axis="x",alpha=.25); ax.set_xlabel("Percent of the E3SM mean (bars: ensemble means; dots: single members; right: SamudrACE mean)")
ax.legend(loc="upper center",bbox_to_anchor=(.45,1.08),ncol=3,frameon=False); fig.tight_layout(); fig.savefig(f"{O}/extremes_members25.png",dpi=170)
