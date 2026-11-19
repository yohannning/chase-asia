import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, GRID_TAG, work
work('aggregate')
# Country means of the load decomposition (*_dec grid files in out_root), written to
# <results_root>/aggregate.
# usage (repo root): python analysis/01_aggregate/aggregate_dec.py ssp126,ssp245,ssp370,ssp585 "<results_root>/aggregate/country_dec.csv" "*c12g_housing_type_<GRID_TAG>.nc"
# Resumable: skips completed rows.
import numpy as np, xarray as xr, pandas as pd, glob, os, sys, time
R=OUT; I=INPUTS
M=np.load(f"{I}/mask.npz"); mask=M["mask"]; codes=list(M["codes"])
P=np.load(f"{I}/pop_weight.npz"); pop=P["pop"]; pyr=P["year"]
VARS=["Qcooling","Q_HSI","Q_xSI","Q_HxI","Q_HSx","Q_xxI","Q_xSx","Q_Hxx","Q_xxx"]
ssps=sys.argv[1].split(","); out=sys.argv[2]; pat=sys.argv[3] if len(sys.argv)>3 else f"*c12g_housing_type_{GRID_TAG}.nc"
done=set()
if os.path.exists(out):
    o=pd.read_csv(out); done=set(zip(o.scenario,o.ssp,o.gcm,o.setpoint))
for ssp in ssps:
  for f in sorted(glob.glob(f"{R}/*/{ssp}/{pat}")):
    sc,_,gcm,sp=os.path.basename(f).split("_")[:4]
    if (sc,ssp,gcm,sp) in done: continue
    t=time.time()
    ds=xr.open_dataset(f,decode_times=False)
    ann=ds[VARS].groupby("year").sum("month_index",min_count=1).load()
    rows=[]
    for y in ann.year.values:
        w=np.array([np.interp(y,pyr,pop[:,i,j]) for i,j in [(0,0)]])  # placeholder
    # vectorised pop interpolation
    yrs=ann.year.values
    W=np.stack([ (pop[np.searchsorted(pyr,y,side='right')-1] if y>=pyr[-1] else
                  pop[np.searchsorted(pyr,y,side='right')-1]+(pop[np.searchsorted(pyr,y,side='right')]-pop[np.searchsorted(pyr,y,side='right')-1])*(y-pyr[np.searchsorted(pyr,y,side='right')-1])/(pyr[np.searchsorted(pyr,y,side='right')]-pyr[np.searchsorted(pyr,y,side='right')-1])) for y in yrs])
    for ci,c in enumerate(codes):
        sel=mask==ci+1
        if not sel.any(): continue
        for k,y in enumerate(yrs):
            w=W[k][sel]; rec={"scenario":sc,"ssp":ssp,"gcm":gcm,"setpoint":sp,"iso3":c,"year":int(y)}
            for v in VARS:
                x=ann[v].values[k][sel]; ok=np.isfinite(x)&(w>0)
                rec[v]=float((x[ok]*w[ok]).sum()/w[ok].sum()) if ok.any() else np.nan
            rec["pop"]=float(w.sum()); rows.append(rec)
    pd.DataFrame(rows).to_csv(out,mode="a",header=not os.path.exists(out),index=False)
    # ensemble-map material: Baseline maps for 2020/2050/2100
    print(sc,ssp,gcm,sp,round(time.time()-t,1),flush=True)
