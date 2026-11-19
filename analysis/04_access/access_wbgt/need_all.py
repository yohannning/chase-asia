import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('access_wbgt')
import numpy as np, xarray as xr, pandas as pd, os, glob, sys
I=str(PATHS['climate_root']); OUT='need_all.csv'
m=np.load(f'{INPUTS}/mask.npz',allow_pickle=True); p=np.load(f'{INPUTS}/pop_weight.npz')
lat,lon,mask,codes=m['lat'],m['lon'],m['mask'],m['codes']; pyr=list(p['year'])
done=set()
if os.path.exists(OUT): done=set(zip(*[pd.read_csv(OUT)[k] for k in ['gcm','ssp']]))
for f in sorted(glob.glob(f'{I}/*/ssp*/sWBGTmax_ge33_annual_days/*2015_2100.nc')):
    b=os.path.basename(f).split('_'); g,s=b[0],b[3]
    if s not in ('ssp126','ssp245','ssp370','ssp585') or (g,s) in done: continue
    d=xr.open_dataset(f,decode_times=False).swbgtmax_ge33_days.sel(lat=lat,lon=lon,method='nearest').load().values
    yrs=np.arange(2015,2101); rows=[]
    for yr in range(2020,2101,5):
        sl=(yrs>=yr-2)&(yrs<=yr+2); w=np.nan_to_num(d[sl].mean(0))
        k=np.searchsorted(pyr,yr,side='right')-1; k2=min(k+1,len(pyr)-1)
        pop=p['pop'][k] if k==k2 else p['pop'][k]+(p['pop'][k2]-p['pop'][k])*(yr-pyr[k])/(pyr[k2]-pyr[k])
        for i,c in enumerate(codes):
            sel=mask==i+1; P=np.nansum(pop[sel])
            if P<=0: continue
            r={'gcm':g,'ssp':s,'iso3':c,'year':yr}
            for D in [1,10,20,30,60]: r[f'n{D}']=np.nansum(pop[sel]*(w[sel]>=D))/P
            rows.append(r)
    pd.DataFrame(rows).to_csv(OUT,mode='a',header=not os.path.exists(OUT),index=False); print(g,s,flush=True)
