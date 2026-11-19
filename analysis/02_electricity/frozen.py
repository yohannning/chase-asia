import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('electricity')
Path('out').mkdir(exist_ok=True)
import pandas as pd, numpy as np
E=pd.read_pickle('E.pkl'); eq=pd.read_pickle('eq.pkl')
# Frozen equipment: stock COP and per-capacity refrigerant emission held at country 2020 values (A1=A0 in 2020)
c20=eq[(eq.year==2020)&(eq.level=='A1')].set_index(['iso3','SSP'])
b=E[(E.scenario=='Baseline')&(E.P=='P0')&(E.level=='A1')].copy()
b['cop20']=[c20.loc[(i,s),'cop_stock'] for i,s in zip(b.iso3,b.SSP)]
b['E_frz']=b.E_Qcooling*b.cop_stock/b.cop20
f=b.groupby(['SSP','year','gcm']).E_frz.sum().groupby(['SSP','year']).agg(['mean','min','max']).reset_index()
f.to_csv('out/t3c_reference_frozen_asia.csv',index=False)
print(f[f.year.isin([2020,2030,2050,2100])].pivot(index='SSP',columns='year',values='mean').round(0))
# refrigerant frozen: ghg per kW capacity fixed at 2020
x=eq[eq.level=='A1'].copy(); k=(c20.ghg_ref_tco2e/c20.capacity_kw)
x['ghg_frz']=[k.loc[(i,s)]*cap for i,s,cap in zip(x.iso3,x.SSP,x.capacity_kw)]
r=x.groupby(['SSP','year']).ghg_frz.sum()/1e6; r.to_csv('out/t3d_reference_frozen_refrigerant.csv')
print(r.unstack('year')[[2020,2030,2050,2100]].round(0))
print('cum 2020-2100 Gt', (x[x.year<=2100].groupby('SSP').ghg_frz.sum()/1e9).round(2).to_dict())
# update integrated
I=pd.read_csv('out/t3_integrated_asia.csv'); I=I[I.scen!='Reference (frozen envelope)']
I=pd.concat([I,f[['SSP','year','mean']].rename(columns={'mean':'E_Qcooling'}).assign(scen='Frozen')]); I.to_csv('out/t3_integrated_asia.csv',index=False)
print(I[I.year.isin([2030,2050,2100])].pivot_table(index='scen',columns=['year','SSP'],values='E_Qcooling').round(0).to_string())
# country 2050 frozen
cf=b[(b.SSP=='SSP2')&b.year.isin([2050,2100])].groupby(['iso3','year','gcm']).E_frz.sum().groupby(['iso3','year']).mean()
ic=pd.read_csv('out/t3b_integrated_country_SSP2.csv').set_index(['iso3','year']); ic['Reference (frozen envelope)']=cf.reindex(ic.index); ic=ic.rename(columns={'Reference (frozen envelope)':'Frozen'}); ic.to_csv('out/t3b_integrated_country_SSP2.csv')
print(ic.xs(2050,level='year')['Frozen'].round(0).sort_values(ascending=False).head(8))
