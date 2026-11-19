import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('humidity')
import pandas as pd, numpy as np, os
E=pd.read_pickle(f'{RES}/electricity/E.pkl'); E=E[E.SSP=='SSP2']
ef=pd.read_csv(f'{RES}/emissions/ef_country.csv')
eq=pd.read_csv(f'{RES}/equipment/equipment.csv'); eq=eq[(~eq.spin_up)&(eq.ssp=='SSP2')]
SC={'Current Policies':('S1','A1','P0'),'Pledge':('S2','A2','P0'),'Pledge+':('S3','A3','P1'),'Maximum Feasible':('TC','A3','P2')}
out=[]
for n,(s,a,p) in SC.items():
  for env in [s,s+'U']:
    d=E[(E.scenario==env)&(E.level==a)&(E.P==p)].groupby(['iso3','year','gcm']).E_Qcooling.sum().groupby(['iso3','year']).mean().reset_index()
    dr=eq[eq.level==a].groupby('year').ghg_ref_tco2e.sum()/1e6
    for case in ['CurrentPolicies','NDC','NetZero']:
      f=ef[ef.case==case][['iso3','year','ef_g_per_kwh']]
      x=d.merge(f,on=['iso3','year']); x['ind']=x.E_Qcooling*x.ef_g_per_kwh/1000
      g=x.groupby('year').agg(TWh=('E_Qcooling','sum'),ind=('ind','sum')).reset_index()
      g['dir']=g.year.map(dr); g['tot']=g.ind+g['dir']; g['scen']=n; g['env']='with' if env==s else 'without'; g['ef']=case; out.append(g)
R=pd.concat(out); R.to_csv('hum_ts.csv',index=False)
r=R[R.ef=='NDC'].pivot_table(index=['scen','year'],columns='env',values=['TWh','tot'])
r['dTWh%']=100*(r[('TWh','without')]/r[('TWh','with')]-1); r['dtot%']=100*(r[('tot','without')]/r[('tot','with')]-1)
print(r.loc[(slice(None),[2020,2030,2040,2050,2060,2070,2080,2090,2100]),:].round(1).to_string())
