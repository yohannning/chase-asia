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
  dr=eq[eq.level==a].groupby('year').ghg_ref_tco2e.sum()/1e6
  for env in [s,s+'U']:
    for V,hl in [('E_Qcooling','hum'),('E_QcoolingwoHum','nohum')]:
      d=E[(E.scenario==env)&(E.level==a)&(E.P==p)].groupby(['iso3','year','gcm'])[V].sum().groupby(['iso3','year']).mean().rename('E').reset_index()
      for case in ['CurrentPolicies','NDC','NetZero']:
        f=ef[ef.case==case][['iso3','year','ef_g_per_kwh']]
        x=d.merge(f,on=['iso3','year']); x['ind']=x.E*x.ef_g_per_kwh/1000
        g=x.groupby('year').agg(TWh=('E','sum'),ind=('ind','sum')).reset_index()
        g['dir']=g.year.map(dr); g['tot']=g.ind+g['dir']; g['scen']=n; g['env']='with' if env==s else 'without'; g['load']=hl; g['ef']=case; out.append(g)
R=pd.concat(out); R.to_csv(f'{RES}/humidity/hum_ts2.csv',index=False)
r=R[(R.ef=='NDC')&R.year.isin([2050,2100])].pivot_table(index=['scen','year'],columns=['load','env'],values='TWh')
print(r.round(0).to_string())
