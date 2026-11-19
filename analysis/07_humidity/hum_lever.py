import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('humidity')
import pandas as pd, numpy as np, os
E=pd.read_pickle(f'{RES}/electricity/E.pkl')
print(sorted(E.scenario.unique()))
ef=pd.read_csv(f'{RES}/emissions/ef_country.csv')
eq=pd.read_csv(f'{RES}/equipment/equipment.csv'); eq=eq[~eq.spin_up].rename(columns={'ssp':'SSP'})
SC={'Pledge':('S2','A2','P0'),'Pledge+':('S3','A3','P1'),'Maximum Feasible':('TC','A3','P2')}
out=[]
for S in ['SSP1','SSP2','SSP3','SSP5']:
  e=E[E.SSP==S]
  for n,(s,a,p) in SC.items():
    for env in [s,s+'U']:
      d=e[(e.scenario==env)&(e.level==a)&(e.P==p)].groupby(['iso3','year','gcm']).E_Qcooling.sum().groupby(['iso3','year']).mean().reset_index()
      w=d.pivot(index='iso3',columns='year',values='E_Qcooling'); w[2022]=w[2020]+0.4*(w[2025]-w[2020])
      dr=eq[(eq.SSP==S)&(eq.level==a)].pivot_table(index='iso3',columns='year',values='ghg_ref_tco2e')/1e6
      e22=ef[(ef.case=='NDC')&(ef.year==2022)].set_index('iso3').ef_g_per_kwh
      for case in ['CurrentPolicies','NDC','NetZero']:
        e50=ef[(ef.case==case)&(ef.year==2050)].set_index('iso3').ef_g_per_kwh
        t22=(w[2022]*e22/1000).sum()+dr[2022].sum(); t50=(w[2050]*e50/1000).sum()+dr[2050].sum()
        out.append(dict(SSP=S,scen=n,env=env,ef=case,TWh2050=w[2050].sum(),tot2050=t50,tot2022=t22,phi=t50/t22))
R=pd.DataFrame(out); R.to_csv('hum_lever.csv',index=False)
x=R[R.ef=='NDC'].pivot_table(index=['SSP','scen'],columns='env',values=['TWh2050','tot2050','phi'],aggfunc='first')
print(x.round(2).to_string())
