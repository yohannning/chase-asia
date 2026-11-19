import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('humidity')
import pandas as pd, numpy as np, os
E=pd.read_pickle(f'{RES}/electricity/E.pkl'); E=E[E.SSP=='SSP2']
ef=pd.read_csv(f'{RES}/emissions/ef_country.csv')
b=pd.read_csv('eq_base.csv'); b=b[~b.spin_up]; l=pd.read_csv('eq_a2lite.csv'); l=l[~l.spin_up]
cb=b.set_index(['iso3','year','level']).cop_stock; cl=l.set_index(['iso3','year','level']).cop_stock
db=b.groupby(['level','year']).ghg_ref_tco2e.sum()/1e6; dl=l.groupby(['level','year']).ghg_ref_tco2e.sum()/1e6
c22=b[(b.year==2022)&(b.level=='A1')].set_index('iso3').cop_stock
SC={'Current Policies':('S1','A1','P0'),'Pledge':('S2','A2','P0'),'Pledge+':('S3','A3','P1'),'Maximum Feasible':('TC','A3','P2')}
def derate(cop,iso,d):
    c0=c22.reindex(iso).values; return np.where(cop>c0, c0+(1-d)*(cop-c0), cop)
CASES={'Base':('b',0),'A2-lite':('l',0),'Field d=0.13':('b',0.13),'Field d=0.41':('b',0.41),'A2-lite + d=0.41':('l',0.41)}
rows=[]
for n,(s,a,p) in SC.items():
    d=E[(E.scenario==s)&(E.level==a)&(E.P==p)].groupby(['iso3','year','gcm']).E_Qcooling.sum().groupby(['iso3','year']).mean().reset_index()
    idx=pd.MultiIndex.from_arrays([d.iso3,d.year,[a]*len(d)])
    copb=cb.reindex(idx).values
    for cn,(src,dd) in CASES.items():
        cop=(cl if src=='l' else cb).reindex(idx).values
        cop=derate(cop,d.iso3,dd); copb_d=copb  # E built with base cop
        x=d.assign(TWh=d.E_Qcooling*copb_d/cop)
        dr=(dl if src=='l' else db)[a]
        w=x.pivot(index='iso3',columns='year',values='TWh'); w[2022]=w[2020]+0.4*(w[2025]-w[2020])
        for case in ['CurrentPolicies','NDC','NetZero']:
            e=ef[ef.case==case].pivot(index='iso3',columns='year',values='ef_g_per_kwh')
            e22=ef[(ef.case=='NDC')&(ef.year==2022)].set_index('iso3').ef_g_per_kwh
            for y in [2050,2100]:
                ind=(w[y]*e[y].reindex(w.index)/1000).sum(); t=ind+dr[y]
                t22=(w[2022]*e22.reindex(w.index)/1000).sum()+dr[2022]
                rows.append(dict(scen=n,case=cn,ef=case,year=y,TWh=w[y].sum(),tot=t,phi=t/t22))
R=pd.DataFrame(rows); R.to_csv(f'{RES}/humidity/cop_sensitivity.csv',index=False)
o=['Base','A2-lite','Field d=0.13','Field d=0.41','A2-lite + d=0.41']
for y in [2050,2100]:
    r=R[(R.ef=='NDC')&(R.year==y)]
    print(y); print(r.pivot(index='scen',columns='case',values='TWh')[o].round(0).to_string()); print(r.pivot(index='scen',columns='case',values='phi')[o].round(3).to_string())
