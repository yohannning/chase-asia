import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('delay')
import pandas as pd, numpy as np, os
E=pd.read_pickle(f'{RES}/electricity/E.pkl'); E=E[E.SSP=='SSP2']
ef=pd.read_csv(f'{RES}/emissions/ef_country.csv')
eo=pd.read_csv('eq_equipment.csv'); eo=eo[~eo.spin_up]; ed=pd.read_csv('eq_equipment_delay10.csv'); ed=ed[~ed.spin_up]
SC={'Current Policies':('S1','A1','P0'),'Pledge':('S2','A2','P0'),'Pledge+':('S3','A3','P1'),'Maximum Feasible':('TC','A3','P2')}
key=['iso3','gcm','year']
def get(s,a,p): return E[(E.scenario==s)&(E.level==a)&(E.P==p)].set_index(key).E_Qcooling
copo=eo.set_index(['iso3','level','year']).cop_stock; copd=ed.set_index(['iso3','level','year']).cop_stock
rows=[]
for n,(s,a,p) in SC.items():
    es=get(s,a,p); e1=get('S1',a,p)
    r=(es/e1).rename('r').reset_index(); r['year']+=10
    env=e1.reset_index().merge(r,on=key,how='left'); env['r']=env.r.fillna(1.0); env=(env.set_index(key).E_Qcooling*env.set_index(key).r).rename('E_Qcooling')
    variants={'on time':es,'envelope +10 yr':env}
    if n!='Current Policies':
        for lab,base in [('AC +10 yr',es),('both +10 yr',env)]:
            x=base.reset_index(); i=pd.MultiIndex.from_arrays([x.iso3,[a]*len(x),x.year])
            x['E_Qcooling']=x.E_Qcooling.values*copo.reindex(i).values/copd.reindex(i).values
            variants[lab]=x.set_index(key).E_Qcooling
    for v,ser in variants.items():
        if n=='Current Policies' and v!='on time': continue
        g=ser.groupby(['iso3','year']).mean().rename('TWh').reset_index()
        eq=ed if v in ('AC +10 yr','both +10 yr') else eo
        g=g.merge(eq[eq.level==a][['iso3','year','ghg_ref_tco2e']],on=['iso3','year'],how='left')
        g['scen']=n; g['variant']=v; rows.append(g)
X=pd.concat(rows); X['dir_Mt']=X.ghg_ref_tco2e/1e6
# annualise TWh (linear between 5-yr steps), add EF
yrs=np.arange(2020,2101)
out=[]
for (n,v,i),g in X.groupby(['scen','variant','iso3']):
    g=g.set_index('year').sort_index()
    t=np.interp(yrs,g.index,g.TWh)
    q=(ed if v in ('AC +10 yr','both +10 yr') else eo); lv=SC[n][1]
    dq=q[(q.iso3==i)&(q.level==lv)].set_index('year').ghg_ref_tco2e.reindex(yrs).values/1e6
    out.append(pd.DataFrame(dict(scen=n,variant=v,iso3=i,year=yrs,TWh=t,dir_Mt=dq)))
Y=pd.concat(out)
for case in ['NDC','CurrentPolicies']:
    f=ef[ef.case==case].pivot_table(index='iso3',columns='year',values='ef_g_per_kwh')
    fa=f.reindex(columns=yrs).interpolate(axis=1,limit_direction='both')
    Y[f'ind_{case}']=Y.TWh.values*np.array([fa.loc[i,y] for i,y in zip(Y.iso3,Y.year)])/1000
Y.to_csv('delay_country_annual.csv',index=False)
A=Y.groupby(['scen','variant','year'])[['TWh','dir_Mt','ind_NDC','ind_CurrentPolicies']].sum().reset_index()
A['tot_NDC']=A.ind_NDC+A.dir_Mt; A['tot_CP']=A.ind_CurrentPolicies+A.dir_Mt
A.to_csv('delay_asia_annual.csv',index=False)
c=A[A.year>=2022].groupby(['scen','variant'])[['TWh','tot_NDC','tot_CP','dir_Mt']].sum()/1e3
c2=A[(A.year>=2022)&(A.year<=2050)].groupby(['scen','variant'])[['tot_NDC','tot_CP']].sum()/1e3
print('cumulative 2022-2100 (PWh, Gt) and 2022-2050'); print(pd.concat([c,c2.add_suffix('_to2050')],axis=1).round(2).to_string())
print(A[A.year.isin([2022,2030,2040,2050,2070,2100])].pivot_table(index=['scen','variant'],columns='year',values='tot_NDC').round(0).to_string())
