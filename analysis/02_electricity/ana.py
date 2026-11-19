import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('electricity')
Path('out').mkdir(exist_ok=True)
import pandas as pd, numpy as np
E=pd.read_pickle('E.pkl'); eq=pd.read_pickle('eq.pkl')
Y=[2020,2030,2050,2100]; SSP=['SSP1','SSP2','SSP3','SSP5']
def asia(df,keys,val='E_Qcooling'):
    return df.groupby(keys)[val].sum().reset_index()
# ---------- 1. Baseline (A1,P0): GCM ensemble + spread
b=E[(E.scenario=='Baseline')&(E.P=='P0')]
ba=asia(b,['SSP','gcm','level','year'])
ens=ba.groupby(['SSP','level','year']).E_Qcooling.agg(['mean','min','max','count']).reset_index()
ens.to_csv('out/t1_asia_baseline_P0_by_level_ens.csv',index=False)
t1=ens[(ens.level.isin(['A0','A1']))&ens.year.isin(Y)].pivot_table(index=['level','SSP'],columns='year',values='mean').round(0)
print('T1 Asia Baseline TWh (ens mean)\n',t1)
sp=ens[(ens.level=='A1')&ens.year.isin(Y)].assign(rng=lambda d:d['min'].round(0).astype(int).astype(str)+'–'+d['max'].round(0).astype(int).astype(str)).pivot(index='SSP',columns='year',values='rng'); print(sp)
# GCM sensitivity table SSP2 A1
g=ba[(ba.level=='A1')&ba.year.isin(Y)].pivot_table(index=['SSP','gcm'],columns='year',values='E_Qcooling').round(0); g.to_csv('out/t1b_asia_baseline_A1_by_gcm.csv'); print(g.loc['SSP2'])
# country
bc=b[b.level.eq('A1')].groupby(['SSP','iso3','year','gcm']).E_Qcooling.sum().groupby(['SSP','iso3','year']).agg(['mean','min','max']).reset_index()
bc.to_csv('out/t1c_country_baseline_A1_ens.csv',index=False)
print(bc[(bc.SSP=='SSP2')&bc.year.isin(Y)].pivot(index='iso3',columns='year',values='mean').round(1).sort_values(2050,ascending=False))
# latent share
lat=b[b.level.eq('A1')].groupby(['SSP','year','gcm'])[['E_Qcooling','E_QcoolingwoHum']].sum().groupby(['SSP','year']).mean()
lat['hum_share']=1-lat.E_QcoolingwoHum/lat.E_Qcooling
print(lat.loc['SSP2'].loc[Y].round(3))
# refrigerant & stock & COP
r=eq[eq.year.isin(Y)].groupby(['SSP','level','year']).agg(ghg=('ghg_ref_tco2e','sum'),stock=('stock_units','sum'),cap=('capacity_kw','sum'),bank=('bank_kg','sum')).reset_index()
r['ghg_Mt']=r.ghg/1e6; r['stock_M']=r.stock/1e6; r['bank_kt']=r.bank/1e6
r.to_csv('out/t1d_refrigerant_stock_asia.csv',index=False)
print(r[r.level.isin(['A0','A1'])].pivot_table(index=['level','SSP'],columns='year',values=['ghg_Mt','stock_M']).round(0))
# asia capacity-weighted cop
x=eq[eq.year.isin(Y)].copy(); x['inv']=x.capacity_kw/x.cop_stock
c=x.groupby(['SSP','level','year']).agg(cap=('capacity_kw','sum'),inv=('inv','sum')); c['cop']=c.cap/c.inv
print(c.cop.unstack().round(2).loc[(slice(None),['A0','A1']),:])
c.reset_index().to_csv('out/t1e_asia_cop.csv',index=False)
# ---------- LMDI 2020->2050/2100, SSP2, A1, P0 Baseline, ens mean per country
def lmdi(ssp,y1,y0=2020):
    d=b[(b.level=='A1')&(b.SSP==ssp)&b.year.isin([y0,y1])].groupby(['iso3','year']).agg(E=('E_Qcooling','mean'),F=('floor_m2','first'),pi=('ac_penetration','first'),Q=('Qcooling','mean'),cop=('cop_stock','first')).reset_index()
    o=[]
    for iso,g in d.groupby('iso3'):
        a=g[g.year==y0].iloc[0]; z=g[g.year==y1].iloc[0]
        L=(z.E-a.E)/np.log(z.E/a.E) if abs(z.E-a.E)>1e-9 else a.E
        o.append(dict(iso3=iso,floor=L*np.log(z.F/a.F),penetration=L*np.log(z.pi/a.pi),climate=L*np.log(z.Q/a.Q),efficiency=L*np.log(a.cop/z.cop),dE=z.E-a.E,E0=a.E,E1=z.E))
    return pd.DataFrame(o)
LM=[]
for s in SSP:
    for y1 in (2050,2100):
        l=lmdi(s,y1); l['SSP']=s; l['end']=y1; LM.append(l)
LM=pd.concat(LM); LM.to_csv('out/t1f_lmdi_country.csv',index=False)
la=LM.groupby(['SSP','end'])[['floor','penetration','climate','efficiency','dE','E0','E1']].sum().round(0); print(la); la.to_csv('out/t1f_lmdi_asia.csv')
# ---------- 2. Sensitivity (ensemble mean)
def ensE(df,keys): return df.groupby(keys+['gcm']).E_Qcooling.sum().groupby(keys).mean()
env=ensE(E[(E.P=='P0')&(E.level=='A1')],['SSP','scenario','year']).unstack('scenario')
envr=(1-env.div(env['Baseline'],axis=0))*100
print('Envelope reduction % vs Baseline (A1,P0), SSP2\n', envr.loc['SSP2'].loc[[2030,2050,2100]].round(1).T)
env.to_csv('out/t2a_envelope_twh_asia.csv'); envr.to_csv('out/t2a_envelope_pct_asia.csv')
lv=ensE(E[(E.P=='P0')&(E.scenario=='Baseline')],['SSP','level','year']).unstack('level')
lvr=(1-lv.div(lv['A1'],axis=0))*100; print('A levels vs A1 (Baseline,P0) %\n',lvr.loc['SSP2'].loc[[2030,2050,2100]].round(1))
lv.to_csv('out/t2b_equipment_twh_asia.csv')
pp=ensE(E[(E.scenario=='Baseline')&(E.level=='A1')],['SSP','P','year']).unstack('P')
ppr=(1-pp.div(pp['P0'],axis=0))*100; print('P vs P0 %\n',ppr.loc['SSP2'].loc[[2030,2040,2050,2100]].round(1))
pp.to_csv('out/t2c_setpoint_twh_asia.csv')
# country sensitivity 2050 SSP2
rows=[]
def cE(df): return df.groupby(['iso3','gcm']).E_Qcooling.sum().groupby('iso3').mean()
for y in (2050,2100):
    base=cE(E[(E.SSP=='SSP2')&(E.year==y)&(E.scenario=='Baseline')&(E.P=='P0')&(E.level=='A1')])
    for s in ['S1','S2','S3','S4','TC','S1U','S2U','S3U','S4U','TCU']:
        v=cE(E[(E.SSP=='SSP2')&(E.year==y)&(E.scenario==s)&(E.P=='P0')&(E.level=='A1')]); rows.append(pd.DataFrame({'measure':s,'year':y,'pct':(1-v/base)*100,'twh':base-v}))
    for a in ['A0','A2','A3']:
        v=cE(E[(E.SSP=='SSP2')&(E.year==y)&(E.scenario=='Baseline')&(E.P=='P0')&(E.level==a)]); rows.append(pd.DataFrame({'measure':a,'year':y,'pct':(1-v/base)*100,'twh':base-v}))
    for p in ['P1','P2','S26','S28']:
        v=cE(E[(E.SSP=='SSP2')&(E.year==y)&(E.scenario=='Baseline')&(E.P==p)&(E.level=='A1')]); rows.append(pd.DataFrame({'measure':p,'year':y,'pct':(1-v/base)*100,'twh':base-v}))
CS=pd.concat(rows).reset_index(); CS.to_csv('out/t2d_country_sensitivity_SSP2.csv',index=False)
print(CS[CS.year==2050].pivot(index='iso3',columns='measure',values='pct').round(0)[['S1','S2','S3','S4','TC','A2','A3','P1','P2']].loc[['CHN','IND','JPN','KOR','IDN','THA','VNM','PHL','MYS','PAK','BGD']])
# n50 share: SkU - Sk
n50=pd.DataFrame({s:env[s+'U']-env[s] for s in ['S1','S2','S3','S4','TC']}); print('n50 contribution TWh SSP2 (SkU-Sk)\n',n50.loc['SSP2'].loc[[2050,2100]].round(0))
n50.to_csv('out/t2e_n50_contribution_asia.csv')
# refrigerant by A
ra=eq.groupby(['SSP','level','year']).ghg_ref_tco2e.sum().unstack('level')/1e6
ra.to_csv('out/t2f_refrigerant_by_level_asia.csv')
cum=eq[eq.year.between(2020,2100)].groupby(['SSP','level']).ghg_ref_tco2e.sum().unstack()/1e9; print('cum 2020-2100 Gt\n',cum.round(2)); cum.to_csv('out/t2g_refrigerant_cum.csv')
# ---------- 3. Integrated
SC={'Reference (frozen envelope)':('Baseline','A1','P0'),'Current Policies':('S1','A1','P0'),'Pledge':('S2','A2','P0'),'Pledge+':('S3','A3','P1'),'Maximum Feasible':('TC','A3','P2')}
I=[]
for n,(s,a,p) in SC.items():
    d=E[(E.scenario==s)&(E.level==a)&(E.P==p)].groupby(['SSP','year','gcm']).E_Qcooling.sum().groupby(['SSP','year']).mean().reset_index(); d['scen']=n; I.append(d)
I=pd.concat(I); I.to_csv('out/t3_integrated_asia.csv',index=False)
ip=I[I.year.isin(Y)].pivot_table(index=['SSP','scen'],columns='year',values='E_Qcooling').round(0); print(ip.loc['SSP2'])
ref=I[I.scen=='Current Policies'].set_index(['SSP','year']).E_Qcooling
I['red_vs_bau']=(1-I.set_index(['SSP','year']).E_Qcooling.values/ref.reindex(pd.MultiIndex.from_frame(I[['SSP','year']])).values)*100
print(I[I.year.isin([2050,2100])].pivot_table(index=['scen'],columns=['SSP','year'],values='red_vs_bau').round(0))
# integrated by country 2050 SSP2
ic=[]
for n,(s,a,p) in SC.items():
    d=E[(E.SSP=='SSP2')&E.year.isin([2050,2100])&(E.scenario==s)&(E.level==a)&(E.P==p)].groupby(['iso3','year','gcm']).E_Qcooling.sum().groupby(['iso3','year']).mean().rename(n); ic.append(d)
ic=pd.concat(ic,axis=1); ic.to_csv('out/t3b_integrated_country_SSP2.csv'); print((1-ic.div(ic['Current Policies'],axis=0)).mul(100).round(0).xs(2050,level='year').loc[['CHN','IND','JPN','KOR','IDN','THA','VNM','PHL']])
# refrigerant for integrated (A level)
