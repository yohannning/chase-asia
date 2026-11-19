import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('electricity')
# build.py: country loads + AC stock (config/equipment.yaml, refrigerant_shares.csv) -> electricity E.pkl for P0/P1/P2 (+ constant S26/S28).
# Q at set-point T(y) is interpolated linearly between the 24/26/28 °C runs (all GCMs, incl. MPI SSP3/5).
import pandas as pd, numpy as np
import os
K=['scenario','ssp','gcm','iso3','year']; V=['Qcooling','QcoolingwoHum','Qlatent','Qsensible']
r=pd.read_csv(f'{RES}/aggregate/country.csv')
SS={'ssp126':'SSP1','ssp245':'SSP2','ssp370':'SSP3','ssp585':'SSP5'}
Q={t:r[r.setpoint.eq(f'{t}c12g')][K+V].drop_duplicates(K).set_index(K).sort_index() for t in (24,26,28)}
assert Q[24].index.equals(Q[26].index) and Q[24].index.equals(Q[28].index), 'set-point runs differ in coverage'
cnt=Q[24].reset_index().groupby(['ssp','gcm','year']).scenario.nunique()
print('gcm-years with <11 scenarios:', int((cnt<11).sum()), '| gcm per ssp', Q[24].reset_index().groupby('ssp').gcm.nunique().to_dict())
def Qat(T):  # T: array aligned with index (°C)
    T=np.asarray(T,float); out=pd.DataFrame(index=Q[24].index,columns=V,dtype=float)
    lo=np.where(T<=26,24,26); hi=lo+2; w=((T-lo)/2.0)[:,None]
    a=np.where((lo==24)[:,None],Q[24][V].values,Q[26][V].values); b=np.where((hi==26)[:,None],Q[26][V].values,Q[28][V].values)
    out[V]=a+(b-a)*w; return out
PATHS={'P0':lambda y:24.0+0*y,
       'P1':lambda y:np.interp(y,[2030,2040],[24,26]),
       'P2':lambda y:np.interp(y,[2025,2030,2040],[24,26,28]),
       'S26':lambda y:26.0+0*y,'S28':lambda y:28.0+0*y}
yrs=Q[24].index.get_level_values('year').values
cap=pd.read_csv(f'{INPUTS}/cap_input_full.csv').rename(columns={'ssp':'SSP'})
eq=pd.read_csv(f'{RES}/equipment/equipment.csv'); eq=eq[~eq.spin_up].rename(columns={'ssp':'SSP'})
cop=eq[['iso3','SSP','year','level','cop_stock']]
out=[]
for P,f in PATHS.items():
    T=f(yrs); q=Qat(T).reset_index(); q['SSP']=q.ssp.map(SS); q['setpoint_c']=T
    m=q.merge(cap[['iso3','SSP','year','floor_m2','ac_penetration','c','pop']],on=['iso3','SSP','year']).merge(cop,on=['iso3','SSP','year'])
    for v in V: m['E_'+v]=m[v]*m.floor_m2*m.ac_penetration*m.c/m.cop_stock/1e9
    m['P']=P; out.append(m)
E=pd.concat(out); E.to_pickle('E.pkl'); eq.to_pickle('eq.pkl')
print(E.groupby('P').size().to_dict(), sorted(E.scenario.unique()))
# sanity: P0=P1=P2 in 2020; Q28<=Q26<=Q24
z=E[(E.year==2020)&(E.level=='A1')].pivot_table(index=K,columns='P',values='E_Qcooling')
print('2020 max |P1-P0|,|P2-P0|:', float((z.P1-z.P0).abs().max()), float((z.P2-z.P0).abs().max()))
x=Q[24].Qcooling; viol=((Q[26].Qcooling>x+1e-9)|(Q[28].Qcooling>Q[26].Qcooling+1e-9))&(x.index.get_level_values('year')>=2040)
print('Q28<=Q26<=Q24 violations (year>=2040):', int(viol.sum()), 'of', int((x.index.get_level_values('year')>=2040).sum()))
a=E[(E.scenario=='Baseline')&(E.level=='A1')&(E.SSP=='SSP2')&(E.year==2050)].groupby(['P','gcm']).E_Qcooling.sum().groupby('P').mean()
print('Asia SSP2 Baseline A1 2050 TWh by P:', a.round(0).to_dict())
