"""+Access (WBGT definition).
Households in need of cooling = population share living in 0.5-deg cells with >= D days/yr of
daily-maximum sWBGT >= 33 degC (Japan MoE heat-stroke alert level), 5-yr centred mean, GCM mean,
SSP2 population grid as weights (need_all.csv). Ownership pi rises linearly from its 2025 value to
the need share n in 2050 and follows n afterwards; baseline pi is kept where higher. upc scales with pi.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('access_wbgt')
import os, pandas as pd, numpy as np
D=int(os.environ.get('ACC_D','20'))
N=f'{RES}/access_wbgt'
cap=pd.read_csv(f'{INPUTS}/cap_input_full.csv')
v=pd.read_csv(f'{RES}/access_cm/cap_input_access.csv')[['iso3','ssp','year','CM','Av']]
m=cap.merge(v,on=['iso3','ssp','year'],how='left')
SS={'ssp126':'SSP1','ssp245':'SSP2','ssp370':'SSP3','ssp585':'SSP5'}
n=pd.read_csv(f'{N}/need_all.csv'); n['ssp']=n.ssp.map(SS)
n=n.groupby(['iso3','ssp','year'])[f'n{D}'].mean().rename('need').reset_index()
m=m.merge(n,on=['iso3','ssp','year'],how='left'); m['need']=m.need.fillna(0)
p25=m[m.year==2025].set_index(['iso3','ssp']).ac_penetration
start=np.array([p25.loc[(i,s)] for i,s in zip(m.iso3,m.ssp)])
w=((m.year-2025)/25).clip(0,1)
tgt=np.where(m.year>=2050,m.need,start+(m.need-start)*w)
m['pi_acc']=np.where(m.year>=2025,np.maximum(m.ac_penetration,np.minimum(tgt,1.0)),m.ac_penetration)
m['Av_acc']=np.where(m.CM>0,m.pi_acc/m.CM,m.Av)
m['upc_acc']=np.where(m.ac_penetration>0,m.upc*m.pi_acc/m.ac_penetration,0.0)
m.to_csv(f'{N}/cap_input_access.csv',index=False)
m[['iso3','ssp','year']].assign(ac_penetration=m.upc_acc).to_csv(f'{N}/upc_access.csv',index=False)
x=m[(m.ssp=='SSP2')&m.year.isin([2050])].set_index('iso3')
print('D=',D); print(x[['pop','ac_penetration','need','pi_acc']].assign(extra_m=(x.pi_acc-x.ac_penetration)*x['pop']/1e6).round(2).to_string())
print('extra people 2050 (m):', round(((x.pi_acc-x.ac_penetration)*x['pop']).sum()/1e6))
