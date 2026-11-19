"""Indirect, direct, and total emissions by combined scenario, EF case, and access variant .
Electricity: access_wbgt/access_country_TWh.csv (E_base, E_acc; 5-yr steps; GCM mean).
Direct: equipment.csv / equipment_access.csv (annual); Frozen = 2020 ghg per kW x capacity (A1).
EF: ef/ef_country.csv. 2022 electricity interpolated 2020-2025. phi = total 2050 / total 2022,
with 2022 indirect emissions computed with the NDC factor in every case (common base year)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('access_wbgt')
import os, numpy as np, pandas as pd
E = pd.read_csv(f'{RES}/access_wbgt/access_country_TWh.csv')
ef = pd.read_csv(f'{RES}/emissions/ef_country.csv')
LV = {'Frozen': 'A1', 'Current Policies': 'A1', 'Pledge': 'A2', 'Pledge+': 'A3', 'Maximum Feasible': 'A3'}
def direct(path):
    q = pd.read_csv(path); q = q[~q.spin_up].rename(columns={'ssp': 'SSP'})
    out = []
    for n, lv in LV.items():
        d = q[q.level == lv][['SSP', 'iso3', 'year', 'ghg_ref_tco2e', 'capacity_kw']].copy()
        if n == 'Frozen':
            k = d[d.year == 2020].set_index(['SSP', 'iso3']).eval('ghg_ref_tco2e / capacity_kw')
            d['ghg_ref_tco2e'] = d.capacity_kw * k.reindex(pd.MultiIndex.from_frame(d[['SSP', 'iso3']])).values
        d['scen'] = n; out.append(d[['SSP', 'iso3', 'year', 'scen', 'ghg_ref_tco2e']])
    return pd.concat(out)
D = pd.concat([direct(f'{RES}/equipment/equipment.csv').assign(access='no'),
               direct(f'{RES}/access_wbgt/equipment_access.csv').assign(access='yes')])
D['dir_Mt'] = D.ghg_ref_tco2e / 1e6
# electricity long, add 2022
L = pd.concat([E[['SSP', 'iso3', 'year', 'scen', 'E_base']].rename(columns={'E_base': 'TWh'}).assign(access='no'),
               E[['SSP', 'iso3', 'year', 'scen', 'E_acc']].rename(columns={'E_acc': 'TWh'}).assign(access='yes')])
k = ['SSP', 'iso3', 'scen', 'access']
w = L.pivot_table(index=k, columns='year', values='TWh')
w[2022] = w[2020] + 0.4 * (w[2025] - w[2020])
L = w.stack().rename('TWh').reset_index()
rows = []
for case in ef.case.unique():
    f = ef[ef.case == case][['iso3', 'year', 'ef_g_per_kwh']]
    x = L.merge(f, on=['iso3', 'year'])
    x['ind_Mt'] = x.TWh * x.ef_g_per_kwh / 1000.0
    rows.append(x.assign(ef_case=case))
X = pd.concat(rows)
f22 = ef[(ef.case == 'NDC') & (ef.year == 2022)].set_index('iso3').ef_g_per_kwh
m22 = X.year == 2022
X.loc[m22, 'ind_Mt'] = X.loc[m22, 'TWh'] * X.loc[m22, 'iso3'].map(f22).values / 1000.0
# No Action (data label 'Frozen') is evaluated with the 2022 (NDC) factor in every EF case
mf = X.scen == 'Frozen'
X.loc[mf, 'ef_g_per_kwh'] = X.loc[mf, 'iso3'].map(f22).values
X.loc[mf, 'ind_Mt'] = X.loc[mf, 'TWh'] * X.loc[mf, 'ef_g_per_kwh'] / 1000.0
# Current Policies is evaluated with the current-policies grid factor (G-CP) in every EF case (2022 keeps the common NDC base)
fcp = ef[ef.case == 'CurrentPolicies'].set_index(['iso3', 'year']).ef_g_per_kwh
mc = (X.scen == 'Current Policies') & (X.year != 2022)
X.loc[mc, 'ef_g_per_kwh'] = fcp.reindex(pd.MultiIndex.from_arrays([X.loc[mc, 'iso3'], X.loc[mc, 'year']])).values
X.loc[mc, 'ind_Mt'] = X.loc[mc, 'TWh'] * X.loc[mc, 'ef_g_per_kwh'] / 1000.0
X = X.merge(D[['SSP', 'iso3', 'year', 'scen', 'access', 'dir_Mt']], on=['SSP', 'iso3', 'year', 'scen', 'access'], how='left')
X['tot_Mt'] = X.ind_Mt + X.dir_Mt
X.to_csv(f'{RES}/access_wbgt/emissions_country_wbgt.csv', index=False)
A = X.groupby(['SSP', 'access', 'ef_case', 'scen', 'year'])[['TWh', 'ind_Mt', 'dir_Mt', 'tot_Mt']].sum().reset_index()
A.to_csv(f'{RES}/access_wbgt/emissions_asia_wbgt.csv', index=False)
p = A.pivot_table(index=['SSP', 'access', 'ef_case', 'scen'], columns='year', values='tot_Mt')
phi = (p[2050] / p[2022]).rename('phi_2050').to_frame(); phi['phi_2100'] = p[2100] / p[2022]
phi.to_csv(f'{RES}/access_wbgt/phi_asia_wbgt.csv')
o = ['Frozen', 'Current Policies', 'Pledge', 'Pledge+', 'Maximum Feasible']
for acc in ['no', 'yes']:
    s = A[(A.SSP == 'SSP2') & (A.access == acc)]
    print(f'== SSP2 access={acc}: total Mt CO2-eq (indirect + direct)')
    print(s[s.year.isin([2022, 2030, 2050, 2100])].pivot_table(index=['ef_case', 'scen'], columns='year', values='tot_Mt').reindex(o, level=1).round(0).to_string())
    print(phi.loc[('SSP2', acc)].reindex(o, level=1).round(2).to_string())
s = A[(A.SSP == 'SSP2') & (A.access == 'no') & (A.ef_case == 'NDC') & A.year.isin([2022, 2050])]
print(s.pivot_table(index='scen', columns='year', values=['ind_Mt', 'dir_Mt']).reindex(o).round(0).to_string())
