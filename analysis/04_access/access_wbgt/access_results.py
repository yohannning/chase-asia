"""+Access results: electricity, population without AC, direct emissions ."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('access_wbgt')
import os, pandas as pd, numpy as np
A = f'{RES}/access_wbgt'
E = pd.read_pickle(f'{RES}/electricity/E.pkl')
cap = pd.read_csv(f'{A}/cap_input_access.csv').rename(columns={'ssp': 'SSP'})
eq = pd.read_csv(f'{A}/equipment_access.csv'); eq = eq[~eq.spin_up].rename(columns={'ssp': 'SSP'})
SC = {'Frozen': ('Baseline', 'A1', 'P0'), 'Current Policies': ('S1', 'A1', 'P0'), 'Pledge': ('S2', 'A2', 'P0'),
      'Pledge+': ('S3', 'A3', 'P1'), 'Maximum Feasible': ('TC', 'A3', 'P2')}
cop_acc = eq[['iso3', 'SSP', 'year', 'level', 'cop_stock']].rename(columns={'cop_stock': 'cop_acc'})
c20 = eq[(eq.year == 2020) & (eq.level == 'A1')].set_index(['iso3', 'SSP']).cop_stock
rows = []
for n, (s, a, p) in SC.items():
    d = E[(E.scenario == s) & (E.level == a) & (E.P == p)].merge(cap[['iso3', 'SSP', 'year', 'pi_acc']], on=['iso3', 'SSP', 'year'])
    if n == 'Frozen':
        d['cop_new'] = [c20.loc[(i, x)] for i, x in zip(d.iso3, d.SSP)]
    else:
        d = d.merge(cop_acc, on=['iso3', 'SSP', 'year', 'level']); d['cop_new'] = d.cop_acc
    ratio = np.where(d.ac_penetration > 0, d.pi_acc / d.ac_penetration, 1.0)
    for base, newc in (('E_Qcooling', 'E_acc'),):
        d[newc] = d[base] * ratio * d.cop_stock / d.cop_new
    if n == 'Frozen':  # base Frozen also uses cop20
        d['E_base'] = d.E_Qcooling * d.cop_stock / d.cop_new
    else:
        d['E_base'] = d.E_Qcooling
    g = d.groupby(['SSP', 'iso3', 'year', 'gcm'])[['E_base', 'E_acc']].sum().groupby(['SSP', 'iso3', 'year']).mean().reset_index()
    g['scen'] = n; rows.append(g)
R = pd.concat(rows); R.to_csv(f'{A}/access_country_TWh.csv', index=False)
asia = R.groupby(['SSP', 'scen', 'year'])[['E_base', 'E_acc']].sum().reset_index(); asia.to_csv(f'{A}/access_asia_TWh.csv', index=False)
# population without AC
pc = cap.assign(unserved_b=cap['pop'] * (1 - cap.ac_penetration), unserved_acc=cap['pop'] * (1 - cap.pi_acc))
un = pc.groupby(['SSP', 'year'])[['pop', 'unserved_b', 'unserved_acc']].sum() / 1e9; un.to_csv(f'{A}/access_unserved_bn.csv')
# direct emissions
eb = pd.read_csv(f'{RES}/equipment/equipment.csv'); eb = eb[~eb.spin_up].rename(columns={'ssp': 'SSP'})
dir_ = pd.concat([eb.groupby(['SSP', 'level', 'year']).ghg_ref_tco2e.sum().rename('ghg_base'), eq.groupby(['SSP', 'level', 'year']).ghg_ref_tco2e.sum().rename('ghg_acc')], axis=1) / 1e6
dir_.to_csv(f'{A}/access_direct_Mt.csv')
Y = [2020, 2030, 2050, 2100]
s2 = asia[(asia.SSP == 'SSP2') & asia.year.isin(Y)].pivot_table(index='scen', columns='year', values=['E_base', 'E_acc']).round(0)
print(s2.to_string()); print(un.loc['SSP2'].loc[Y].round(2).to_string())
print(dir_.loc['SSP2'].unstack('level').loc[Y].round(1).to_string())
