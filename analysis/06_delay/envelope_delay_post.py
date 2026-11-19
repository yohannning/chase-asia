"""Exact envelope-delay electricity and emissions (after the S2D/S3D/TCD grid runs: python pipeline.py delay --with-loads).
Loads -> E as in 02_electricity/build.py (P0/P1/P2 set-point paths, on-time or
delayed equipment COP), then annual Asia emissions for on time / envelope +10 /
AC +10 / both +10, written next to the approximation for comparison."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('delay')
import os, numpy as np, pandas as pd
D = f'{RES}/delay'
K = ['scenario', 'ssp', 'gcm', 'iso3', 'year']; V = ['Qcooling']
r = pd.read_csv(f'{D}/country_delay.csv'); r = r[r.ssp == 'ssp245']
Q = {t: r[r.setpoint.eq(f'{t}c12g')][K + V].drop_duplicates(K).set_index(K).sort_index() for t in (24, 26, 28)}
assert Q[24].index.equals(Q[26].index) and Q[24].index.equals(Q[28].index)
print('delay runs:', Q[24].reset_index().groupby('scenario').gcm.nunique().to_dict())
def Qat(T):
    T = np.asarray(T, float); lo = np.where(T <= 26, 24, 26); hi = lo + 2; w = ((T - lo) / 2.0)[:, None]
    a = np.where((lo == 24)[:, None], Q[24][V].values, Q[26][V].values); b = np.where((hi == 26)[:, None], Q[26][V].values, Q[28][V].values)
    return pd.DataFrame(a + (b - a) * w, index=Q[24].index, columns=V)
PATHS = {'P0': lambda y: 24.0 + 0 * y, 'P1': lambda y: np.interp(y, [2030, 2040], [24, 26]),
         'P2': lambda y: np.interp(y, [2025, 2030, 2040], [24, 26, 28])}
SC = {'Pledge': ('S2', 'A2', 'P0'), 'Pledge+': ('S3', 'A3', 'P1'), 'Maximum Feasible': ('TC', 'A3', 'P2')}
cap = pd.read_csv(f'{INPUTS}/cap_input_full.csv'); cap = cap[cap.ssp == 'SSP2']
eo = pd.read_csv(f'{RES}/equipment/equipment.csv'); eo = eo[(~eo.spin_up) & (eo.ssp == 'SSP2')]
ed = pd.read_csv(f'{D}/eq_equipment_delay10.csv'); ed = ed[~ed.spin_up]
E = pd.read_pickle(f'{RES}/electricity/E.pkl'); E = E[E.SSP == 'SSP2']
yrs = Q[24].index.get_level_values('year').values
def elec(scen_d, lev, P, eq):
    q = Qat(PATHS[P](yrs)).reset_index(); q = q[q.scenario == scen_d]
    m = q.merge(cap[['iso3', 'year', 'floor_m2', 'ac_penetration', 'c']], on=['iso3', 'year'])
    m = m.merge(eq[eq.level == lev][['iso3', 'year', 'cop_stock']], on=['iso3', 'year'])
    m['TWh'] = m.Qcooling * m.floor_m2 * m.ac_penetration * m.c / m.cop_stock / 1e9
    return m.groupby(['iso3', 'year', 'gcm']).TWh.sum().groupby(['iso3', 'year']).mean()
def ontime(s, a, p, eq):
    d = E[(E.scenario == s) & (E.level == a) & (E.P == p)].copy()
    if eq is ed:
        d = d.merge(ed[ed.level == a][['iso3', 'year', 'cop_stock']].rename(columns={'cop_stock': 'cd'}), on=['iso3', 'year'])
        d['E_Qcooling'] = d.E_Qcooling * d.cop_stock / d.cd
    return d.groupby(['iso3', 'year', 'gcm']).E_Qcooling.sum().groupby(['iso3', 'year']).mean()
ef = pd.read_csv(f'{RES}/emissions/ef_country.csv'); Y = np.arange(2020, 2101)
rows = []
for n, (s, a, p) in SC.items():
    for v, ser, eq in [('on time', ontime(s, a, p, eo), eo), ('AC +10 yr', ontime(s, a, p, ed), ed),
                       ('envelope +10 yr', elec(s + 'D', a, p, eo), eo), ('both +10 yr', elec(s + 'D', a, p, ed), ed)]:
        for i, g in ser.groupby(level='iso3'):
            g = g.droplevel('iso3'); t = np.interp(Y, g.index, g.values)
            dq = eq[(eq.iso3 == i) & (eq.level == a)].set_index('year').ghg_ref_tco2e.reindex(Y).values / 1e6
            rows.append(pd.DataFrame(dict(scen=n, variant=v, iso3=i, year=Y, TWh=t, dir_Mt=dq)))
X = pd.concat(rows)
for case in ['NDC', 'CurrentPolicies']:
    f = ef[ef.case == case].pivot_table(index='iso3', columns='year', values='ef_g_per_kwh').reindex(columns=Y).interpolate(axis=1, limit_direction='both')
    X[f'ind_{case}'] = X.TWh.values * f.values[f.index.get_indexer(X.iso3), X.year.values - Y[0]] / 1000
X.to_csv(f'{D}/delay_country_annual_exact.csv', index=False)
A = X.groupby(['scen', 'variant', 'year'])[['TWh', 'dir_Mt', 'ind_NDC', 'ind_CurrentPolicies']].sum().reset_index()
A['tot_NDC'] = A.ind_NDC + A.dir_Mt; A['tot_CP'] = A.ind_CurrentPolicies + A.dir_Mt
cp = pd.read_csv(f'{D}/delay_asia_annual.csv'); cp = cp[cp.scen == 'Current Policies']
pd.concat([cp, A]).to_csv(f'{D}/delay_asia_annual_exact.csv', index=False)
c = A[A.year >= 2022].groupby(['scen', 'variant'])[['TWh', 'tot_NDC', 'tot_CP']].sum() / 1e3
print('cumulative 2022-2100 (PWh, Gt):'); print(c.round(2).to_string())
print(A[A.year.isin([2030, 2040, 2050, 2070, 2100])].pivot_table(index=['scen', 'variant'], columns='year', values='tot_NDC').round(0).to_string())
