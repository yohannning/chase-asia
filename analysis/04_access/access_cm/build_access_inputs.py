"""+Access scenario inputs.
Availability Av (pi = CM x Av, v3 wet-bulb ownership model) rises linearly from
its 2025 value to 1.0 in 2050 (pi = CM, availability no longer limits ownership) and is held at 1.0 afterwards; the baseline Av
is kept where it is higher. CM (climate maximum) is unchanged, so the target is
90 % of households with cooling need. upc (AC units per capita) scales with pi.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('access_cm')
import os, pandas as pd, numpy as np
G = REPO
cap = pd.read_csv(f'{INPUTS}/cap_input_full.csv')
v = pd.read_csv(f'{G}/data/raw/equipment/ac_penetration.csv')
m = cap.merge(v[['iso3', 'ssp', 'year', 'CM', 'Av']], on=['iso3', 'ssp', 'year'], how='left')
assert m.CM.notna().all()
a25 = m[m.year == 2025].set_index(['iso3', 'ssp']).Av
w = ((m.year - 2025) / 25).clip(0, 1)
start = np.array([a25.loc[(i, s)] for i, s in zip(m.iso3, m.ssp)])
target = start + (1.0 - start) * w
m['Av_acc'] = np.where(m.year >= 2025, np.maximum(m.Av, target), m.Av)
m['pi_acc'] = m.CM * m.Av_acc
m['upc_acc'] = np.where(m.ac_penetration > 0, m.upc * m.pi_acc / m.ac_penetration, 0.0)
m.to_csv(f'{RES}/access_cm/cap_input_access.csv', index=False)
m[['iso3', 'ssp', 'year']].assign(ac_penetration=m.upc_acc).to_csv(f'{RES}/access_cm/upc_access.csv', index=False)
print(m[(m.ssp == 'SSP2') & m.year.isin([2025, 2050])].pivot_table(index='iso3', columns='year', values=['ac_penetration', 'pi_acc']).round(2).to_string())
