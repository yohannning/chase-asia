"""Electricity CO2 emission factors from the AR6 scenario database.
Cases: NDC (Policy_category P1c, base), CurrentPolicies (P1b), NetZero (Category C1).
EF = Emissions|CO2|Energy|Supply|Electricity / Secondary Energy|Electricity (g CO2/kWh),
median across vetted scenarios (meta_Ch3vetted_withclimate). National (ISO3) path where at
least MIN_N scenarios report the country in every case, otherwise the R10 region. Negative values floored at 0.
Not harmonized to observed 2020/2022 values.

Input: ar6_dir (default data/processed/ar6_asia, an Asian row subset of the IIASA AR6
Scenarios Database v1.1; see README.md, section 3.4). To rebuild from the full database,
download the ISO3 and R10 CSVs and the metadata workbook from https://data.ene.iiasa.ac.at/ar6
and set ar6_dir in config/paths.local.yaml to a folder holding ar6_elec_subset.csv,
ar6_elec_subset_R10asia.csv and AR6_Scenarios_Database_metadata_indicators_v1.1.xlsx."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('emissions')
import os, numpy as np, pandas as pd
G = AR6
MIN_N = 3
meta = pd.read_excel(f'{G}/AR6_Scenarios_Database_metadata_indicators_v1.1.xlsx', 'meta_Ch3vetted_withclimate')
cases = {'NDC': meta.Policy_category.eq('P1c'), 'CurrentPolicies': meta.Policy_category.eq('P1b'), 'NetZero': meta.Category.eq('C1')}
R10 = {'CHN': 'R10CHINA+', 'KOR': 'R10CHINA+', 'MNG': 'R10CHINA+', 'JPN': 'R10PAC_OECD',
       'IND': 'R10INDIA+', 'PAK': 'R10INDIA+', 'BGD': 'R10INDIA+', 'NPL': 'R10INDIA+', 'LKA': 'R10INDIA+', 'BTN': 'R10INDIA+',
       'IDN': 'R10REST_ASIA', 'THA': 'R10REST_ASIA', 'VNM': 'R10REST_ASIA', 'PHL': 'R10REST_ASIA', 'MYS': 'R10REST_ASIA',
       'KHM': 'R10REST_ASIA', 'LAO': 'R10REST_ASIA', 'TLS': 'R10REST_ASIA', 'TWN': 'R10CHINA+'}
# Taiwan uses its national (ISO3) path even with fewer than MIN_N scenarios (NDC 1, CP 1, NZ 5).
FORCE_ISO = {'TWN'}
YRS = [y for y in range(2020, 2101, 5)] + [2022]
def ef_table(path):
    d = pd.read_csv(path)
    yc = [c for c in d.columns if c.isdigit()]
    se = d[d.Variable.eq('Secondary Energy|Electricity')].copy()
    se.loc[se.Unit.eq('PJ/yr'), yc] = se.loc[se.Unit.eq('PJ/yr'), yc] / 1000.0
    em = d[d.Variable.eq('Emissions|CO2|Energy|Supply|Electricity')]
    k = ['Model', 'Scenario', 'Region']
    se = se.set_index(k)[yc]; em = em.set_index(k)[yc]
    se = se[~se.index.duplicated()]; em = em[~em.index.duplicated()]
    idx = se.index.intersection(em.index)
    ef = (em.loc[idx] / se.loc[idx]) * 3.6          # Mt/EJ -> g/kWh
    ef = ef.replace([np.inf, -np.inf], np.nan)
    ef.columns = ef.columns.astype(int)
    full = range(min(ef.columns), max(ef.columns) + 1)
    ef = ef.reindex(columns=full).interpolate(axis=1, limit_area='inside')
    return ef.reset_index()
iso = ef_table(f'{G}/ar6_elec_subset.csv'); r10 = ef_table(f'{G}/ar6_elec_subset_R10asia.csv')
rows = []
for case, mask in cases.items():
    keep = meta.loc[mask, ['Model', 'Scenario']]
    for src, tab in (('ISO3', iso), ('R10', r10)):
        t = tab.merge(keep, on=['Model', 'Scenario'])
        t = t.dropna(subset=[2050])
        for reg, g in t.groupby('Region'):
            med = g[YRS].median(); n = len(g)
            rows.append({'case': case, 'source': src, 'region': reg, 'n': n, **{y: med[y] for y in YRS}})
allr = pd.DataFrame(rows); allr.to_csv(f'{RES}/emissions/ef_ar6_asia_by_region.csv', index=False)
# one source per country for all cases: national path only where every case has >= MIN_N scenarios
nat_n = allr[allr.source == 'ISO3'].pivot_table(index='region', columns='case', values='n')
NATIONAL = [c for c in R10 if c in nat_n.index and (c in FORCE_ISO or nat_n.loc[c].reindex(list(cases)).min() >= MIN_N)]
print('national path:', NATIONAL)
out = []
for case in cases:
    for c, r in R10.items():
        nat = allr[(allr.case == case) & (allr.source == 'ISO3') & (allr.region == c)]
        if c in NATIONAL:
            row = nat.iloc[0]; src = 'ISO3'
        else:
            row = allr[(allr.case == case) & (allr.source == 'R10') & (allr.region == r)].iloc[0]; src = 'R10'
        for y in YRS:
            out.append({'case': case, 'iso3': c, 'year': y, 'ef_g_per_kwh': max(float(row[y]), 0.0), 'source': src, 'region': row.region, 'n': int(row.n)})
o = pd.DataFrame(out).sort_values(['case', 'iso3', 'year']); o.to_csv(f'{RES}/emissions/ef_country.csv', index=False)
print(o[o.year.isin([2022, 2030, 2050, 2100])].pivot_table(index=['iso3', 'source', 'n'], columns=['case', 'year'], values='ef_g_per_kwh').round(0).to_string())
