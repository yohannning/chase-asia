import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import OUT, RES, REPO, INPUTS, AR6, PATHS, work
work('retrofit_window')
# retrofit_window.py: SSP2, A1 equipment, P0 (24 C), CurrentPolicies grid.
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = os.getcwd()
YRS = np.arange(2020, 2101)
STEP_YRS = np.arange(2020, 2101, 5)
SC = ['S1', 'S3', 'S3W', 'S3WN', 'S4', 'S4W', 'S4WN']
LABEL = dict(zip(SC, ['CP (E1)', 'E3', 'E3W', 'E3WN',
                         'E4', 'E4W', 'E4WN']))
BASE = {'S3W': 'S3', 'S3WN': 'S3', 'S4W': 'S4', 'S4WN': 'S4'}
K = ['scenario', 'iso3', 'gcm', 'year']
V = ['Qcooling', 'Qlatent']
COUNTRIES = ['IND', 'PAK', 'BGD', 'IDN', 'PHL', 'VNM',
             'THA', 'MYS', 'CHN', 'JPN', 'KOR']
METRICS = [
    'TWh_2050', 'TWh_2100', 'latTWh_2050', 'latTWh_2100',
    'cumGt_2050', 'cumGt_2100', 'cumGt_ind_2050', 'cumGt_ind_2100',
    'red_cumGt_2050', 'red_cumGt_2100',
    'ratio_TWh_2050', 'ratio_TWh_2100',
    'ratio_lat_2050', 'ratio_lat_2100',
    'ratio_cum_2050', 'ratio_cum_2100'
]
RATIO_METRICS = {
    'TWh': 'TWh',
    'lat': 'latTWh',
    'cum': 'cumGt'
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def unique(df, keys, name):
    bad = df.duplicated(keys, keep=False)
    require(not bad.any(),
            f'{name}: duplicate keys\n'
            + df.loc[bad, keys].head(12).to_string(index=False))


def finite(df, columns, name):
    values = df[columns].to_numpy(dtype=float)
    require(np.isfinite(values).all(),
            f'{name}: missing or non-finite values in {columns}')


def read_loads(path, scenarios):
    columns = ['scenario', 'ssp', 'gcm', 'setpoint', 'iso3', 'year'] + V
    q = pd.read_csv(path, usecols=columns)
    q = q[q.ssp.eq('ssp245') & q.setpoint.eq('24c12g')
          & q.scenario.isin(scenarios)].copy()
    # Analysis countries = cap_input (19), as the inner merge in 02_electricity/build.py.
    q = q[q.iso3.isin(pd.read_csv(f'{INPUTS}/cap_input_full.csv', usecols=['iso3']).iso3.unique())]
    require(set(q.scenario) == set(scenarios),
            f'{path}: missing requested scenarios')
    require(q[K].notna().all().all(), f'{path}: missing load keys')
    require(q.year.isin(STEP_YRS).all(), f'{path}: unexpected load years')
    unique(q, K, path)
    finite(q, V, path)
    return q[K + V]


def coverage(q, scenario):
    return set(q.loc[q.scenario.eq(scenario),
                     ['iso3', 'year']].itertuples(index=False, name=None))


def check_loads(q, scenarios, reference, name):
    counts = q.groupby(['scenario', 'iso3', 'year']).gcm.nunique()
    print(f'\n{name}: GCM counts per scenario/iso3/year')
    print(counts.groupby(level='scenario').agg(['min', 'max', 'size'])
          .rename(columns={'size': 'country_years'})
          .reindex(scenarios).to_string())
    require(counts.eq(5).all(),
            f'{name}: expected exactly 5 GCMs per country-year\n'
            + counts[counts.ne(5)].head(20).to_string())
    for s in scenarios:
        actual = coverage(q, s)
        require(actual == reference,
                f'{name}, {s}: iso3-year coverage differs; '
                f'missing={sorted(reference - actual)[:10]}, '
                f'extra={sorted(actual - reference)[:10]}')


def retained(cp, variant, base):
    # CP quantities are nonnegative; also treat an exactly zero denominator
    # as undefined when CP is zero.
    denominator = cp - base
    if abs(denominator) <= 0 or abs(denominator) < 1e-6 * abs(cp):
        return np.nan
    return (cp - variant) / denominator


def annualise(q):
    m = q.merge(cap, on=['iso3', 'year'], how='left',
                validate='many_to_one')
    m = m.merge(eq[['iso3', 'year', 'cop_stock']],
                on=['iso3', 'year'], how='left', validate='many_to_one')
    finite(m, V + ['floor_m2', 'ac_penetration', 'c', 'cop_stock'],
           'Loads joined to capacity/equipment')
    require(m.cop_stock.gt(0).all(), 'cop_stock must be positive')
    factor = m.floor_m2 * m.ac_penetration * m.c / m.cop_stock / 1e9
    m['TWh'] = m.Qcooling * factor
    m['latTWh'] = m.Qlatent * factor
    g = m.groupby(['scenario', 'iso3', 'year'], as_index=False)[
        ['TWh', 'latTWh']].mean()

    rows = []
    for (s, i), x in g.groupby(['scenario', 'iso3'], sort=False):
        x = x.sort_values('year')
        require(np.array_equal(x.year.to_numpy(), STEP_YRS),
                f'{s}/{i}: incomplete 2020-2100 five-year load series')
        require(i in ef.index, f'{i}: missing CurrentPolicies EF')
        direct = direct_annual.reindex(
            pd.MultiIndex.from_product([[i], YRS],
                                       names=['iso3', 'year']))
        require(direct.notna().all(), f'{i}: incomplete annual A1 emissions')
        t = np.interp(YRS, x.year, x.TWh)
        lat = np.interp(YRS, x.year, x.latTWh)
        rows.append(pd.DataFrame({
            'iso3': i, 'scenario': s, 'year': YRS,
            'TWh': t, 'latTWh': lat,
            'ind_Mt': t * ef.loc[i, YRS].to_numpy(dtype=float) / 1000,
            'dir_Mt': direct.to_numpy(dtype=float) / 1e6
        }))
    out = pd.concat(rows, ignore_index=True)
    finite(out, ['TWh', 'latTWh', 'ind_Mt', 'dir_Mt'], 'Annual results')
    return out


def summarize(annual, group):
    a = annual.groupby([group, 'scenario', 'year'], as_index=False)[
        ['TWh', 'latTWh', 'ind_Mt', 'dir_Mt']].sum()
    a['tot_Mt'] = a.ind_Mt + a.dir_Mt
    index = [group, 'scenario']
    pieces = []
    for end in [2050, 2100]:
        t = a[a.year.eq(end)].set_index(index)[['TWh', 'latTWh']]
        pieces.append(t.rename(columns={
            'TWh': f'TWh_{end}', 'latTWh': f'latTWh_{end}'
        }))
        c = a[a.year.between(2022, end)].groupby(index)[
            ['tot_Mt', 'ind_Mt']].sum() / 1000
        pieces.append(c.rename(columns={
            'tot_Mt': f'cumGt_{end}', 'ind_Mt': f'cumGt_ind_{end}'
        }))
    out = pd.concat(pieces, axis=1).reset_index()
    out['label'] = out.scenario.map(LABEL)
    for end in [2050, 2100]:
        out[f'red_cumGt_{end}'] = np.nan
        for kind in RATIO_METRICS:
            out[f'ratio_{kind}_{end}'] = np.nan

    lookup = out.set_index(index)
    for row_index, row in out.iterrows():
        cp = lookup.loc[(row[group], 'S1')]
        for end in [2050, 2100]:
            out.at[row_index, f'red_cumGt_{end}'] = (
                cp[f'cumGt_{end}'] - row[f'cumGt_{end}'])
        if row.scenario in BASE:
            base = lookup.loc[(row[group], BASE[row.scenario])]
            for kind, metric in RATIO_METRICS.items():
                for end in [2050, 2100]:
                    col = f'{metric}_{end}'
                    out.at[row_index, f'ratio_{kind}_{end}'] = retained(
                        cp[col], row[col], base[col])
    return out[[group, 'scenario', 'label'] + METRICS]


def ordered(df, group, groups, scenarios=SC):
    return (df.set_index([group, 'scenario'])
            .reindex(pd.MultiIndex.from_product(
                [groups, scenarios], names=[group, 'scenario']))
            .reset_index())


def print_ratios(df, group, title):
    cols = [group, 'scenario', 'label',
            'ratio_TWh_2050', 'ratio_TWh_2100',
            'ratio_cum_2050', 'ratio_cum_2100']
    print(f'\n{title} (fractions; 1 = full envelope reduction retained)')
    print(df.loc[df.scenario.isin(BASE), cols]
          .round(4).to_string(index=False))


def save(df, filename):
    df.to_csv(os.path.join(D, filename), index=False, encoding='utf-8')
    print(f'Wrote {filename}: {len(df)} rows')


def main():
    global cap, eq, ef, direct_annual

    q = pd.concat([
        read_loads(f'{RES}/aggregate/country.csv',
                   ['S1', 'S3', 'S4']),
        read_loads(os.path.join(D, 'country_window.csv'),
                   ['S3W', 'S3WN', 'S4W', 'S4WN'])
    ], ignore_index=True)
    reference = coverage(q, 'S1')
    countries = sorted(q.loc[q.scenario.eq('S1'), 'iso3'].unique())
    expected = {(i, int(y)) for i in countries for y in STEP_YRS}
    require(reference == expected, 'S1: incomplete five-year country coverage')
    check_loads(q, SC, reference, 'Main loads')
    require(set(COUNTRIES).issubset(countries),
            'Missing requested output countries: '
            + str(sorted(set(COUNTRIES) - set(countries))))

    cap = pd.read_csv(
        f'{INPUTS}/cap_input_full.csv',
        usecols=['iso3', 'ssp', 'year', 'floor_m2', 'ac_penetration', 'c'])
    cap = cap[cap.ssp.eq('SSP2') & cap.iso3.isin(countries)
              & cap.year.isin(YRS)].drop(columns='ssp')
    unique(cap, ['iso3', 'year'], 'SSP2 capacity')

    eq = pd.read_csv(
        f'{RES}/equipment/equipment.csv',
        usecols=['iso3', 'ssp', 'year', 'level', 'spin_up',
                 'cop_stock', 'ghg_ref_tco2e'])
    spin = eq.spin_up.astype(str).str.strip().str.lower()
    require(spin.isin(['true', 'false', '1', '0']).all(),
            'Unrecognized equipment spin_up values')
    eq = eq[spin.isin(['false', '0']) & eq.ssp.eq('SSP2')
            & eq.level.eq('A1') & eq.iso3.isin(countries)
            & eq.year.isin(YRS)].copy()
    unique(eq, ['iso3', 'year'], 'SSP2 A1 equipment')
    finite(eq, ['cop_stock', 'ghg_ref_tco2e'], 'SSP2 A1 equipment')
    direct_annual = eq.set_index(['iso3', 'year']).ghg_ref_tco2e
    full_index = pd.MultiIndex.from_product(
        [countries, YRS], names=['iso3', 'year'])
    require(direct_annual.reindex(full_index).notna().all(),
            'A1 equipment must cover every country and every annual year')

    f = pd.read_csv(f'{RES}/emissions/ef_country.csv',
                    usecols=['case', 'iso3', 'year', 'ef_g_per_kwh'])
    f = f[f.case.eq('CurrentPolicies') & f.iso3.isin(countries)].copy()
    unique(f, ['iso3', 'year'], 'CurrentPolicies EF')
    finite(f, ['ef_g_per_kwh'], 'CurrentPolicies EF')
    ef = f.pivot(index='iso3', columns='year', values='ef_g_per_kwh')
    # Retain irregular source years, then interpolate on annual spacing.
    all_years = np.union1d(ef.columns.to_numpy(), YRS)
    ef = (ef.reindex(index=countries, columns=all_years)
          .interpolate(axis=1, limit_direction='both')
          .reindex(columns=YRS))
    finite(ef, list(YRS), 'Interpolated CurrentPolicies EF')

    east = {'CHN', 'JPN', 'KOR', 'TWN', 'MNG'}
    south = {'IND', 'PAK', 'BGD', 'NPL', 'LKA', 'BTN'}
    regions = {
        'East Asia': [i for i in countries if i in east],
        'South Asia': [i for i in countries if i in south],
        'Southeast Asia': [i for i in countries if i not in east | south],
        'Asia': countries
    }
    print('\nRegion membership')
    for name, members in regions.items():
        require(bool(members), f'{name}: empty region')
        print(f'{name}: {", ".join(members)}')

    annual = annualise(q)
    annual['_order'] = annual.scenario.map({s: j for j, s in enumerate(SC)})
    annual = (annual.sort_values(['iso3', '_order', 'year'])
              .drop(columns='_order').reset_index(drop=True))
    save(annual[['iso3', 'scenario', 'year', 'TWh', 'latTWh',
                 'ind_Mt', 'dir_Mt']], 'retrofit_window_annual.csv')

    region_annual = pd.concat([
        annual[annual.iso3.isin(members)].assign(region=name)
        for name, members in regions.items()
    ], ignore_index=True)
    region = ordered(summarize(region_annual, 'region'),
                     'region', list(regions))
    country_all = summarize(annual, 'iso3')
    country = ordered(country_all[country_all.iso3.isin(COUNTRIES)],
                      'iso3', COUNTRIES)
    save(region, 'retrofit_window_region.csv')
    save(country, 'retrofit_window_country.csv')
    print_ratios(region, 'region', 'Region ratio table')
    print_ratios(country, 'iso3', 'Country ratio table')

    sensitivity_rows = []
    sensitivity_countries = set()
    sensitivity_scenarios = ['S3WN', 'S4WN']
    sensitivity_cols = ['iso3', 'scenario', 'ratio_TWh_2050',
                        'ratio_TWh_2100', 'ratio_cum_2050', 'ratio_cum_2100']
    for fraction, suffix in [(0.25, '25'), (0.75, '75')]:
        path = os.path.join(D, f'country_window_f{suffix}.csv')
        if not os.path.isfile(path):
            print(f'\nOptional sensitivity file missing: {path}')
            continue
        qs = read_loads(path, sensitivity_scenarios)
        subset = set(qs.iso3)
        require(subset.issubset(countries),
                f'{path}: sensitivity countries absent from S1')
        restricted = {(i, y) for i, y in reference if i in subset}
        check_loads(qs, sensitivity_scenarios, restricted,
                    f'Sensitivity f={fraction}')
        # Reuse the main S1/S3/S4 series as the comparison baselines.
        reference_annual = annual[
            annual.iso3.isin(subset)
            & annual.scenario.isin(['S1', 'S3', 'S4'])]
        sens = summarize(pd.concat(
            [reference_annual, annualise(qs)], ignore_index=True), 'iso3')
        sens = sens[sens.scenario.isin(sensitivity_scenarios)]
        sensitivity_rows.append(sens[sensitivity_cols].assign(f=fraction))
        sensitivity_countries.update(subset)

    if sensitivity_rows:
        central = country_all[
            country_all.iso3.isin(sensitivity_countries)
            & country_all.scenario.isin(sensitivity_scenarios)]
        sensitivity_rows.append(central[sensitivity_cols].assign(f=0.5))
        sensitivity = pd.concat(sensitivity_rows, ignore_index=True)
        sensitivity = sensitivity[
            ['iso3', 'f', 'scenario'] + sensitivity_cols[2:]]
        sensitivity = sensitivity.sort_values(
            ['iso3', 'f', 'scenario']).reset_index(drop=True)
        unique(sensitivity, ['iso3', 'f', 'scenario'], 'Sensitivity output')
        save(sensitivity, 'retrofit_window_sensitivity.csv')

    plot_scenarios = ['S3', 'S3W', 'S3WN', 'S4', 'S4W', 'S4WN']
    colors = ['#08519c', '#4292c6', '#9ecae1',
              '#a63603', '#e6550d', '#fdae6b']
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'axes.spines.top': False,
        'axes.spines.right': False
    })
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=False)
    x = np.arange(len(regions))
    width = 0.125
    lookup = region.set_index(['region', 'scenario'])
    for ax, end in zip(axes, [2050, 2100]):
        for j, (s, color) in enumerate(zip(plot_scenarios, colors)):
            values = np.array([
                lookup.loc[(r, s), f'red_cumGt_{end}'] for r in regions
            ])
            bars = ax.bar(x + (j - 2.5) * width, values, width=width,
                          color=color, label=LABEL[s])
            for bar, value in zip(bars, values):
                ax.annotate(
                    f'{value:.2f}',
                    (bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 3 if value >= 0 else -3),
                    textcoords='offset points', ha='center',
                    va='bottom' if value >= 0 else 'top',
                    fontsize=6, rotation=90, clip_on=False)
        ax.set_title(f'2022–{end}')
        ax.set_xticks(x)
        ax.set_xticklabels(list(regions), fontsize=8)
        ax.set_ylabel('Cumulative emission reduction vs CP (Gt CO2e)')
        ax.axhline(0, color='0.35', linewidth=0.7)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=0.2)
        ax.margins(y=0.20)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=6,
               frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2)
    figure_path = os.path.join(D, 'Fig_retrofit_window.png')
    fig.savefig(figure_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('\nWrote Fig_retrofit_window.png')


if __name__ == '__main__':
    main()
