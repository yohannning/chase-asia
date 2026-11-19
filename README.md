# CHASE-Asia

**CHASE-Asia: Cooling with Humidity-sensitive Adaptation: Stock turnover and Emissions** — modeling
pipeline for residential cooling mitigation in Asia.

Official modeling framework and analysis pipeline for the study:
> *"Mitigating greenhouse gas emissions from the cooling energy demand of the residential sector in Asia under humidity-sensitive adaptation needs and stock turnover"* (submitted).

Authors: Choi, Y., Park, C., Jung, T.Y. Submitted to *Advances in Climate Change Research* (2026).
This is the code release (v1) that reproduces the article; data, model outputs and internal
working documents are not included.

## Overview

The code computes residential cooling loads in East, Southeast and South Asia on a 0.5° grid with
a latent-inclusive variable-degree-day (VDD) formulation, aggregates them to countries, and links
them to a building stock model and an air-conditioner stock model to obtain cooling electricity
and indirect (electricity) and direct (refrigerant) emissions to 2100. The equations, assumptions
and the basis of every input are given in the Methods and Supplementary Information of the
article; this README only maps them to the code.

![Model framework](fig/framework.jpg)

Yellow boxes are scenario levers, orange boxes are where humidity enters, and green boxes are
base-year country data. Floor area, population and AC ownership enter as precomputed tables
(Supplementary Notes S2 and S5); the estimation functions are kept as documented stubs that raise
`NotImplementedError`.

| Equation (article) | Code |
|---|---|
| Humidity ratio from specific humidity | `src/core/cooling.humidity_ratio` |
| Balance point T_bal = T_sp − (α_sol·I + g_int − q_lw)/H | `src/core/cooling.t_bal` |
| Latent term ΔT_lat = max(Λ(w − w_in) + g_lat, 0)/H (Eq. 2) | `src/core/cooling.dt_lat` |
| Daily VDD without / with the latent term | `src/core/cooling.vdd_day_dry`, `vdd_day_hum` (with `t_eff`) |
| Internal gains g_int, occupant latent gain g_lat | `src/core/cooling.g_int`, `g_occ`, `g_lat`, `occupant_split` |
| Heat-transfer coefficient H, infiltration, Λ | `src/core/envelope.h_tr`, `ach_inf`, `h_inf`, `lam`, `h_total` |
| Solar and roof long-wave terms α_sol, q_lw | `src/core/envelope.alpha_sol`, `alpha_roof_sol`, `q_lw_roof` |
| Monthly gridded VDD and loads q = c_Q·H·VDD | `src/run/cooling.grid_monthly_vdd`, `monthly_vdd`, `state_coefficients` |
| Building stock by cohort (demolition, renovation, avoided demolition) | `src/core/stock_dynamic`, `src/run/stock_dynamic.simulate_stock` |
| Floor-area targets S = F·P | `src/run/stock_dynamic.floor_area_targets` (reads `floor_area_pop.csv`) |
| Retrofit packages, scenario diffusion | `src/core/retrofit.apply_package`, `src/core/scenario`, `src/run/scenario` |
| AC stock (Weibull survival, sales, COP, refrigerant mix, leakage) | `src/core/equipment.simulate`, `src/run/equipment.run_country` |
| Electricity E = q·F·P·π·c / COP and emissions | `analysis/02_electricity`, `analysis/03_emissions` |

## Layout

```text
src/core/    equations: cooling, envelope, equipment, retrofit, scenario, stock_dynamic
src/data/    input loaders (climate, envelope, building stock, internal gains, population, ...)
src/run/     grid and country calculations (cooling, stock, scenario engines, AC stock)
src/util/    paths, country boundaries, raster helpers
scripts/     entry points: run_model.py, run_scenarios_grid.py, run_baseline_grid.py,
             run_grid_vdd.py, build_inputs.py, build_refrigerant_shares.py
analysis/    post-processing 01-10 (aggregation, electricity, emissions, access, figures)
pipeline.py  runs the whole analysis in order
config/      constants, assumptions, equipment and path settings
tests/       pytest
fig/         framework figure
```

## Installation

```bash
pip install -r requirements.txt                        # Python >= 3.10
cp config/paths.example.yaml config/paths.local.yaml   # then edit the paths
```

All external locations are read from one YAML file (`src/util/paths.py`); `ADVCCR_PATHS` selects
another YAML, `ADVCCR_OUT` overrides `out_root`, `ADVCCR_RESULTS` overrides `results_root`.

| Key | Content |
|---|---|
| `out_root` | grid runs (`<scenario>/<ssp>/*.nc`, several hundred GB) and their logs |
| `results_root` (optional) | post-processing results; default `results/` in the repository |
| `climate_root` | ISIMIP3b daily climate (see Required data) |
| `gpkg` | GADM 4.1 country boundaries (level 0) |
| `rho_nc` | dry-air density on the 0.5° grid (built with `src/data/air_density.py` from GEBCO 2024) |
| `population_dir` (optional) | gridded SSP population `population_0p5_ssp*.nc` (`src/data/population.py`) |
| `ar6_dir` (optional) | AR6 Scenarios Database extracts; default `data/processed/ar6_asia` |

## Required data

Data are **not included** in this repository. The code expects them under `data/` (relative to
the repository root, `--repo-data` in the grid scripts) and at the locations in the paths YAML.
Inputs prepared for the article are available from the authors upon request.

Climate: ISIMIP3b, bias-adjusted with W5E5, daily `tas`, `huss`, `rsds` for 5 GCMs
(gfdl-esm4, ipsl-cm6a-lr, mpi-esm1-2-hr, mri-esm2-0, ukesm1-0-ll) × ssp126/245/370/585, in

```text
<climate_root>/<gcm>/<scenario>/<var>/<gcm>_r<i>i<p>p<f>f<n>_w5e5_<scenario>_<var>_global_daily_<start>_<end>.nc
```

The access analysis also reads the annual number of days with daily-maximum sWBGT ≥ 33 °C from
`<climate_root>/<gcm>/ssp*/sWBGTmax_ge33_annual_days/*.nc`.

Inputs read by the grid scripts (`scripts/run_grid_vdd.py` `_DATA_DEFAULTS`, `scripts/run_scenarios_grid.py`):

| Path under `data/` | Variables, units | Source |
|---|---|---|
| `processed/floor_area_pop.csv` | iso3, ssp, year, `pop` (persons), `floor_m2` (m²) | precomputed, Supplementary Note S2 (SSP database, Gao & O'Neill 2021 urban land, World Bank WDI) |
| `processed/internal_gains_asia.csv`, `processed/internal_gains_supplement.csv` | `LIGHTS_W.m2`, `APPLIANCES_W.m2` (W/m²) by ISO3_CODE, scenario, year | Rodrigues et al. (2026) [source link to be confirmed] |
| `raw/building_stock/asia_residential_vintage_share.csv`, `vintage_share_supplement.csv` | 2020 floor-area share by construction vintage (%) | Supplementary tables |
| `raw/envelope/u_value_by_vintage.csv` | U-values by element and vintage (W/m²K) | literature and building codes (Supplementary tables) |
| `raw/envelope/n50_by_vintage.csv`, `n50_default_by_window_u.csv` | airtightness n50 (1/h) | as above |
| `raw/envelope/shgc_fshade_by_window_u.csv`, `scenario_solar_params.csv` | SHGC, shading factor, solar parameters (–) | as above |
| `raw/envelope/vintage_envelope_proxy.csv` | proxy country per vintage | as above |
| `raw/envelope/asia_country_typology_ratios.csv`, `foong_et_al_2025_gfa.csv` | dwelling typology and height-class floor-area shares | Foong et al. (2025) [source link to be confirmed] |
| `raw/envelope/scenario_performance_levels.csv`, `scenario_diffusion.csv`, `scenario_proxy_assignment.csv`, `scenario_retrofit_overrides.csv` | envelope scenario levels, diffusion and retrofit settings | Supplementary tables |

Inputs of the AC stock model and the post-processing:

| Path under `data/` | Variables, units | Source |
|---|---|---|
| `raw/equipment/ac_penetration.csv` | AC ownership π, climate maximum, availability (–) by country, SSP, year | precomputed, Supplementary Note S5 |
| `raw/equipment/history_floor_2010_2020.csv` | residential floor area 2010–2020 (m²) | precomputed, Supplementary Note S2 |
| `raw/equipment/country_equipment.csv`, `refrigerant_technology.csv`, `refrigerant_shares.csv` | COP anchors, charge (kg), GWP, refrigerant mix | Supplementary Note S6 |
| `processed/cap_input_full.csv`, `processed/upc.csv` | floor area, population, π, cooled share c, AC units per person | `scripts/build_inputs.py` |
| `processed/mask.npz`, `processed/pop_weight.npz` | 0.5° country mask; gridded population used as within-country weights | `scripts/build_inputs.py` (GADM 4.1, gridded SSP population) |
| `processed/ar6_asia/`, `processed/emission_factors.csv` | AR6 electricity generation and CO2; emission factors (g CO2/kWh) | IIASA AR6 Scenarios Database v1.1 (Byers et al., 2022, https://doi.org/10.5281/zenodo.5886911); `analysis/03_emissions/build_ef.py` |

## Running

```bash
# grid loads for the manuscript set (11 envelopes x 24/26/28 C x 4 SSPs), one GCM
python scripts/run_model.py loads --gcms gfdl-esm4 --tag <tag>
# AC stock model (A0-A3)
python scripts/run_model.py equipment
# scenario grids directly
python scripts/run_scenarios_grid.py --out-root <out> --climate-root <climate> --gpkg <gpkg> \
       --scenarios Baseline,S1,S2,S3,S4 --ssps SSP2 --setpoints 24,26,28 --tag <tag>
# Baseline grid with stock parameters frozen at 2020
python scripts/run_baseline_grid.py --help
# whole analysis, in order
python pipeline.py list
python pipeline.py all --dry-run
```

`run_scenarios_grid.py` also takes `--years` (default `2020:2100:5`), `--countries`, `--gcms`,
`--rho-nc`, `--climate-window N` (adds `_w{N}`), `--climate-fixed-year Y` (adds `_cf{Y}`),
`--decompose-load` and input overrides for every file under Required data.

Grid output files are written to `<out_root>/<scenario>/<ssp>/` as

```text
<scenario>_<ssp>_<gcm>_<T_sp>c<w_in>g[_housing_type][_<tag>].nc     e.g. S1_ssp245_gfdl-esm4_24c12g_housing_type_<tag>.nc
```

Each file holds monthly fields on the 0.5° grid, dimensions (month_index, lat, lon), with `year` and `month` coordinates on `month_index`:

| Variable | Definition | Unit |
|---|---|---|
| `VDDwHum` | monthly VDD with the latent term | K·day |
| `VDDwoHum` | monthly VDD without the latent term | K·day |
| `DeltaHum` | Σ Δw over cooling days (with latent term) | kg/kg·day |
| `ACdaywHum`, `ACdaywoHum` | number of cooling days with / without the latent term | count (days) |
| `Qcooling` | c_Q·H·VDDwHum, total cooling load | kWh/m² |
| `QcoolingwoHum` | c_Q·H·VDDwoHum, load without the latent term | kWh/m² |
| `Qlatent` | c_Q·Λ·ΣΔw, latent part | kWh/m² |
| `Qsensible` | Qcooling − Qlatent | kWh/m² |

`Qsensible` differs slightly from `QcoolingwoHum`: days on which cooling starts only because of
humidity contribute a small negative sensible term. The humidity effect is Qcooling − QcoolingwoHum.

Post-processing (`pipeline.py`, `analysis/`) writes to `results_root`; each stage reads the
outputs of the earlier stages, and the stages from `aggregate` on read the grid runs in
`out_root`. `python pipeline.py list` shows which part of the article each stage feeds.

## Configuration

| File | Content |
|---|---|
| `config/constants.yaml` | air properties, ceiling height, n50 divisor, window-to-wall ratios, roof terms; `cooling`: set-point `t_sp` (24 °C), indoor humidity ratio `w_in` (0.012 kg/kg, ASHRAE 55), `c_q`, `f_ori`, occupant heat (total and latent by set-point) |
| `config/assumptions.yaml` | building lifetimes, renovation rates and cycles, scenario timing, retrofit shares |
| `config/equipment.yaml` | AC stock model: lifetimes, COP paths, refrigerant phase-down, leakage and recovery by level A0–A3 |
| `config/cooled_area_share.yaml` | cooled share of floor area c by country |
| `config/paths.example.yaml` | template of the paths YAML (see Installation) |

The indoor condition is part of every grid file name: `24c12g`, `26c12g` and `28c12g` are runs
with set-point 24, 26 or 28 °C and w_in = 12 g/kg. Scenarios: Current Policies = S1/A1/P0,
Pledge = S2/A2/P0, Pledge+ = S3/A3/P1, Maximum Feasible = TC/A3/P2 (envelope / AC equipment /
set-point path); S1U–S4U and TCU hold airtightness constant; Baseline freezes the 2020 envelope.

## Tests

```bash
python -m pytest
```

Without `data/`, the unit tests of the equations, loaders (on fixtures), paths and scripts run
(993 tests). Tests that read the inputs in `data/` fail with `FileNotFoundError`:
`tests/run/test_scenario_engine.py`, `test_scenario_variants.py`, `test_window_retrofit.py`,
`test_policy_delay.py`, `test_housing_axis.py`, `test_roof_solar.py`, `test_load_decomposition.py`,
`tests/data/test_floor_area_table.py` and `tests/core/test_equipment.py::test_runner_on_repository_data`.
With the data, two tests in `test_load_decomposition.py` still fail because they expect an older
error message.

## Citation and license

Please cite the article above when using this code. The code is released under the MIT License
(`LICENSE`). Third-party data used by the code (ISIMIP3b, GADM, AR6 Scenarios Database,
Rodrigues et al. internal gains, Foong et al. floor-area shares) remain under their own terms.
