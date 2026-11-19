"""Scenario orchestration over loaded data and an envelope registry."""

from src.core.retrofit import Performance, apply_package
from src.core.scenario import coverage_t, s2_level_weight, share_A, share_F
from src.data.config import renovation_params
from contextlib import contextmanager

from src.data.envelope import PerformanceRegistry


C_COMPONENTS = {
    "u_wall": "u_walls", "u_roof": "u_roof", "u_window": "u_windows",
    "shgc": "shgc", "f_shade": "f_shade", "n50": "n50",
}


BASE_SCENARIOS = ("S1", "S2", "S3", "S4", "TC")


def parse_scenario(name):
    """Split an engine scenario name into (base, u_only).

    A trailing "U" freezes airtightness (U-only variant); TC is the technical
    ceiling. Plain S1-S4 are the main scenarios (docs/scenarios.md).
    """
    if name in BASE_SCENARIOS:
        return name, False
    if name.endswith("U") and name[:-1] in BASE_SCENARIOS:
        return name[:-1], True
    raise ValueError(f"Unknown engine scenario {name!r}; expected "
                     f"{', '.join(BASE_SCENARIOS)} with optional 'U' suffix.")


def interpolate(vectors, weights):
    """Interpolate raw properties, before deriving any heat coefficients."""
    return Performance(*(sum(weight * vector[i] for vector, weight in zip(vectors, weights))
                         for i in range(len(Performance._fields))))


class ScenarioEngine:
    def __init__(self, iso3, scenario, data, vintage_table, latest_table, *,
                 latest_country_table=None):
        base, u_only = parse_scenario(scenario)
        self.iso3, self.scenario, self.data = iso3, base, data
        self.label, self.u_only = scenario, u_only
        self.table, self.regime, self.zone, self.proxy, self.landed = data.assignment(iso3)
        self.registry = PerformanceRegistry()
        self.u_floor = float(latest_table.loc[latest_table.iso3.eq(iso3)].iloc[0].u_floor)
        # Stock proxies may supply floor U, but only own-country latest values
        # bound the scenario levels. An empty own-country table means no clamp.
        own_latest = latest_table if latest_country_table is None else latest_country_table
        matches = own_latest.loc[own_latest.iso3.eq(iso3)]
        self.c_level_clamps = {}
        self._current = {}
        for ht in ("single", "multi"):
            raw = data.level(iso3, "C", ht, self.u_floor)
            changes = {}
            if not matches.empty:
                latest = matches.iloc[0]
                for component, column in C_COMPONENTS.items():
                    before, limit = getattr(raw, component), float(latest[column])
                    if limit < before:
                        changes[component] = {"raw": before, "effective": limit}
            self.c_level_clamps[ht] = changes
            self._current[ht] = raw._replace(**{
                name: change["effective"] for name, change in changes.items()
            })
        self.original = {}
        alpha = float(data.solar.loc[(self.regime, "stock"), "alpha_roof"])
        for row in vintage_table.loc[vintage_table.iso3.eq(iso3)].itertuples():
            self.original[row.vintage] = self.registry.register(Performance(
                row.u_walls, row.u_roof, row.u_windows, row.u_floor,
                row.shgc, row.f_shade, row.n50, alpha))
        self.rationale = ("Policy coverage unverified; only performance levels inherited."
                          if self.proxy else "Direct country scenario assignment.")

    def level(self, level, ht):
        current = self._current[ht]
        if level == "C":
            return current
        raw = self.data.level(self.iso3, level, ht, self.u_floor)
        if level in ("P", "A", "F"):
            return raw._replace(**{
                name: min(getattr(raw, name), getattr(current, name))
                for name in C_COMPONENTS
            })
        return raw

    def transition_scenario(self, year):
        """Resolve TC timing by transition end year; U-only stays orthogonal."""
        if self.scenario == "TC":
            settings = self.data.renovation["scenarios"]["TC"]
            if year <= settings["start_year"]:
                return settings["before"]
        return self.scenario

    def renovation_parameters(self, year):
        """TC/TCU stock parameters, including the S1 avoided-demolition rule."""
        scenario = self.transition_scenario(year)
        settings = self.data.renovation
        rate_scenario = settings["scenario_params"][scenario]
        rr, alpha = renovation_params({"renovation": settings}, rate_scenario, self.iso3)
        return rr, alpha, rate_scenario == "Baseline"

    def coverage(self, year, ht):
        if self.transition_scenario(year) in ("S3", "S4", "TC"):
            return 1.0
        key = "proxy" if self.proxy else self.table
        config = self.data.settings["coverage"][key]
        if "by_type" in config:
            return coverage_t(year, float(config["by_type"][ht]))
        return coverage_t(year, **{k: v for k, v in config.items() if k != "rationale"})

    def s2_target(self, year, ht, *, no_policy=False):
        policy, horizon = None, 2035.0
        if not self.proxy and not no_policy:
            row = self.data.diffusion.loc[self.table]
            horizon = float(row.horizon)
            if row.policy_year == row.policy_year:  # CSV blank is NaN.
                policy = float(row.policy_year)
        weights = s2_level_weight(year, policy, horizon)
        current = self.level("C", ht)
        policy_level = self.level("P", ht) if policy is not None else current
        return interpolate((current, policy_level, self.level("A", ht)), weights)

    def new_build(self, year, ht):
        """Return (share, pid) cohorts; coverage affects construction only.

        Existing renovation rates govern physical flows independently of
        code coverage, as in the approved stock-balance specification.
        After its start year TC builds everything at F. U-only variants cap airtightness
        at the current-practice (C) n50, keeping worse uncovered values.
        """
        if self.transition_scenario(year) == "TC":
            cohorts = [(1.0, self.level("F", ht))]
        else:
            cohorts = self._new_build_cohorts(year, ht)
        if self.u_only:
            floor_n50 = self.level("C", ht).n50
            cohorts = [(share, vector._replace(n50=max(vector.n50, floor_n50)))
                       for share, vector in cohorts]
        result = {}
        for share, vector in cohorts:
            if share > 0:
                pid = self.registry.register(vector)
                result[pid] = result.get(pid, 0.0) + share
        return [(share, pid) for pid, share in result.items()]

    def _new_build_cohorts(self, year, ht):
        """S1-S4 new-build (share, vector) cohorts (docs/scenarios.md rules)."""
        current = self.level("C", ht)
        uncovered = current
        if self.table == "IND":
            uncovered = self.data.level(self.iso3, "C", ht, self.u_floor)._replace(
                **self.data.settings["uncovered"]["IND"])
        elif self.table == "ASEAN5" and (ht == "single" or self.landed):
            uncovered = self.data.level(self.iso3, "C", ht, self.u_floor)
        covered = [(1.0, current)]
        if self.transition_scenario(year) != "S1":
            covered = [(1.0, self.s2_target(year, ht))]
            if self.iso3 == "SGP" and year >= float(self.data.diffusion.loc["SGP", "policy_year"]):
                fraction = float(self.data.settings["sgp_advanced_share"])
                covered = [(fraction, self.level("A", ht)),
                           (1.0 - fraction, self.s2_target(year, ht, no_policy=True))]
        coverage = self.coverage(year, ht)
        cohorts = [(coverage * share, vector) for share, vector in covered]
        cohorts.append((1.0 - coverage, uncovered))
        if self.scenario in ("S3", "S4"):
            advanced = share_A(year)
            cohorts = [(share * (1.0 - advanced), vector) for share, vector in cohorts]
            cohorts.append((advanced, self.level("A", ht)))
        if self.scenario == "S4":
            frontier = share_F(year)
            cohorts = [(share * (1.0 - frontier), vector) for share, vector in cohorts]
            cohorts.append((frontier, self.level("F", ht)))
        return cohorts

    def retrofit(self, pid, year, ht):
        before = self.registry[pid]
        if self.transition_scenario(year) == "TC":
            # Physical ceiling: every component to F, no package, wall or
            # airtightness reach limits, also in cooling-dominated countries.
            after = apply_package(before, self.level("F", ht), "P3", ht, {})
        else:
            after = self._retrofit_s(before, year, ht)
        if self.u_only:
            after = after._replace(n50=before.n50)
        return self.registry.register(after)

    def _retrofit_s(self, before, year, ht):
        """S1-S4 retrofit (docs/scenarios.md rules plus the optional n50 switch)."""
        if self.transition_scenario(year) == "S1":
            package, target = "P1", self.level("C", ht)
        elif self.scenario == "S2":
            package = self.data.settings["s2_packages"].get(self.iso3, "P2")
            target = self.s2_target(year, ht)
        else:
            package = "P2" if self.regime == "cooling_dominated" else "P3"
            target = self.level("A" if self.scenario == "S3" else "F", ht)
        overrides = {
            "cooling_dominated": self.regime == "cooling_dominated",
            "internal_wall_mf": float(self.data.overrides.loc[("internal_wall_mf", self.zone), "value"]),
        }
        kind = "detached" if ht == "single" else "apartment"
        if self.iso3 == "JPN":
            overrides["n50_cap"] = float(self.data.overrides.loc[("retrofit_n50_cap_jpn", kind), "value"])
        switched = self.data.settings.get("cooling_dominated_n50_retrofit") or []
        if package == "P2" and self.regime == "cooling_dominated" and self.scenario in switched:
            package = "P2N"
            overrides["n50_cap"] = float(self.data.overrides.loc[("retrofit_n50_cap_cooling", kind), "value"])
        return apply_package(before, target, package, ht, overrides)


# Policy-delay variants: "<base>D" runs the base scenario with
# every policy start moved DELAY_YEARS later. Until base_year + DELAY_YEARS the
# stock follows S1 (Current Policies: new build, retrofit and renovation
# rates); afterwards the base scenario's rules are evaluated at year -
# DELAY_YEARS, so each policy step lands DELAY_YEARS later than on time.
DELAY_YEARS = 10
DELAYED_SCENARIOS = {"S2D": "S2", "S3D": "S3", "S4D": "S4", "TCD": "TC"}


def split_delay(name):
    """Return (engine base name, delay years) for a grid scenario name."""
    if name in DELAYED_SCENARIOS:
        return DELAYED_SCENARIOS[name], DELAY_YEARS
    return name, 0


class DelayedScenarioEngine(ScenarioEngine):
    """ScenarioEngine whose policy timing is shifted by `delay` years."""

    def __init__(self, iso3, scenario, data, vintage_table, latest_table, *,
                 latest_country_table=None, delay=DELAY_YEARS, base_year=2020):
        super().__init__(iso3, scenario, data, vintage_table, latest_table,
                         latest_country_table=latest_country_table)
        self.delay, self.base_year = int(delay), int(base_year)
        self.label = f"{scenario}D"
        self._phase_open = False

    @contextmanager
    def _phase(self, year):
        if self._phase_open:  # nested call: year already shifted
            yield year
            return
        target = self.scenario
        if year - self.delay <= self.base_year:
            self.scenario, shifted = "S1", year
        else:
            shifted = year - self.delay
        self._phase_open = True
        try:
            yield shifted
        finally:
            self.scenario, self._phase_open = target, False

    def transition_scenario(self, year):
        with self._phase(year) as y:
            return super().transition_scenario(y)

    def renovation_parameters(self, year):
        with self._phase(year) as y:
            return super().renovation_parameters(y)

    def new_build(self, year, ht):
        with self._phase(year) as y:
            return super().new_build(y, ht)

    def retrofit(self, pid, year, ht):
        with self._phase(year) as y:
            return super().retrofit(pid, y, ht)


# Window-only retrofit variants; construction follows the base.
WINDOW_SCENARIOS = {
    "S3W": ("S3", "W"), "S4W": ("S4", "W"),
    "S3WN": ("S3", "WN"), "S4WN": ("S4", "WN"),
}


def split_window(name):
    """Return (engine base name, window mode) for a grid scenario name."""
    return WINDOW_SCENARIOS.get(name, (name, None))


def engine_base(name):
    """Resolve delay and window variants for scenario parameter lookups."""
    return split_window(split_delay(name)[0])[0]


class WindowRetrofitEngine(ScenarioEngine):
    """Base construction with P1 retrofits and optional partial airtightness."""

    def __init__(self, iso3, scenario, data, vintage_table, latest_table, *,
                 mode, n50_share=None, latest_country_table=None):
        if scenario not in ("S3", "S4") or mode not in ("W", "WN"):
            raise ValueError("Window retrofits require S3/S4 and W/WN mode.")
        share = float(data.settings["retrofit_window_n50_share"]
                      if n50_share is None else n50_share)
        if not 0 <= share <= 1:
            raise ValueError("Window retrofit n50 share must be between 0 and 1.")
        super().__init__(iso3, scenario, data, vintage_table, latest_table,
                         latest_country_table=latest_country_table)
        self.mode, self.n50_share = mode, share
        self.label = f"{scenario}{mode}"

    def _retrofit_s(self, before, year, ht):
        full = super()._retrofit_s(before, year, ht)
        # P1 components share the base target and have no wall/n50 overrides.
        after = before._replace(u_window=full.u_window, shgc=full.shgc,
                                f_shade=full.f_shade)
        if self.mode == "WN":
            after = after._replace(n50=before.n50 + self.n50_share * (full.n50 - before.n50))
        return after


def make_engine(iso3, scenario, data, vintage_table, latest_table, *,
                latest_country_table=None):
    """Build the engine for a grid scenario name, including delay and window variants."""
    base, mode = split_window(scenario)
    if mode:
        return WindowRetrofitEngine(iso3, base, data, vintage_table, latest_table,
                                    latest_country_table=latest_country_table, mode=mode)
    base, delay = split_delay(scenario)
    if delay:
        return DelayedScenarioEngine(iso3, base, data, vintage_table, latest_table,
                                     latest_country_table=latest_country_table, delay=delay)
    return ScenarioEngine(iso3, scenario, data, vintage_table, latest_table,
                          latest_country_table=latest_country_table)
