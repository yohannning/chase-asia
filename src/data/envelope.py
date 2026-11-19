"""Harmonize envelope properties using docs/envelope.md section 1.

CSV paths are supplied by the caller. Missing components remain NaN.
Lookups requiring an absent window U-value remain NaN and are flagged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import pandas as pd


_VINTAGES = ("before1970", "1970s", "1980s", "1990s", "2000s", "2010s")
_COMPONENTS = ("walls", "roof", "floor", "windows", "envelope")
_COLUMNS = [
    "iso3", "vintage",
    "u_walls", "u_roof", "u_floor", "u_windows", "u_envelope",
    "n50", "shgc", "f_shade", "assumption_flag",
]


def _year(text: str) -> bool:
    return len(text) == 4 and text.isascii() and text.isdigit()


def _is_date(label: str) -> bool:
    return (
        len(label) == 7
        and _year(label[:4])
        and label[4] == "-"
        and label[5:].isascii()
        and label[5:].isdigit()
    )


def _band_interval(vintage: str) -> tuple[float, float]:
    """Parse a raw band; dates have a provisional infinite endpoint."""
    if not isinstance(vintage, str):
        raise ValueError(f"Unparseable band: {vintage!r}")

    if vintage == "all":
        return -math.inf, math.inf

    if vintage.startswith("pre-") and _year(vintage[4:]):
        return -math.inf, float(vintage[4:])

    if vintage.endswith("+") and _year(vintage[:-1]):
        return float(vintage[:-1]), math.inf

    if _is_date(vintage):
        month = int(vintage[5:])
        if 1 <= month <= 12:
            return int(vintage[:4]) + (month - 1) / 12, math.inf

    parts = vintage.split("-")
    if len(parts) == 2 and all(_year(part) for part in parts):
        start, end = map(int, parts)
        if start <= end:
            return float(start), float(end + 1)

    raise ValueError(f"Unparseable band: {vintage!r}")


def _series_intervals(labels: list[str]) -> list[tuple[float, float]]:
    """Return intervals sorted by start, chaining date-band endpoints.

    Explicit pre/range/plus endpoints are retained. Date labels cannot
    be mixed with those forms within one series.
    """
    parsed = sorted(
        ((_band_interval(label), _is_date(label)) for label in labels),
        key=lambda item: item[0][0],
    )
    if not parsed:
        return []

    date_count = sum(is_date for _, is_date in parsed)
    if date_count not in (0, len(parsed)):
        raise ValueError("Cannot mix date and non-date bands in one series.")

    intervals = [interval for interval, _ in parsed]
    starts = [start for start, _ in intervals]
    if len(set(starts)) != len(starts):
        raise ValueError("Series contains duplicate band starts.")

    if date_count:
        return [
            (start, starts[i + 1] if i + 1 < len(starts) else math.inf)
            for i, start in enumerate(starts)
        ]

    # Source tables sometimes label consecutive bands with a shared boundary
    # year (e.g. China '2015-2018' followed by '2018+'). Chain each nominal
    # end to the next band's start so bands partition the timeline.
    chained = [
        (start, min(end, intervals[i + 1][0]) if i + 1 < len(intervals) else end)
        for i, (start, end) in enumerate(intervals)
    ]
    if any(start >= end for start, end in chained):
        raise ValueError("Series contains overlapping bands.")
    return chained


def model_vintage_interval(v: str) -> tuple[float, float]:
    """Return the finite model interval for before1970 or a decade."""
    if v == "before1970":
        return 1900.0, 1970.0
    if (
        isinstance(v, str)
        and len(v) == 5
        and v.endswith("0s")
        and _year(v[:4])
    ):
        start = float(v[:4])
        return start, start + 10
    raise ValueError(f"Unparseable model vintage: {v!r}")


def harmonize_series(
    bands: list[tuple[str, float, int]],
    v: str,
) -> tuple[float, int]:
    """Overlap-weight a series, extending its first and last values.

    Only contributing bands propagate flags. Backward extension always
    flags the result; forward extension does not introduce a new flag.
    """
    model_start, model_end = model_vintage_interval(v)
    if not bands:
        raise ValueError("Cannot harmonize an empty series.")

    ordered = sorted(bands, key=lambda band: _band_interval(band[0])[0])
    intervals = _series_intervals([label for label, _, _ in ordered])
    flag = int(model_start < intervals[0][0])

    weighted: list[float] = []
    weights: list[float] = []
    for i, ((start, end), (_, value, band_flag)) in enumerate(
        zip(intervals, ordered)
    ):
        if i == 0:
            start = -math.inf
        if i == len(intervals) - 1:
            end = math.inf

        overlap = min(model_end, end) - max(model_start, start)
        if overlap > 0:
            weights.append(overlap)
            weighted.append(float(value) * overlap)
            flag = max(flag, int(bool(band_flag)))

    total = math.fsum(weights)
    if total == 0:
        raise ValueError(f"No bands overlap model vintage {v!r}.")
    return math.fsum(weighted) / total, flag


def _bands(
    frame: pd.DataFrame,
    value_column: str,
) -> list[tuple[str, float, int]]:
    """Extract populated values and optional source flags."""
    populated = frame.dropna(subset=[value_column])
    flags = (
        populated["assumption_flag"].fillna(0)
        if "assumption_flag" in populated
        else [0] * len(populated)
    )
    return [
        (label, float(value), int(flag))
        for label, value, flag in zip(
            populated["vintage"], populated[value_column], flags
        )
    ]


def _lookup(
    table: pd.DataFrame,
    window_u: float,
    columns: tuple[str, ...],
) -> tuple[list[float], int]:
    """Match exactly one lower-inclusive, upper-exclusive lookup row."""
    if math.isnan(window_u):
        return [math.nan] * len(columns), 1

    lower = table["window_u_min"]
    upper = table["window_u_max"]
    matches = table.loc[
        (lower.isna() | lower.le(window_u))
        & (upper.isna() | upper.gt(window_u))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one lookup row for window U={window_u}; "
            f"found {len(matches)}."
        )

    row = matches.iloc[0]
    source_flag = row.get("assumption_flag", 0)
    flag = 0 if pd.isna(source_flag) else int(bool(source_flag))
    return [float(row[column]) for column in columns], flag


def envelope_by_vintage(
    u_csv: str,
    n50_csv: str,
    shgc_csv: str,
    n50_default_csv: str,
    vintages: tuple[str, ...] = _VINTAGES,
    iso3: str | list[str] | None = None,
) -> pd.DataFrame:
    """Return tidy country/vintage envelope properties.

    Paths may also be filesystem path objects accepted by pandas.
    Countries are sorted; vintages retain caller order. Country filters
    accept one ISO3 code or a list and reject unknown entries.
    """
    u_raw = pd.read_csv(u_csv)
    n50_raw = pd.read_csv(n50_csv)
    shgc_table = pd.read_csv(shgc_csv)
    default_table = pd.read_csv(n50_default_csv)

    vintages = tuple(vintages)
    for vintage in vintages:
        model_vintage_interval(vintage)

    available = set(u_raw["iso3"].dropna())
    if iso3 is None:
        countries = sorted(available)
    else:
        selected = [iso3] if isinstance(iso3, str) else list(iso3)
        unknown = sorted(set(selected) - available)
        if unknown:
            raise ValueError(f"Unknown iso3 entries: {', '.join(unknown)}.")
        countries = sorted(set(selected))

    rows: list[dict[str, str | float | int]] = []
    for country in countries:
        country_u = u_raw.loc[u_raw["iso3"].eq(country)]
        component_bands = {
            component: _bands(
                country_u.loc[country_u["component"].eq(component)],
                "u_value_w_m2k",
            )
            for component in _COMPONENTS
        }
        country_n50 = n50_raw.loc[n50_raw["iso3"].eq(country)]
        n50_bands = _bands(country_n50, "n50_ach")

        for vintage in vintages:
            row: dict[str, str | float | int] = {
                "iso3": country,
                "vintage": vintage,
            }
            flag = 0
            for component, bands in component_bands.items():
                value = math.nan
                if bands:
                    value, component_flag = harmonize_series(bands, vintage)
                    flag = max(flag, component_flag)
                row[f"u_{component}"] = value

            window_u = float(row["u_windows"])
            if not country_n50.empty:
                n50, n50_flag = harmonize_series(n50_bands, vintage)
            else:
                values, _ = _lookup(default_table, window_u, ("n50_ach",))
                n50, n50_flag = values[0], 1

            solar, solar_flag = _lookup(
                shgc_table, window_u, ("shgc", "f_shade")
            )
            row.update(
                n50=n50,
                shgc=solar[0],
                f_shade=solar[1],
                assumption_flag=max(flag, n50_flag, solar_flag),
            )
            rows.append(row)

    return pd.DataFrame(rows, columns=_COLUMNS)


def _latest_band(
    bands: list[tuple[str, float, int]],
) -> tuple[float, int]:
    """Select the populated band with the latest interval start."""
    if not bands:
        raise ValueError("Cannot select a latest value from an empty series.")
    ordered = sorted(bands, key=lambda band: _band_interval(band[0])[0])
    _series_intervals([label for label, _, _ in ordered])
    _, value, flag = ordered[-1]
    return value, int(bool(flag))


def latest_code_performance(
    u_csv: str,
    n50_csv: str,
    shgc_csv: str,
    n50_default_csv: str,
    iso3: str | list[str] | None = None,
) -> pd.DataFrame:
    """Return country-level latest populated code values per section 2.

    Each component and observed n50 series is selected independently.
    Solar properties and default n50 use the selected window U-value.
    """
    u_raw = pd.read_csv(u_csv)
    n50_raw = pd.read_csv(n50_csv)
    shgc_table = pd.read_csv(shgc_csv)
    default_table = pd.read_csv(n50_default_csv)

    available = set(u_raw["iso3"].dropna())
    if iso3 is None:
        countries = sorted(available)
    else:
        selected = [iso3] if isinstance(iso3, str) else list(iso3)
        unknown = sorted(set(selected) - available)
        if unknown:
            raise ValueError(f"Unknown iso3 entries: {', '.join(unknown)}.")
        countries = sorted(set(selected))

    rows: list[dict[str, str | float | int]] = []
    for country in countries:
        country_u = u_raw.loc[u_raw["iso3"].eq(country)]
        row: dict[str, str | float | int] = {"iso3": country}
        flag = 0

        for component in _COMPONENTS:
            bands = _bands(
                country_u.loc[country_u["component"].eq(component)],
                "u_value_w_m2k",
            )
            value = math.nan
            if bands:
                value, component_flag = _latest_band(bands)
                flag = max(flag, component_flag)
            row[f"u_{component}"] = value

        window_u = float(row["u_windows"])
        country_n50 = n50_raw.loc[n50_raw["iso3"].eq(country)]
        if not country_n50.empty:
            n50_bands = _bands(country_n50, "n50_ach")
            if not n50_bands:
                raise ValueError(f"No populated n50 bands for iso3 {country!r}.")
            n50, n50_flag = _latest_band(n50_bands)
        else:
            values, _ = _lookup(default_table, window_u, ("n50_ach",))
            n50, n50_flag = values[0], 1

        solar, solar_flag = _lookup(
            shgc_table, window_u, ("shgc", "f_shade")
        )
        row.update(
            n50=n50,
            shgc=solar[0],
            f_shade=solar[1],
            assumption_flag=max(flag, n50_flag, solar_flag),
        )
        rows.append(row)

    return pd.DataFrame(
        rows, columns=[column for column in _COLUMNS if column != "vintage"]
    )


def performance_for_state(
    vintage_table: pd.DataFrame,
    latest_table: pd.DataFrame,
    iso3: str,
    v: str,
    rv: str,
    ht: str | None = None,
) -> pd.Series:
    """Assign vintage/latest performance; ht is reserved for future overrides."""
    if rv == "original":
        matches = vintage_table.loc[
            vintage_table["iso3"].eq(iso3)
            & vintage_table["vintage"].eq(v)
        ]
        if matches.empty:
            raise KeyError(
                f"No vintage performance for iso3 {iso3!r}, vintage {v!r}."
            )
    else:
        matches = latest_table.loc[latest_table["iso3"].eq(iso3)]
        if matches.empty:
            raise KeyError(f"No latest code performance for iso3 {iso3!r}.")

    columns = [
        column for column in _COLUMNS if column not in ("iso3", "vintage")
    ]
    return matches.iloc[0].loc[columns].copy()


def load_foong_shares(
    csv_path: str,
    height: str = "Gross",
    iso3: str | list[str] | None = None,
) -> pd.DataFrame:
    """Normalize Foong GFA by country; missing/zero totals use uniform shares.

    Missing classes receive zero weight and set assumption_flag. Requested
    countries absent at the selected height receive uniform, flagged shares.
    """
    if height not in ("Gross", "Net"):
        raise ValueError("height must be Gross or Net.")
    raw = pd.read_csv(csv_path)
    selected = (
        raw["Country"].dropna().tolist() if iso3 is None
        else [iso3] if isinstance(iso3, str) else list(iso3)
    )
    classes = ("Low", "Mid", "High")
    columns = ["iso3", "low_share", "mid_share", "high_share", "assumption_flag"]
    raw = raw.loc[raw["Height"].eq(height)]
    rows = []
    for country in sorted(set(selected)):
        frame = raw.loc[raw["Country"].eq(country)]
        if not frame["Type"].isin(classes).all():
            raise ValueError(f"Unknown Foong Type for iso3 {country!r}.")
        if frame["Type"].duplicated().any():
            raise ValueError(f"Duplicate height shares for iso3 {country!r}.")
        values = pd.to_numeric(frame.set_index("Type")["Value"], errors="raise")
        if any(not math.isfinite(v) or v < 0.0 for v in values):
            raise ValueError("Height weights must be finite and nonnegative.")
        weights = values.reindex(classes, fill_value=0.0).tolist()
        total = math.fsum(weights)
        flag = int(len(frame) != 3 or total == 0.0)
        shares = [w / total for w in weights] if total else [1.0 / 3.0] * 3
        rows.append(dict(zip(columns, [country, *shares, flag])))
    return pd.DataFrame(rows, columns=columns)


def housing_type_shares(foong_csv: str, iso3: str) -> dict[str, float]:
    """Return Gross 2020 floor-area shares: low=single, mid+high=multi."""
    row = load_foong_shares(foong_csv, iso3=iso3).iloc[0]
    return {"single": float(row.low_share),
            "multi": float(row.mid_share + row.high_share)}


def country_component_ratios(
    typology_csv: str,
    foong_csv: str,
    wwr_by_class: Mapping[str, float],
    height: str = "Gross",
    iso3: str | list[str] | None = None,
    by_type: bool = False,
) -> pd.DataFrame:
    """Aggregate component areas per floor area using Foong GFA shares.

    Missing typologies renormalize the remaining shares and set the flag.
    Zero remaining weight uses uniform shares over available typologies.
    Country filters reject countries absent from the typology table.
    by_type normalizes within single/multi and adds housing_type/type_share.
    """
    geometry = pd.read_csv(typology_csv)
    classes = {"low-rise": "low", "mid-rise": "mid", "high-rise": "high"}
    wwr = {}
    for name in classes.values():
        if name not in wwr_by_class:
            raise ValueError(f"Missing WWR for class {name!r}.")
        value = float(wwr_by_class[name])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"WWR for {name!r} must be between 0 and 1.")
        wwr[name] = value

    available = set(geometry["country"].dropna())
    selected = (
        available if iso3 is None
        else [iso3] if isinstance(iso3, str) else list(iso3)
    )
    unknown = sorted(set(selected) - available)
    if unknown:
        raise ValueError(f"Unknown iso3 entries: {', '.join(unknown)}.")
    countries = sorted(set(selected))
    shares = load_foong_shares(foong_csv, height, countries).set_index("iso3")
    columns = [
        "iso3", "r_wall", "r_win", "r_roof_floor", "wall_ratio",
        "assumption_flag",
    ]
    if by_type:
        columns += ["housing_type", "type_share"]
    rows = []
    for country in countries:
        frame = geometry.loc[geometry["country"].eq(country)]
        if not frame["typology"].isin(classes).all():
            raise ValueError(f"Unknown typology for iso3 {country!r}.")
        if frame["typology"].duplicated().any():
            raise ValueError(f"Duplicate typologies for iso3 {country!r}.")
        walls = frame["wall_ratio"].astype(float).tolist()
        floors = frame["floor_ratio"].astype(float).tolist()
        if any(not math.isfinite(v) or v <= 0.0 for v in walls):
            raise ValueError("wall_ratio must be finite and positive.")
        if any(not math.isfinite(v) or v < 1.0 for v in floors):
            raise ValueError("floor_ratio must be finite and at least 1.")

        groups = [(None, frame, 1.0)]
        if by_type:
            source = shares.loc[country]
            single = frame.loc[frame["typology"].eq("low-rise")]
            multi = frame.loc[frame["typology"].isin(["mid-rise", "high-rise"])]
            if country in {"BTN", "LAO", "TLS"}:
                multi = frame.loc[frame["typology"].eq("mid-rise")]
            if country == "MDV":
                multi = single
            groups = [
                ("single", single, float(source.low_share)),
                ("multi", multi, float(source.mid_share + source.high_share)),
            ]
        for ht, group, type_share in groups:
            if group.empty:
                raise ValueError(f"No {ht} geometry for iso3 {country!r}.")
            names = group["typology"].map(classes).tolist()
            walls = group["wall_ratio"].astype(float).tolist()
            floors = group["floor_ratio"].astype(float).tolist()
            source = shares.loc[country]
            weights = [float(source[f"{name}_share"]) for name in names]
            total = math.fsum(weights)
            expected = 3 if not by_type else (1 if ht == "single" else 2)
            flag = int(bool(source["assumption_flag"]) or len(group) != expected)
            if total == 0.0:
                weights = [1.0 / len(group)] * len(group)
                flag = 1
            else:
                weights = [weight / total for weight in weights]
            windows = [wwr[name] for name in names]
            row = {
                "iso3": country,
                "r_wall": math.fsum(
                    s * (1.0 - w) * wall
                    for s, w, wall in zip(weights, windows, walls)
                ),
                "r_win": math.fsum(
                    s * w * wall for s, w, wall in zip(weights, windows, walls)
                ),
                "r_roof_floor": math.fsum(
                    s / floor for s, floor in zip(weights, floors)
                ),
                "wall_ratio": math.fsum(
                    s * wall for s, wall in zip(weights, walls)
                ),
                "assumption_flag": flag,
            }
            if by_type:
                row.update(housing_type=ht, type_share=type_share)
            rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def load_alpha_roof(csv_path: str) -> dict[tuple[str, str], float]:
    """Load roof absorptivity by (regime, level) from a caller-supplied CSV."""
    table = pd.read_csv(csv_path, usecols=["regime", "level", "alpha_roof"])
    if table.empty or table[["regime", "level"]].isna().any().any():
        raise ValueError("Roof solar parameters require regime and level.")
    if table.duplicated(["regime", "level"]).any():
        raise ValueError("Duplicate roof solar (regime, level) entries.")
    values = pd.to_numeric(table["alpha_roof"], errors="raise")
    if not values.between(0.0, 1.0).all():
        raise ValueError("alpha_roof must satisfy 0 <= alpha_roof <= 1.")
    return {
        (regime, level): float(value)
        for regime, level, value in zip(table["regime"], table["level"], values)
    }


class PerformanceRegistry:
    """Deduplicate immutable vectors at 1e-6; preserve first registered values."""

    def __init__(self):
        self._ids = {}
        self._values = {}

    def register(self, vector):
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Performance properties must be finite.")
        key = tuple(round(value, 6) for value in vector)
        if key not in self._ids:
            pid = f"p{len(self._ids)}"
            self._ids[key] = pid
            self._values[pid] = vector
        return self._ids[key]

    def __getitem__(self, pid):
        return self._values[pid]

    def performance(self, pid):
        """Adapt the scalar vector to the existing envelope column names."""
        values = self[pid]._asdict()
        values["u_walls"] = values.pop("u_wall")
        values["u_windows"] = values.pop("u_window")
        return values
