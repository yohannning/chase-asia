"""Append optional inputs without silently replacing existing observations."""

import pandas as pd


def append_supplement(main, supplement, keys):
    """Reject duplicate keys before filtering or interpolation; retain schema."""
    result = pd.concat([main, supplement[main.columns]], ignore_index=True)
    duplicates = result.duplicated(keys, keep=False)
    if duplicates.any():
        raise ValueError(
            f"Duplicate supplement keys {keys}: "
            f"{result.loc[duplicates, keys].head(10).to_dict('records')}"
        )
    return result
