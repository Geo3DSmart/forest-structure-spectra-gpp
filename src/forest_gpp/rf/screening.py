"""Outcome-independent checks for RF predictors across sites."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..constants import SITE_COLUMN


def screen_site_constant_features(
    frame: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
    variance_threshold: float = 1e-12,
) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Exclude predictors that are constant within any participating site.

    A variable that is constant within one site but differs among sites can act
    as a site identifier during leave-one-site-out validation. The same screened
    feature set is used in every fold and validation design for a region.
    """

    all_features = list(
        dict.fromkeys(feature for values in feature_sets.values() for feature in values)
    )
    rows: list[dict[str, object]] = []
    excluded: set[str] = set()
    sites = sorted(frame[SITE_COLUMN].astype(str).unique())
    for feature in all_features:
        constant_sites: list[str] = []
        for site, site_data in frame.groupby(SITE_COLUMN, sort=True):
            variance = float(np.var(site_data[feature].to_numpy(dtype=float)))
            if not np.isfinite(variance) or variance <= variance_threshold:
                constant_sites.append(str(site))
        if constant_sites:
            excluded.add(feature)
        rows.append(
            {
                "feature": feature,
                "n_sites": len(sites),
                "constant_sites": "|".join(constant_sites),
                "excluded": bool(constant_sites),
                "reason": "constant_within_at_least_one_site" if constant_sites else "",
            }
        )
    screened = {
        name: [feature for feature in values if feature not in excluded]
        for name, values in feature_sets.items()
    }
    empty = [name for name, values in screened.items() if not values]
    if empty:
        raise ValueError(f"Feature screening emptied model sets: {empty}")
    return screened, pd.DataFrame(rows)
