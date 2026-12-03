from __future__ import annotations

import numpy as np
import pandas as pd

from forest_gpp.meta.random_effects import benjamini_hochberg, pool_path


def test_modified_knapp_hartung_pooling() -> None:
    frame = pd.DataFrame(
        {
            "estimate": [0.20, 0.25, 0.18, 0.31, 0.22, 0.27],
            "se": [0.05, 0.06, 0.05, 0.07, 0.04, 0.06],
        }
    )
    result = pool_path(frame)
    assert result["k"] == 6
    assert result["ci_low"] < result["pooled_beta"] < result["ci_high"]
    assert result["tau2_reml"] >= 0


def test_bh_adjustment_is_monotonic_in_rank() -> None:
    p_values = pd.Series([0.01, 0.04, 0.03, np.nan])
    adjusted = benjamini_hochberg(p_values)
    ranked = pd.DataFrame({"p": p_values, "q": adjusted}).dropna().sort_values("p")
    assert np.all(np.diff(ranked["q"]) >= -1e-12)
    assert adjusted.dropna().between(0, 1).all()
