from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forest_gpp.constants import RF_SC_VARIABLES, RF_SV_VARIABLES


@pytest.fixture
def synthetic_rf_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frames = []
    for site_index, site in enumerate(["SITE_A", "SITE_B"]):
        rows = 100
        x = np.tile(np.arange(10), 10) * 30.0
        y = np.repeat(np.arange(10), 10) * 30.0
        data = pd.DataFrame(
            {
                "sample_id": [f"{site}_{index:03d}" for index in range(rows)],
                "site": site,
                "_x": x,
                "_y": y,
            }
        )
        for index, variable in enumerate(RF_SC_VARIABLES + RF_SV_VARIABLES):
            data[variable] = rng.normal(site_index * 0.2, 1, rows) + x / 1000 * (index + 1) / 30
        data["gpp_value"] = (
            1000
            + 80 * data[RF_SC_VARIABLES[0]]
            + 60 * data[RF_SV_VARIABLES[0]]
            + rng.normal(0, 20, rows)
        )
        frames.append(data)
    return pd.concat(frames, ignore_index=True)
