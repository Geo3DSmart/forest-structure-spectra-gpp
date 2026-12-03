from __future__ import annotations

from pathlib import Path

import pandas as pd

from forest_gpp.benchmark.gpp import validation_statistics
from forest_gpp.constants import RF_SC_VARIABLES, RF_SV_VARIABLES


def test_public_example_contains_rf_contract() -> None:
    root = Path(__file__).resolve().parents[1]
    example = pd.read_csv(root / "data" / "examples" / "harmonized_metrics_example.csv")
    required = {"sample_id", "site", "gpp_value", "_x", "_y", *RF_SC_VARIABLES, *RF_SV_VARIABLES}
    assert required.issubset(example.columns)
    assert len(example) >= 6


def test_gpp_validation_statistics_reports_pearson_and_bias() -> None:
    pairs = pd.DataFrame(
        {
            "tower_gpp": [500.0, 700.0, 1100.0, 1400.0, 1800.0, 2100.0],
            "satellite_gpp": [750.0, 950.0, 1300.0, 1650.0, 2000.0, 2150.0],
        }
    )
    stats = validation_statistics(pairs)
    assert stats["n_sites"] == 6
    assert stats["pearson_r"] > 0.95
    assert stats["pearson_p"] < 0.01
    assert stats["relative_bias_pct"] > 0
