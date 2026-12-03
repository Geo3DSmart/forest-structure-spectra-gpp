from __future__ import annotations

import numpy as np
import pandas as pd

from forest_gpp.constants import RF_FEATURE_SETS
from forest_gpp.rf.comparison import additive_variance_partition
from forest_gpp.rf.model import RFConfig
from forest_gpp.rf.splits import balanced_group_folds, spatial_block_labels
from forest_gpp.rf.validation import geographic_transfer, summarize_cv, within_site_cv


def test_spatial_blocks_never_cross_train_and_test(synthetic_rf_data: pd.DataFrame) -> None:
    site = synthetic_rf_data.loc[synthetic_rf_data["site"] == "SITE_A"].reset_index(drop=True)
    labels, _, _ = spatial_block_labels(site, 60, layout=1, seed=42)
    for train, test in balanced_group_folds(labels, n_splits=5, seed=42):
        assert set(labels[train]).isdisjoint(labels[test])


def test_variance_partition_is_additive() -> None:
    metrics = pd.DataFrame(
        {
            "site": ["A", "A", "A"],
            "model": ["SC", "SV", "SC+SV"],
            "r2": [0.6, 0.5, 0.8],
        }
    )
    result = additive_variance_partition(metrics).iloc[0]
    assert np.isclose(result.unique_sc + result.unique_sv + result.shared_sc_sv, result.r2_combined)
    assert result.effective_site


def test_repeated_variance_partition_averages_across_repeats() -> None:
    metrics = pd.DataFrame(
        {
            "site": ["A"] * 6,
            "repeat": [0, 0, 0, 1, 1, 1],
            "model": ["SC", "SV", "SC+SV", "SC", "SV", "SC+SV"],
            "r2": [0.6, 0.5, 0.8, 0.62, 0.52, 0.82],
        }
    )
    result = additive_variance_partition(metrics).iloc[0]
    assert result.n_repeats == 2
    assert np.isclose(result.r2_combined, 0.81)
    assert np.isclose(result.unique_sc + result.unique_sv + result.shared_sc_sv, result.r2_combined)
    assert result.shared_sc_sv_sd >= 0


def test_rf_validation_and_transfer_smoke(synthetic_rf_data: pd.DataFrame) -> None:
    config = RFConfig(n_estimators=12, max_depth=5, min_samples_leaf=2, n_jobs=1)
    feature_sets = {name: values[:2] for name, values in RF_FEATURE_SETS.items()}
    fold, repeat, _, _ = within_site_cv(
        synthetic_rf_data,
        feature_sets,
        config,
        validation="spatial",
        folds=5,
        repeats=2,
        block_size_m=60,
    )
    summary = summarize_cv(repeat)
    assert len(fold) == 2 * 2 * 3 * 5
    assert len(summary) == 2 * 3
    transfer, predictions = geographic_transfer(synthetic_rf_data, feature_sets, config)
    assert len(transfer) == 2 * 3
    assert len(predictions) == len(synthetic_rf_data) * 3
