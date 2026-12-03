"""Prespecified shuffled-CV comparison and additive variance partitioning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..constants import SITE_COLUMN, TARGET
from ..metrics import regression_metrics
from .model import RFConfig, make_random_forest
from .splits import random_folds, stable_seed


def shuffled_model_comparison(
    frame: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
    config: RFConfig,
    n_splits: int = 5,
    repeats: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use the same prespecified shuffled partition(s) for all three models."""

    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for site, site_data in frame.groupby(SITE_COLUMN, sort=True):
        site_data = site_data.reset_index(drop=True)
        for repeat in range(repeats):
            fold_seed = (
                config.random_state
                if repeats == 1
                else stable_seed(site, "random_partition", repeat, base=config.random_state)
            )
            folds = random_folds(len(site_data), n_splits, fold_seed)
            for model_name, features in feature_sets.items():
                predictions = np.full(len(site_data), np.nan)
                for fold, (train, test) in enumerate(folds):
                    model = make_random_forest(
                        config,
                        stable_seed(site, model_name, repeat, fold, base=config.random_state),
                    )
                    model.fit(site_data.iloc[train][list(features)], site_data.iloc[train][TARGET])
                    predictions[test] = model.predict(site_data.iloc[test][list(features)])
                    for index, predicted in zip(test, predictions[test]):
                        prediction_rows.append(
                            {
                                "site": site,
                                "repeat": repeat,
                                "model": model_name,
                                "fold": fold,
                                "sample_id": site_data.iloc[index]["sample_id"],
                                "observed": site_data.iloc[index][TARGET],
                                "predicted": predicted,
                            }
                        )
                metric_rows.append(
                    {
                        "site": site,
                        "repeat": repeat,
                        "model": model_name,
                        **regression_metrics(site_data[TARGET].to_numpy(), predictions),
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def _partition_single(site: str, group: pd.DataFrame) -> dict[str, object]:
    lookup = group.set_index("model")["r2"].to_dict()
    required = {"SC", "SV", "SC+SV"}
    if not required.issubset(lookup):
        raise ValueError(f"Missing RF model for {site}: {sorted(required - set(lookup))}")
    combined = float(lookup["SC+SV"])
    unique_sc = combined - float(lookup["SV"])
    unique_sv = combined - float(lookup["SC"])
    shared = float(lookup["SC"]) + float(lookup["SV"]) - combined
    effective = combined > 0 and min(unique_sc, unique_sv, shared) >= 0
    return {
        "site": site,
        "r2_sc": float(lookup["SC"]),
        "r2_sv": float(lookup["SV"]),
        "r2_combined": combined,
        "unique_sc": unique_sc,
        "unique_sv": unique_sv,
        "shared_sc_sv": shared,
        "effective_site": effective,
        "unique_sc_percent": 100 * unique_sc / combined if effective else np.nan,
        "unique_sv_percent": 100 * unique_sv / combined if effective else np.nan,
        "shared_sc_sv_percent": 100 * shared / combined if effective else np.nan,
    }


def additive_variance_partition(metrics: pd.DataFrame) -> pd.DataFrame:
    """Partition combined-model R2 into unique and shared raw components.

    When a `repeat` column with multiple partitions is present, partitions are
    computed per repeat and averaged per site, with partition-level SDs reported.
    """

    has_repeats = "repeat" in metrics.columns and metrics["repeat"].nunique() > 1
    if not has_repeats:
        rows = [
            _partition_single(str(site), group)
            for site, group in metrics.groupby("site", sort=True)
        ]
        return pd.DataFrame(rows)

    per_repeat = pd.DataFrame(
        [
            {"repeat": repeat, **_partition_single(str(site), group)}
            for (site, repeat), group in metrics.groupby(["site", "repeat"], sort=True)
        ]
    )
    rows: list[dict[str, object]] = []
    for site, group in per_repeat.groupby("site", sort=True):
        combined = float(group["r2_combined"].mean())
        unique_sc = float(group["unique_sc"].mean())
        unique_sv = float(group["unique_sv"].mean())
        shared = float(group["shared_sc_sv"].mean())
        effective = combined > 0 and min(unique_sc, unique_sv, shared) >= 0
        rows.append(
            {
                "site": site,
                "n_repeats": int(len(group)),
                "r2_sc": float(group["r2_sc"].mean()),
                "r2_sv": float(group["r2_sv"].mean()),
                "r2_combined": combined,
                "unique_sc": unique_sc,
                "unique_sv": unique_sv,
                "shared_sc_sv": shared,
                "unique_sc_sd": float(group["unique_sc"].std(ddof=1)),
                "unique_sv_sd": float(group["unique_sv"].std(ddof=1)),
                "shared_sc_sv_sd": float(group["shared_sc_sv"].std(ddof=1)),
                "effective_site": effective,
                "unique_sc_percent": 100 * unique_sc / combined if effective else np.nan,
                "unique_sv_percent": 100 * unique_sv / combined if effective else np.nan,
                "shared_sc_sv_percent": 100 * shared / combined if effective else np.nan,
            }
        )
    return pd.DataFrame(rows)
