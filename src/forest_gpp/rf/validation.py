"""Within-site CV, spatial permutation importance, and geographic transfer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..constants import SITE_COLUMN, TARGET
from ..metrics import regression_metrics, safe_r2
from .model import RFConfig, make_random_forest
from .splits import balanced_group_folds, random_folds, spatial_block_labels, stable_seed


def _permutation_delta_r2(
    model: object,
    test_x: np.ndarray,
    test_y: np.ndarray,
    columns: Sequence[int],
    repeats: int,
    seed: int,
) -> np.ndarray:
    baseline = safe_r2(test_y, model.predict(test_x))
    rng = np.random.default_rng(seed)
    values = np.empty(repeats, dtype=float)
    for repeat in range(repeats):
        permuted = test_x.copy()
        order = rng.permutation(len(permuted))
        permuted[:, list(columns)] = test_x[order][:, list(columns)]
        values[repeat] = baseline - safe_r2(test_y, model.predict(permuted))
    return values


def within_site_cv(
    frame: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
    config: RFConfig,
    *,
    validation: str,
    folds: int = 5,
    repeats: int = 5,
    block_size_m: float | None = None,
    permutation_repeats: int = 0,
    ecological_groups: Mapping[str, Sequence[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate each site with pooled held-out predictions per repeat/layout."""

    if validation not in {"random", "spatial"}:
        raise ValueError("validation must be 'random' or 'spatial'")
    if validation == "spatial" and block_size_m is None:
        raise ValueError("block_size_m is required for spatial validation")
    fold_rows: list[dict[str, object]] = []
    repeat_rows: list[dict[str, object]] = []
    feature_importance_rows: list[dict[str, object]] = []
    group_importance_rows: list[dict[str, object]] = []
    for site, site_data in frame.groupby(SITE_COLUMN, sort=True):
        site_data = site_data.reset_index(drop=True)
        for repeat in range(repeats):
            offset_x = offset_y = np.nan
            n_blocks = np.nan
            if validation == "random":
                split = random_folds(
                    len(site_data),
                    folds,
                    stable_seed(site, "random", repeat, base=config.random_state),
                )
            else:
                labels, offset_x, offset_y = spatial_block_labels(
                    site_data, float(block_size_m), repeat, config.random_state
                )
                n_blocks = int(np.unique(labels).size)
                split = balanced_group_folds(
                    labels,
                    folds,
                    stable_seed(
                        site, "spatial-folds", repeat, block_size_m, base=config.random_state
                    ),
                )
            for model_name, features in feature_sets.items():
                pooled_observed: list[np.ndarray] = []
                pooled_predicted: list[np.ndarray] = []
                pooled_training: list[np.ndarray] = []
                for fold, (train, test) in enumerate(split):
                    train_data = site_data.iloc[train]
                    test_data = site_data.iloc[test]
                    model = make_random_forest(
                        config,
                        stable_seed(
                            site, validation, repeat, fold, model_name, base=config.random_state
                        ),
                    )
                    model.fit(train_data[list(features)], train_data[TARGET])
                    predicted = model.predict(test_data[list(features)])
                    observed = test_data[TARGET].to_numpy(dtype=float)
                    training = train_data[TARGET].to_numpy(dtype=float)
                    pooled_observed.append(observed)
                    pooled_predicted.append(predicted)
                    pooled_training.append(training)
                    fold_rows.append(
                        {
                            "site": site,
                            "validation": validation,
                            "model": model_name,
                            "repeat": repeat,
                            "fold": fold,
                            "block_size_m": block_size_m if validation == "spatial" else np.nan,
                            "n_blocks": n_blocks,
                            "offset_x_m": offset_x,
                            "offset_y_m": offset_y,
                            **regression_metrics(observed, predicted, training),
                        }
                    )
                    if validation == "spatial" and model_name == "SC+SV" and permutation_repeats:
                        test_x = test_data[list(features)].to_numpy(dtype=float)
                        for feature_index, feature in enumerate(features):
                            values = _permutation_delta_r2(
                                model,
                                test_x,
                                observed,
                                [feature_index],
                                permutation_repeats,
                                stable_seed(site, repeat, fold, feature, base=config.random_state),
                            )
                            for permutation, value in enumerate(values):
                                feature_importance_rows.append(
                                    {
                                        "site": site,
                                        "repeat": repeat,
                                        "fold": fold,
                                        "feature": feature,
                                        "permutation": permutation,
                                        "delta_r2": value,
                                    }
                                )
                        for group, group_features in (ecological_groups or {}).items():
                            columns = [
                                features.index(feature)
                                for feature in group_features
                                if feature in features
                            ]
                            if not columns:
                                continue
                            values = _permutation_delta_r2(
                                model,
                                test_x,
                                observed,
                                columns,
                                permutation_repeats,
                                stable_seed(site, repeat, fold, group, base=config.random_state),
                            )
                            for permutation, value in enumerate(values):
                                group_importance_rows.append(
                                    {
                                        "site": site,
                                        "repeat": repeat,
                                        "fold": fold,
                                        "group": group,
                                        "permutation": permutation,
                                        "delta_r2": value,
                                    }
                                )
                repeat_rows.append(
                    {
                        "site": site,
                        "validation": validation,
                        "model": model_name,
                        "repeat": repeat,
                        "block_size_m": block_size_m if validation == "spatial" else np.nan,
                        "n_blocks": n_blocks,
                        "offset_x_m": offset_x,
                        "offset_y_m": offset_y,
                        **regression_metrics(
                            np.concatenate(pooled_observed),
                            np.concatenate(pooled_predicted),
                            np.concatenate(pooled_training),
                        ),
                    }
                )
    return (
        pd.DataFrame(fold_rows),
        pd.DataFrame(repeat_rows),
        pd.DataFrame(feature_importance_rows),
        pd.DataFrame(group_importance_rows),
    )


def summarize_cv(repeat_metrics: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "r2",
        "pearson_r",
        "rmse",
        "mae",
        "bias_pred_minus_obs",
        "calibration_slope_obs_on_pred",
    ]
    group_columns = ["site", "validation", "model", "block_size_m"]
    rows: list[dict[str, object]] = []
    for keys, group in repeat_metrics.groupby(group_columns, dropna=False, sort=True):
        record = dict(zip(group_columns, keys))
        record["n_repeats"] = len(group)
        for metric in metrics:
            record[f"{metric}_mean"] = float(group[metric].mean())
            record[f"{metric}_sd"] = float(group[metric].std(ddof=1)) if len(group) > 1 else np.nan
        record["n_blocks_min"] = (
            float(group["n_blocks"].min()) if group["n_blocks"].notna().any() else np.nan
        )
        record["n_blocks_max"] = (
            float(group["n_blocks"].max()) if group["n_blocks"].notna().any() else np.nan
        )
        rows.append(record)
    return pd.DataFrame(rows)


def geographic_transfer(
    frame: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
    config: RFConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on all other sites and test the omitted site without recalibration."""

    metrics: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    sites = sorted(frame[SITE_COLUMN].unique())
    if len(sites) < 2:
        raise ValueError("Geographic transfer requires at least two sites")
    for omitted_site in sites:
        train = frame.loc[frame[SITE_COLUMN] != omitted_site]
        test = frame.loc[frame[SITE_COLUMN] == omitted_site]
        for model_name, features in feature_sets.items():
            model = make_random_forest(
                config, stable_seed("transfer", omitted_site, model_name, base=config.random_state)
            )
            model.fit(train[list(features)], train[TARGET])
            predicted = model.predict(test[list(features)])
            metrics.append(
                {
                    "omitted_site": omitted_site,
                    "model": model_name,
                    **regression_metrics(
                        test[TARGET].to_numpy(dtype=float),
                        predicted,
                        train[TARGET].to_numpy(dtype=float),
                    ),
                }
            )
            for row, value in zip(test.itertuples(index=False), predicted):
                predictions.append(
                    {
                        "omitted_site": omitted_site,
                        "model": model_name,
                        "sample_id": row.sample_id,
                        "observed": getattr(row, TARGET),
                        "predicted": value,
                    }
                )
    return pd.DataFrame(metrics), pd.DataFrame(predictions)


def summarize_permutation(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    return (
        frame.groupby(["site", key], as_index=False)["delta_r2"]
        .agg(mean="mean", median="median", sd="std", n="count")
        .sort_values(["site", "mean"], ascending=[True, False])
    )
