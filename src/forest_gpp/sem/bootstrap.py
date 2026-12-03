"""Shifted-grid spatial-block bootstrap for Models B and C."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from tqdm import tqdm

from ..rf.splits import stable_seed
from .models import effects_from_paths, model_equations
from .spatial import SpatialWeights


def shifted_block_layouts(
    frame: pd.DataFrame,
    block_size_m: float,
    layouts: int,
    seed: int,
) -> list[dict[str, object]]:
    x = frame["_x"].to_numpy(dtype=float)
    y = frame["_y"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    result: list[dict[str, object]] = []
    for layout in range(layouts):
        offset_x = 0.0 if layout == 0 else float(rng.uniform(0, block_size_m))
        offset_y = 0.0 if layout == 0 else float(rng.uniform(0, block_size_m))
        block_x = np.floor((x - x.min() + offset_x) / block_size_m).astype(int)
        block_y = np.floor((y - y.min() + offset_y) / block_size_m).astype(int)
        labels = np.array(
            [f"{left}:{right}" for left, right in zip(block_x, block_y)], dtype=object
        )
        result.append(
            {
                "layout": layout,
                "offset_x_m": offset_x,
                "offset_y_m": offset_y,
                "labels": labels,
            }
        )
    return result


def grouped_knn_weights(
    frame: pd.DataFrame, copy_ids: np.ndarray, neighbors: int
) -> SpatialWeights:
    """Build a block-diagonal graph so duplicate block copies remain independent."""

    coordinates = frame[["_x", "_y"]].to_numpy(dtype=float)
    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    for copy_id in np.unique(copy_ids):
        indices = np.flatnonzero(copy_ids == copy_id)
        if len(indices) < 2:
            continue
        effective = min(neighbors, len(indices) - 1)
        _, nearest = cKDTree(coordinates[indices]).query(coordinates[indices], k=effective + 1)
        rows.append(np.repeat(indices, effective))
        columns.append(indices[nearest[:, 1:].reshape(-1)])
    n = len(frame)
    if rows:
        row = np.concatenate(rows)
        column = np.concatenate(columns)
        directed = sparse.coo_matrix((np.ones(len(row)), (row, column)), shape=(n, n)).tocsr()
        adjacency = directed.maximum(directed.T).tocsr()
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()
    else:
        adjacency = sparse.csr_matrix((n, n))
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    inverse = np.zeros(n)
    inverse[degree > 0] = 1 / np.sqrt(degree[degree > 0])
    matrix = sparse.diags(inverse) @ adjacency @ sparse.diags(inverse)
    return SpatialWeights(matrix.tocsr(), neighbors, int(adjacency.nnz // 2))


def fit_paths_at_fixed_lambda(
    frame: pd.DataFrame,
    response: str,
    predictors: Sequence[str],
    weights: SpatialWeights,
    spatial_lambda: float,
) -> pd.DataFrame:
    predictors = list(predictors)
    observed = frame[response].to_numpy(dtype=float)
    values = frame[predictors].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(frame)), values])
    operator = weights.operator(spatial_lambda)
    transformed_y = np.asarray(operator @ observed).reshape(-1)
    transformed_x = np.asarray(operator @ design)
    beta = (
        np.linalg.pinv(transformed_x.T @ transformed_x, rcond=1e-12)
        @ transformed_x.T
        @ transformed_y
    )
    response_sd = float(np.std(observed, ddof=0))
    predictor_sd = np.std(values, axis=0, ddof=0)
    standardized = np.divide(
        beta[1:] * predictor_sd,
        response_sd,
        out=np.full(len(predictors), np.nan),
        where=response_sd > 0,
    )
    return pd.DataFrame(
        [
            {
                "response": response,
                "predictor": predictor,
                "estimate": float(beta[index + 1]),
                "estimate_std": float(standardized[index]),
                "spatial_lambda_fixed": spatial_lambda,
            }
            for index, predictor in enumerate(predictors)
        ]
    )


def flatten_effects(effects: pd.DataFrame) -> dict[str, float]:
    result: dict[str, float] = {}
    for row in effects.itertuples(index=False):
        if row.effect == "a":
            key = f"a__{row.sc_dimension}__{row.mediator}"
        elif row.effect == "b":
            key = f"b__{row.mediator}"
        elif row.effect == "indirect":
            key = f"indirect__{row.sc_dimension}__{row.mediator}"
        elif row.effect in {"direct", "total_indirect", "total"}:
            key = f"{row.effect}__{row.sc_dimension}"
        else:
            continue
        result[key] = float(row.estimate_std)
    return result


def spatial_block_bootstrap(
    frame: pd.DataFrame,
    component_fit: pd.DataFrame,
    point_effects: pd.DataFrame,
    sc_dimensions: Sequence[str],
    sv_dimensions: Sequence[str],
    *,
    block_size_m: float,
    neighbors: int,
    replicates: int = 1000,
    layouts: int = 10,
    models: Sequence[str] = ("B", "C"),
    random_state: int = 42,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resample complete blocks and refit paths at full-sample lambda estimates."""

    spatial_layouts = shifted_block_layouts(
        frame,
        block_size_m,
        layouts,
        stable_seed("sem-bootstrap-layouts", base=random_state),
    )
    lambda_lookup: dict[tuple[str, str, tuple[str, ...]], float] = {}
    for model in models:
        for response, predictors in model_equations(model, sc_dimensions, sv_dimensions):
            candidate = component_fit.loc[
                (component_fit["model"] == model)
                & (component_fit["response"] == response)
                & (component_fit["predictors"] == "|".join(predictors))
            ]
            if candidate.empty:
                raise ValueError(f"Missing full-sample lambda for {model}/{response}")
            lambda_lookup[(model, response, tuple(predictors))] = float(
                candidate.iloc[0]["spatial_lambda"]
            )
    records: list[dict[str, object]] = []
    iterator = tqdm(
        range(replicates), desc="SEM spatial-block bootstrap", disable=not show_progress
    )
    for replicate in iterator:
        layout = spatial_layouts[replicate % layouts]
        labels = np.asarray(layout["labels"])
        unique_blocks = np.unique(labels)
        rng = np.random.default_rng(stable_seed("sem-bootstrap", replicate, base=random_state))
        sampled = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        index_parts: list[np.ndarray] = []
        copy_parts: list[np.ndarray] = []
        for copy_id, block in enumerate(sampled):
            indices = np.flatnonzero(labels == block)
            index_parts.append(indices)
            copy_parts.append(np.full(len(indices), copy_id, dtype=int))
        indices = np.concatenate(index_parts)
        copy_ids = np.concatenate(copy_parts)
        bootstrap_data = frame.iloc[indices].reset_index(drop=True)
        weights = grouped_knn_weights(bootstrap_data, copy_ids, neighbors)
        cache: dict[tuple[str, tuple[str, ...], float], pd.DataFrame] = {}
        for model in models:
            record: dict[str, object] = {
                "model": model,
                "replicate": replicate,
                "layout": layout["layout"],
                "offset_x_m": layout["offset_x_m"],
                "offset_y_m": layout["offset_y_m"],
                "block_size_m": block_size_m,
                "n_source_blocks": len(unique_blocks),
                "n_rows": len(bootstrap_data),
            }
            try:
                paths: list[pd.DataFrame] = []
                for response, predictors in model_equations(model, sc_dimensions, sv_dimensions):
                    spatial_lambda = lambda_lookup[(model, response, tuple(predictors))]
                    key = (response, tuple(predictors), round(spatial_lambda, 12))
                    if key not in cache:
                        cache[key] = fit_paths_at_fixed_lambda(
                            bootstrap_data, response, predictors, weights, spatial_lambda
                        )
                    paths.append(cache[key])
                effects = effects_from_paths(
                    pd.concat(paths, ignore_index=True), model, sc_dimensions, sv_dimensions
                )
                record.update(flatten_effects(effects))
                record["status"] = "ok"
                record["error"] = ""
            except (ValueError, np.linalg.LinAlgError) as error:
                record["status"] = "failed"
                record["error"] = f"{type(error).__name__}: {error}"
            records.append(record)
    replicate_frame = pd.DataFrame(records)
    successful = replicate_frame.loc[replicate_frame["status"] == "ok"]
    point_lookup = {
        model: flatten_effects(point_effects.loc[point_effects["model"] == model])
        for model in models
    }
    effect_columns = [
        column
        for column in successful
        if column.startswith(
            (
                "a__",
                "b__",
                "combined_sv_gpp__",
                "indirect__",
                "direct__",
                "total_indirect__",
                "total__",
            )
        )
    ]
    summaries: list[dict[str, object]] = []
    metadata: list[dict[str, object]] = []
    for model in models:
        model_success = successful.loc[successful["model"] == model]
        for effect in effect_columns:
            values = (
                pd.to_numeric(model_success[effect], errors="coerce").dropna().to_numpy(dtype=float)
            )
            if not len(values):
                continue
            low, high = np.percentile(values, [2.5, 97.5])
            summaries.append(
                {
                    "model": model,
                    "effect": effect,
                    "point_estimate_std": point_lookup[model].get(effect, np.nan),
                    "bootstrap_n_success": len(values),
                    "bootstrap_n_requested": replicates,
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "se": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                    "ci_low_2.5": float(low),
                    "ci_high_97.5": float(high),
                    "ci_excludes_zero": bool(low > 0 or high < 0),
                }
            )
        metadata.append(
            {
                "model": model,
                "n_requested": replicates,
                "n_success": len(model_success),
                "block_size_m": block_size_m,
                "neighbors": neighbors,
                "n_grid_layouts": layouts,
                "lambda_handling": "fixed_at_full_sample_equation_specific_estimate",
                "measurement_handling": "fixed_region_selection_and_pca_weights",
            }
        )
    return replicate_frame, pd.DataFrame(summaries), pd.DataFrame(metadata)
