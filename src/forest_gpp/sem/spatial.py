"""Sparse spatial weights, Moran's I, and spatial-error regression."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.stats import norm

from .types import SpatialErrorConfig


@dataclass
class SpatialWeights:
    matrix: sparse.csr_matrix
    neighbors: int
    n_edges: int

    def __post_init__(self) -> None:
        self.matrix = self.matrix.tocsr()
        self.identity = sparse.identity(self.matrix.shape[0], format="csr")
        self._logdet_cache: dict[float, float] = {}

    def operator(self, spatial_lambda: float) -> sparse.csr_matrix:
        return self.identity - float(spatial_lambda) * self.matrix

    def log_abs_determinant(self, spatial_lambda: float) -> float:
        key = round(float(spatial_lambda), 12)
        if key not in self._logdet_cache:
            factor = splu(self.operator(spatial_lambda).tocsc(), permc_spec="COLAMD")
            diagonal = np.asarray(factor.U.diagonal(), dtype=float)
            if np.any(np.abs(diagonal) <= 1e-15):
                raise np.linalg.LinAlgError("Singular spatial-error operator")
            self._logdet_cache[key] = float(np.log(np.abs(diagonal)).sum())
        return self._logdet_cache[key]


def build_knn_weights(
    frame: pd.DataFrame, neighbors: int
) -> tuple[SpatialWeights, dict[str, object]]:
    coordinates = frame[["_x", "_y"]].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError("Spatial coordinates must be finite")
    n = len(coordinates)
    if n < max(10, neighbors + 2):
        raise ValueError(f"Only {n} rows are available for k={neighbors}")
    effective = min(int(neighbors), n - 1)
    distances, nearest = cKDTree(coordinates).query(coordinates, k=effective + 1)
    source = np.repeat(np.arange(n), effective)
    target = nearest[:, 1:].reshape(-1)
    edge_distance = distances[:, 1:].reshape(-1)
    valid = np.isfinite(edge_distance) & (source != target)
    directed = sparse.coo_matrix(
        (np.ones(int(valid.sum())), (source[valid], target[valid])), shape=(n, n)
    ).tocsr()
    adjacency = directed.maximum(directed.T).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    if np.any(degree <= 0):
        raise ValueError("The symmetric kNN graph contains isolated rows")
    inverse = sparse.diags(1 / np.sqrt(degree))
    matrix = (inverse @ adjacency @ inverse).tocsr()
    components, _ = sparse.csgraph.connected_components(adjacency, directed=False)
    return SpatialWeights(matrix, effective, int(adjacency.nnz // 2)), {
        "n": n,
        "neighbors": effective,
        "n_undirected_edges": int(adjacency.nnz // 2),
        "n_connected_components": int(components),
        "median_neighbor_distance": float(np.median(edge_distance[valid])),
        "max_neighbor_distance": float(np.max(edge_distance[valid])),
        "weight_definition": "symmetric_binary_knn_normalized_D^-1/2_A_D^-1/2",
    }


def fit_spatial_error(
    frame: pd.DataFrame,
    response: str,
    predictors: Sequence[str],
    weights: SpatialWeights,
    config: SpatialErrorConfig,
) -> dict[str, object]:
    """Fit y = X beta + u; u = lambda W u + epsilon by concentrated ML."""

    predictors = list(predictors)
    observed = frame[response].to_numpy(dtype=float)
    predictor_values = frame[predictors].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(frame)), predictor_values])
    n, n_beta = design.shape

    def solve(spatial_lambda: float) -> dict[str, object]:
        operator = weights.operator(spatial_lambda)
        transformed_y = np.asarray(operator @ observed).reshape(-1)
        transformed_x = np.asarray(operator @ design)
        inverse = np.linalg.pinv(transformed_x.T @ transformed_x, rcond=1e-12)
        beta = inverse @ transformed_x.T @ transformed_y
        innovation = transformed_y - transformed_x @ beta
        sse = float(innovation @ innovation)
        if not np.isfinite(sse) or sse <= 1e-15:
            raise np.linalg.LinAlgError("Non-positive innovation SSE")
        variance_ml = sse / n
        logdet = weights.log_abs_determinant(spatial_lambda)
        log_likelihood = float(
            logdet - 0.5 * n * (math.log(2 * math.pi) + 1 + math.log(variance_ml))
        )
        return {
            "beta": beta,
            "innovation": innovation,
            "inverse": inverse,
            "sse": sse,
            "variance_ml": variance_ml,
            "logdet": logdet,
            "log_likelihood": log_likelihood,
        }

    def objective(spatial_lambda: float) -> float:
        try:
            return -float(solve(spatial_lambda)["log_likelihood"])
        except (np.linalg.LinAlgError, RuntimeError, ValueError):
            return np.inf

    optimum = minimize_scalar(
        objective,
        bounds=(-config.lambda_bound, config.lambda_bound),
        method="bounded",
        options={"xatol": config.lambda_tolerance, "maxiter": config.optimizer_iterations},
    )
    spatial_lambda = float(optimum.x) if np.isfinite(optimum.fun) else 0.0
    fitted = solve(spatial_lambda)
    null = solve(0.0)
    if float(null["log_likelihood"]) > float(fitted["log_likelihood"]):
        spatial_lambda, fitted = 0.0, null
    beta = np.asarray(fitted["beta"])
    predicted_fixed = design @ beta
    residual_raw = observed - predicted_fixed
    residual_degrees = max(n - n_beta, 1)
    covariance = float(fitted["sse"]) / residual_degrees * np.asarray(fitted["inverse"])
    standard_error = np.sqrt(np.clip(np.diag(covariance), 0, None))
    z_value = np.divide(
        beta, standard_error, out=np.full_like(beta, np.nan), where=standard_error > 0
    )
    p_value = 2 * norm.sf(np.abs(z_value))
    response_sd = float(np.std(observed, ddof=0))
    predictor_sd = np.std(predictor_values, axis=0, ddof=0)
    standardized = np.divide(
        beta[1:] * predictor_sd,
        response_sd,
        out=np.full(len(predictors), np.nan),
        where=response_sd > 0,
    )
    total_sum_squares = float(np.sum((observed - observed.mean()) ** 2))
    fixed_r2 = (
        1 - float(np.sum(residual_raw**2)) / total_sum_squares if total_sum_squares > 0 else np.nan
    )
    n_parameters = n_beta + 2
    log_likelihood = float(fitted["log_likelihood"])
    parameter_rows = []
    for index, predictor in enumerate(["Intercept", *predictors]):
        parameter_rows.append(
            {
                "response": response,
                "predictor": predictor,
                "estimate": float(beta[index]),
                "estimate_std": np.nan if index == 0 else float(standardized[index - 1]),
                "std_error": float(standard_error[index]),
                "z_value": float(z_value[index]),
                "p_value": float(p_value[index]),
            }
        )
    residuals = pd.DataFrame(
        {
            "sample_id": frame["sample_id"].to_numpy(),
            "_x": frame["_x"].to_numpy(dtype=float),
            "_y": frame["_y"].to_numpy(dtype=float),
            "response": response,
            "observed": observed,
            "predicted_fixed": predicted_fixed,
            "residual_raw": residual_raw,
            "residual_innovation": np.asarray(fitted["innovation"], dtype=float),
        }
    )
    return {
        "fit": {
            "response": response,
            "predictors": "|".join(predictors),
            "n": n,
            "n_parameters": n_parameters,
            "spatial_lambda": spatial_lambda,
            "log_likelihood": log_likelihood,
            "aic": -2 * log_likelihood + 2 * n_parameters,
            "bic": -2 * log_likelihood + math.log(n) * n_parameters,
            "fixed_structure_r2": fixed_r2,
            "optimizer_success": bool(optimum.success),
        },
        "parameters": pd.DataFrame(parameter_rows),
        "residuals": residuals,
    }


def moran_knn(
    values: np.ndarray,
    coordinates: np.ndarray,
    neighbors: int,
    permutations: int,
    seed: int,
) -> dict[str, object]:
    """Directed binary-kNN Moran's I with a two-sided permutation test."""

    values = np.asarray(values, dtype=float)
    coordinates = np.asarray(coordinates, dtype=float)
    valid = np.isfinite(values) & np.isfinite(coordinates).all(axis=1)
    centered = values[valid] - np.mean(values[valid])
    coordinates = coordinates[valid]
    n = len(centered)
    if n < max(10, neighbors + 2) or np.sum(centered**2) <= 0:
        return {"status": "insufficient_or_constant", "n": n}
    effective = min(neighbors, n - 1)
    distance, nearest = cKDTree(coordinates).query(coordinates, k=effective + 1)
    target = nearest[:, 1:].reshape(-1)
    source = np.repeat(np.arange(n), effective)
    finite = np.isfinite(distance[:, 1:].reshape(-1))
    source, target = source[finite], target[finite]
    expected = -1 / (n - 1)

    def statistic(vector: np.ndarray) -> float:
        return float(n / len(source) * np.sum(vector[source] * vector[target]) / np.sum(vector**2))

    observed = statistic(centered)
    rng = np.random.default_rng(seed)
    null = np.array([statistic(rng.permutation(centered)) for _ in range(permutations)])
    extreme = int(np.sum(np.abs(null - expected) >= abs(observed - expected)))
    return {
        "status": "ok",
        "n": n,
        "neighbors": effective,
        "moran_i": observed,
        "expected_i": expected,
        "permutation_p_two_sided": (extreme + 1) / (permutations + 1) if permutations else np.nan,
    }


def moran_from_weights(
    values: np.ndarray,
    weights: SpatialWeights,
    permutations: int,
    seed: int,
) -> dict[str, object]:
    """Moran's I using the exact spatial-weights matrix from model fitting."""

    values = np.asarray(values, dtype=float)
    n = len(values)
    if n != weights.matrix.shape[0]:
        raise ValueError("Residual length does not match spatial-weights matrix dimension")
    if not np.isfinite(values).all():
        return {"status": "non_finite", "n": n}
    centered = values - np.mean(values)
    denom = float(centered @ centered)
    s0 = float(weights.matrix.sum())
    if n < 3 or denom <= 0 or s0 <= 0:
        return {"status": "insufficient_or_constant", "n": n}
    expected = -1 / (n - 1)
    matrix = weights.matrix

    def statistic(vector: np.ndarray) -> float:
        return float((n / s0) * (vector @ (matrix @ vector)) / float(vector @ vector))

    observed = statistic(centered)
    rng = np.random.default_rng(seed)
    null = np.array([statistic(rng.permutation(centered)) for _ in range(permutations)])
    extreme = int(np.sum(np.abs(null - expected) >= abs(observed - expected)))
    return {
        "status": "ok",
        "n": n,
        "neighbors": weights.neighbors,
        "weight_definition": "symmetric_binary_knn_normalized_D^-1/2_A_D^-1/2",
        "moran_i": observed,
        "expected_i": expected,
        "permutation_p_two_sided": (extreme + 1) / (permutations + 1) if permutations else np.nan,
    }
