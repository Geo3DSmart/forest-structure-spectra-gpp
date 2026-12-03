"""Four spatial piecewise SEM association structures."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..constants import TARGET
from ..rf.splits import stable_seed
from .spatial import SpatialWeights, build_knn_weights, fit_spatial_error, moran_from_weights
from .types import SpatialErrorConfig


def model_equations(
    model: str, sc_dimensions: Sequence[str], sv_dimensions: Sequence[str]
) -> list[tuple[str, list[str]]]:
    sc, sv = list(sc_dimensions), list(sv_dimensions)
    if model == "A":
        return [(TARGET, sc)]
    if model == "D":
        return [(TARGET, sv)]
    if model == "B":
        return [(mediator, sc) for mediator in sv] + [(TARGET, sv)]
    if model == "C":
        return [(mediator, sc) for mediator in sv] + [(TARGET, [*sc, *sv])]
    raise ValueError(f"Unknown SEM model: {model}")


def effects_from_paths(
    paths: pd.DataFrame,
    model: str,
    sc_dimensions: Sequence[str],
    sv_dimensions: Sequence[str],
) -> pd.DataFrame:
    lookup = {
        (row.response, row.predictor): float(row.estimate_std)
        for row in paths.itertuples(index=False)
    }
    rows: list[dict[str, object]] = []
    if model == "A":
        for sc in sc_dimensions:
            rows.append(
                {
                    "model": model,
                    "effect": "total_sc_gpp",
                    "sc_dimension": sc,
                    "mediator": "NONE",
                    "estimate_std": lookup.get((TARGET, sc), np.nan),
                }
            )
    elif model == "D":
        for sv in sv_dimensions:
            rows.append(
                {
                    "model": model,
                    "effect": "sv_gpp",
                    "sc_dimension": "NONE",
                    "mediator": sv,
                    "estimate_std": lookup.get((TARGET, sv), np.nan),
                }
            )
    else:
        b_paths = {mediator: lookup.get((TARGET, mediator), np.nan) for mediator in sv_dimensions}
        for mediator, value in b_paths.items():
            rows.append(
                {
                    "model": model,
                    "effect": "b",
                    "sc_dimension": "ALL",
                    "mediator": mediator,
                    "estimate_std": value,
                }
            )
        if len(sv_dimensions) >= 2:
            rows.append(
                {
                    "model": model,
                    "effect": "combined_sv_gpp",
                    "sc_dimension": "ALL",
                    "mediator": "ALL_SV",
                    "estimate_std": float(sum(b_paths.values())),
                }
            )
        for sc in sc_dimensions:
            direct = lookup.get((TARGET, sc), np.nan) if model == "C" else 0.0
            indirect_total = 0.0
            for mediator, b_value in b_paths.items():
                a_value = lookup.get((mediator, sc), np.nan)
                indirect = a_value * b_value
                indirect_total += indirect
                rows.extend(
                    [
                        {
                            "model": model,
                            "effect": "a",
                            "sc_dimension": sc,
                            "mediator": mediator,
                            "estimate_std": a_value,
                        },
                        {
                            "model": model,
                            "effect": "indirect",
                            "sc_dimension": sc,
                            "mediator": mediator,
                            "estimate_std": indirect,
                        },
                    ]
                )
            rows.extend(
                [
                    {
                        "model": model,
                        "effect": "direct",
                        "sc_dimension": sc,
                        "mediator": "ALL",
                        "estimate_std": direct,
                    },
                    {
                        "model": model,
                        "effect": "total_indirect",
                        "sc_dimension": sc,
                        "mediator": "ALL",
                        "estimate_std": indirect_total,
                    },
                    {
                        "model": model,
                        "effect": "total",
                        "sc_dimension": sc,
                        "mediator": "ALL",
                        "estimate_std": direct + indirect_total,
                    },
                ]
            )
    return pd.DataFrame(rows)


def compute_vif(frame: pd.DataFrame, predictors: Sequence[str]) -> pd.DataFrame:
    """Compute variance inflation factors from the predictor correlation matrix."""

    cols = list(predictors)
    if not cols:
        return pd.DataFrame(columns=["predictor", "vif"])
    if len(cols) == 1:
        return pd.DataFrame([{"predictor": cols[0], "vif": 1.0}])
    values = frame[cols].to_numpy(dtype=float)
    corr = np.corrcoef(values, rowvar=False)
    inv_corr = np.linalg.pinv(corr, rcond=1e-12)
    vifs = np.diag(inv_corr)
    return pd.DataFrame(
        [{"predictor": col, "vif": float(vif)} for col, vif in zip(cols, vifs)]
    )


def fit_four_models(
    frame: pd.DataFrame,
    sc_dimensions: Sequence[str],
    sv_dimensions: Sequence[str],
    config: SpatialErrorConfig,
) -> dict[str, pd.DataFrame | SpatialWeights]:
    """Fit Models A-D and report only manuscript-supported diagnostics."""

    weights, weights_audit = build_knn_weights(frame, config.neighbors)
    cache: dict[tuple[str, tuple[str, ...]], dict[str, object]] = {}
    component_rows: list[pd.DataFrame] = []
    path_rows: list[pd.DataFrame] = []
    residual_rows: list[pd.DataFrame] = []
    effect_rows: list[pd.DataFrame] = []
    r2_rows: list[dict[str, object]] = []
    model_rows: list[dict[str, object]] = []
    vif_rows: list[pd.DataFrame] = []
    for model in ["A", "B", "C", "D"]:
        components: list[dict[str, object]] = []
        model_paths: list[pd.DataFrame] = []
        for response, predictors in model_equations(model, sc_dimensions, sv_dimensions):
            if response == TARGET:
                vif_frame = compute_vif(frame, predictors)
                vif_frame.insert(0, "model", model)
                vif_rows.append(vif_frame)
            key = (response, tuple(predictors))
            if key not in cache:
                cache[key] = fit_spatial_error(frame, response, predictors, weights, config)
            component = cache[key]
            components.append(component)
            fit_frame = pd.DataFrame([{**component["fit"], "model": model}])
            component_rows.append(fit_frame)
            parameters = component["parameters"]
            assert isinstance(parameters, pd.DataFrame)
            parameters = parameters.loc[parameters["predictor"] != "Intercept"].copy()
            parameters["model"] = model
            parameters["spatial_lambda"] = component["fit"]["spatial_lambda"]
            model_paths.append(parameters)
            path_rows.append(parameters)
            residuals = component["residuals"]
            assert isinstance(residuals, pd.DataFrame)
            residuals = residuals.copy()
            residuals["model"] = model
            residual_rows.append(residuals)
            r2_rows.append(
                {
                    "model": model,
                    "response": response,
                    "fixed_structure_r2": component["fit"]["fixed_structure_r2"],
                    "spatial_lambda": component["fit"]["spatial_lambda"],
                }
            )
        combined_paths = pd.concat(model_paths, ignore_index=True)
        effect_rows.append(effects_from_paths(combined_paths, model, sc_dimensions, sv_dimensions))
        log_likelihood = float(
            sum(float(component["fit"]["log_likelihood"]) for component in components)
        )
        shared_error_parameters = (
            len(sv_dimensions) * (len(sv_dimensions) - 1) // 2 if model in {"B", "C"} else 0
        )
        n_parameters = int(
            sum(int(component["fit"]["n_parameters"]) for component in components)
            + shared_error_parameters
        )
        model_rows.append(
            {
                "model": model,
                "n_component_equations": len(components),
                "n_parameters": n_parameters,
                "component_log_likelihood_sum": log_likelihood,
                "component_aic_sum": -2 * log_likelihood + 2 * n_parameters,
                "component_bic_sum": -2 * log_likelihood + np.log(len(frame)) * n_parameters,
                "formal_information_criterion_comparison": model in {"B", "C"},
            }
        )
    residuals = pd.concat(residual_rows, ignore_index=True)
    moran_rows: list[dict[str, object]] = []
    for (model, response), group in residuals.groupby(["model", "response"], sort=True):
        group = group.drop_duplicates("sample_id")
        for residual_type in ["residual_raw", "residual_innovation"]:
            moran_rows.append(
                {
                    "model": model,
                    "response": response,
                    "residual_type": residual_type,
                    **moran_from_weights(
                        group[residual_type].to_numpy(dtype=float),
                        weights,
                        config.moran_permutations,
                        stable_seed(model, response, residual_type, base=config.random_state),
                    ),
                }
            )
    model_fit = pd.DataFrame(model_rows)
    comparison = model_fit.loc[model_fit["model"].isin(["B", "C"])].set_index("model")
    bc = pd.DataFrame(
        [
            {
                "delta_aic_c_minus_b": comparison.loc["C", "component_aic_sum"]
                - comparison.loc["B", "component_aic_sum"],
                "delta_bic_c_minus_b": comparison.loc["C", "component_bic_sum"]
                - comparison.loc["B", "component_bic_sum"],
            }
        ]
    )
    return {
        "weights": weights,
        "weights_audit": pd.DataFrame([weights_audit]),
        "component_fit": pd.concat(component_rows, ignore_index=True),
        "model_fit": model_fit,
        "paths": pd.concat(path_rows, ignore_index=True),
        "effects": pd.concat(effect_rows, ignore_index=True),
        "residuals": residuals,
        "residual_moran": pd.DataFrame(moran_rows),
        "r2": pd.DataFrame(r2_rows),
        "gpp_vif": pd.concat(vif_rows, ignore_index=True),
        "bc_comparison": bc,
    }
