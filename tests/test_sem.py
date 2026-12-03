from __future__ import annotations

import numpy as np
import pandas as pd

from forest_gpp.sem.models import compute_vif, effects_from_paths, model_equations
from forest_gpp.sem.pca import pc1_accepted, pca_statistics
from forest_gpp.sem.spatial import build_knn_weights, fit_spatial_error, moran_from_weights
from forest_gpp.sem.types import PCAConfig, SpatialErrorConfig


def test_horn_pca_accepts_one_factor_group() -> None:
    rng = np.random.default_rng(11)
    pieces = []
    for site in ["A", "B"]:
        factor = rng.normal(size=160)
        pieces.append(
            pd.DataFrame(
                {
                    "site": site,
                    "x1": factor + rng.normal(0, 0.12, len(factor)),
                    "x2": factor + rng.normal(0, 0.12, len(factor)),
                    "x3": factor + rng.normal(0, 0.12, len(factor)),
                }
            )
        )
    pooled = pd.concat(pieces, ignore_index=True)
    config = PCAConfig(iterations=50, random_state=42)
    statistics = pca_statistics(
        "US", "TEST", "full", ["x1", "x2", "x3"], "x1", pooled, ["A", "B"], config
    )
    accepted, _ = pc1_accepted(statistics, config)
    assert accepted
    assert statistics["parallel_retained"] == 1


def test_spatial_error_fit_returns_fixed_r2_and_lambda() -> None:
    rng = np.random.default_rng(4)
    side = 10
    frame = pd.DataFrame(
        {
            "sample_id": [f"S{index}" for index in range(side * side)],
            "_x": np.tile(np.arange(side), side) * 30,
            "_y": np.repeat(np.arange(side), side) * 30,
            "x": rng.normal(size=side * side),
        }
    )
    frame["y"] = 1.5 * frame["x"] + rng.normal(0, 0.25, len(frame))
    weights, _ = build_knn_weights(frame, neighbors=4)
    result = fit_spatial_error(
        frame,
        "y",
        ["x"],
        weights,
        SpatialErrorConfig(neighbors=4, optimizer_iterations=20, moran_permutations=9),
    )
    assert abs(result["fit"]["spatial_lambda"]) < 0.95
    assert result["fit"]["fixed_structure_r2"] > 0.8
    assert set(["residual_raw", "residual_innovation"]).issubset(result["residuals"])


def test_four_model_equations_and_effect_products() -> None:
    sc = ["SC1", "SC2"]
    sv = ["SV1", "SV2"]
    assert model_equations("A", sc, sv) == [("gpp_value", sc)]
    assert model_equations("D", sc, sv) == [("gpp_value", sv)]
    assert len(model_equations("B", sc, sv)) == 3
    assert len(model_equations("C", sc, sv)[-1][1]) == 4
    paths = pd.DataFrame(
        [
            {"response": "SV1", "predictor": "SC1", "estimate_std": 0.5},
            {"response": "SV2", "predictor": "SC1", "estimate_std": 0.2},
            {"response": "gpp_value", "predictor": "SV1", "estimate_std": 0.4},
            {"response": "gpp_value", "predictor": "SV2", "estimate_std": 0.1},
            {"response": "gpp_value", "predictor": "SC1", "estimate_std": 0.3},
        ]
    )
    effects = effects_from_paths(paths, "C", ["SC1"], sv)
    total = effects.loc[effects["effect"] == "total", "estimate_std"].iloc[0]
    combined_sv = effects.loc[effects["effect"] == "combined_sv_gpp", "estimate_std"].iloc[0]
    assert np.isclose(total, 0.3 + 0.5 * 0.4 + 0.2 * 0.1)
    assert np.isclose(combined_sv, 0.5)


def test_vif_and_moran_from_weights() -> None:
    rng = np.random.default_rng(19)
    side = 8
    x1 = rng.normal(size=side * side)
    x2 = 0.9 * x1 + rng.normal(0, 0.4, size=side * side)
    frame = pd.DataFrame(
        {
            "_x": np.tile(np.arange(side), side) * 30.0,
            "_y": np.repeat(np.arange(side), side) * 30.0,
            "x1": x1,
            "x2": x2,
        }
    )
    vif = compute_vif(frame, ["x1", "x2"])
    assert (vif["vif"] > 3.0).all()
    weights, _ = build_knn_weights(frame, neighbors=4)
    moran = moran_from_weights(frame["_x"].to_numpy(), weights, permutations=19, seed=42)
    assert moran["status"] == "ok"
    assert moran["moran_i"] > 0.5
