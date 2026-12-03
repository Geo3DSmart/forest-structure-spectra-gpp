"""Run dependency and synthetic end-to-end checks without pytest."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import scipy
import sklearn

from forest_gpp.constants import RF_FEATURE_SETS, RF_SC_VARIABLES, RF_SV_VARIABLES
from forest_gpp.meta.random_effects import pool_path
from forest_gpp.rf.model import RFConfig
from forest_gpp.rf.validation import within_site_cv
from forest_gpp.sem.models import fit_four_models
from forest_gpp.sem.pca import pc1_accepted, pca_statistics
from forest_gpp.sem.types import PCAConfig, SpatialErrorConfig


def synthetic_rf() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frames = []
    for site_index, site in enumerate(["SITE_A", "SITE_B"]):
        n = 100
        frame = pd.DataFrame(
            {
                "sample_id": [f"{site}_{index}" for index in range(n)],
                "site": site,
                "_x": np.tile(np.arange(10), 10) * 30,
                "_y": np.repeat(np.arange(10), 10) * 30,
            }
        )
        for variable in RF_SC_VARIABLES + RF_SV_VARIABLES:
            frame[variable] = rng.normal(site_index * 0.1, 1, n)
        frame["gpp_value"] = (
            1000
            + 80 * frame[RF_SC_VARIABLES[0]]
            + 60 * frame[RF_SV_VARIABLES[0]]
            + rng.normal(0, 20, n)
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    versions = (
        f"numpy={np.__version__}; pandas={pd.__version__}; "
        f"scipy={scipy.__version__}; sklearn={sklearn.__version__}"
    )
    print(versions)

    rf_data = synthetic_rf()
    feature_sets = {name: features[:2] for name, features in RF_FEATURE_SETS.items()}
    _, repeat, _, _ = within_site_cv(
        rf_data,
        feature_sets,
        RFConfig(n_estimators=10, max_depth=5, min_samples_leaf=2, n_jobs=1),
        validation="spatial",
        folds=5,
        repeats=1,
        block_size_m=60,
    )
    assert len(repeat) == 6 and np.isfinite(repeat["rmse"]).all()
    print("PASS: RF spatial CV")

    rng = np.random.default_rng(11)
    pieces = []
    for site in ["A", "B"]:
        factor = rng.normal(size=150)
        pieces.append(
            pd.DataFrame(
                {
                    "site": site,
                    "x1": factor + rng.normal(0, 0.1, len(factor)),
                    "x2": factor + rng.normal(0, 0.1, len(factor)),
                    "x3": factor + rng.normal(0, 0.1, len(factor)),
                }
            )
        )
    pooled = pd.concat(pieces, ignore_index=True)
    pca_config = PCAConfig(iterations=30)
    statistics = pca_statistics(
        "US", "TEST", "full", ["x1", "x2", "x3"], "x1", pooled, ["A", "B"], pca_config
    )
    assert pc1_accepted(statistics, pca_config)[0]
    print("PASS: Horn parallel analysis and PCA")

    side = 10
    sem = pd.DataFrame(
        {
            "sample_id": [f"S{index}" for index in range(side * side)],
            "_x": np.tile(np.arange(side), side) * 30,
            "_y": np.repeat(np.arange(side), side) * 30,
            "SC1": rng.normal(size=side * side),
            "SC2": rng.normal(size=side * side),
        }
    )
    sem["SV1"] = 0.5 * sem["SC1"] + rng.normal(0, 0.5, len(sem))
    sem["SV2"] = -0.3 * sem["SC2"] + rng.normal(0, 0.5, len(sem))
    sem["gpp_value"] = 0.4 * sem["SC1"] + 0.5 * sem["SV1"] + rng.normal(0, 0.4, len(sem))
    result = fit_four_models(
        sem,
        ["SC1", "SC2"],
        ["SV1", "SV2"],
        SpatialErrorConfig(neighbors=4, optimizer_iterations=20, moran_permutations=9),
    )
    assert set(result["model_fit"]["model"]) == {"A", "B", "C", "D"}
    assert len(result["bc_comparison"]) == 1
    print("PASS: spatial piecewise SEM Models A-D")

    pooled_path = pool_path(
        pd.DataFrame(
            {
                "estimate": [0.20, 0.25, 0.18, 0.31, 0.22, 0.27],
                "se": [0.05, 0.06, 0.05, 0.07, 0.04, 0.06],
            }
        )
    )
    assert pooled_path["k"] == 6 and pooled_path["tau2_reml"] >= 0
    print("PASS: random-effects path synthesis")
    print("All installation checks passed.")


if __name__ == "__main__":
    main()
