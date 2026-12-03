"""Run the prespecified shuffled-CV RF comparison and variance partitioning."""

from __future__ import annotations

import argparse

import pandas as pd

from forest_gpp.config import load_yaml, resolve_path
from forest_gpp.constants import RF_FEATURE_SETS, RF_SC_VARIABLES, RF_SV_VARIABLES, TARGET
from forest_gpp.data import clean_numeric_rows, load_china_metrics, load_us_metrics
from forest_gpp.io import write_csv, write_json
from forest_gpp.rf.comparison import additive_variance_partition, shuffled_model_comparison
from forest_gpp.rf.model import RFConfig


def load_regions(config: dict[str, object]) -> pd.DataFrame:
    inputs = config["inputs"]
    assert isinstance(inputs, dict)
    frames: list[pd.DataFrame] = []
    if "us_metrics_root" in inputs:
        frames.append(
            load_us_metrics(
                resolve_path(inputs["us_metrics_root"], config),
                sites=inputs.get("us_sites"),
            )
        )
    if "china_root" in inputs:
        frames.append(
            load_china_metrics(
                resolve_path(inputs["china_root"], config),
                inputs["china_files"],
                inputs["china_grid_widths"],
                float(inputs.get("cell_size_m", 30)),
            )
        )
    if not frames:
        raise ValueError("Configure at least one input region")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    data = load_regions(config)
    required = [*RF_SC_VARIABLES, *RF_SV_VARIABLES, TARGET, "_x", "_y"]
    data = clean_numeric_rows(data, required, float(config.get("absurd_abs", 1e12)))
    rf_config = RFConfig.from_mapping(config["random_forest"])
    repeats = int(config.get("repeats", 5))
    metrics, predictions = shuffled_model_comparison(
        data,
        RF_FEATURE_SETS,
        rf_config,
        int(config.get("folds", 5)),
        repeats=repeats,
    )
    partition = additive_variance_partition(metrics)
    output = resolve_path(config["output_dir"], config)
    write_csv(output / "model_metrics.csv", metrics)
    write_csv(output / "out_of_fold_predictions.csv", predictions)
    write_csv(output / "variance_partition.csv", partition)
    write_json(
        output / "run_manifest.json",
        {
            "analysis": "prespecified_shuffled_five_fold_rf_comparison",
            "rows": len(data),
            "sites": sorted(data["site"].unique()),
            "random_forest": rf_config.__dict__,
            "feature_sets": RF_FEATURE_SETS,
        },
    )


if __name__ == "__main__":
    main()
