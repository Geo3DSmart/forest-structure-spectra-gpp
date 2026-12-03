"""Run block-scale sensitivity and repeated random/spatial within-site RF CV."""

from __future__ import annotations

import argparse

import pandas as pd

from forest_gpp.config import load_yaml, resolve_path
from forest_gpp.constants import (
    RF_ECOLOGICAL_GROUPS,
    RF_FEATURE_SETS,
    RF_SC_VARIABLES,
    RF_SV_VARIABLES,
    TARGET,
)
from forest_gpp.data import clean_numeric_rows, load_china_metrics, load_us_metrics
from forest_gpp.io import write_csv, write_json
from forest_gpp.rf.model import RFConfig
from forest_gpp.rf.screening import screen_site_constant_features
from forest_gpp.rf.validation import summarize_cv, summarize_permutation, within_site_cv


def load_region(config: dict[str, object]) -> pd.DataFrame:
    region = str(config["region"]).upper()
    inputs = config["inputs"]
    if region == "US":
        return load_us_metrics(
            resolve_path(inputs["metrics_root"], config), sites=inputs.get("sites")
        )
    if region == "CHINA":
        return load_china_metrics(
            resolve_path(inputs["china_root"], config),
            inputs["files"],
            inputs["grid_widths"],
            float(inputs.get("cell_size_m", 30)),
        )
    raise ValueError(f"Unknown region: {region}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    data = load_region(config)
    data = clean_numeric_rows(
        data,
        [*RF_SC_VARIABLES, *RF_SV_VARIABLES, TARGET, "_x", "_y"],
        float(config.get("absurd_abs", 1e12)),
    )
    feature_sets, screening = screen_site_constant_features(
        data,
        RF_FEATURE_SETS,
        float(config.get("constant_variance_threshold", 1e-12)),
    )
    rf_config = RFConfig.from_mapping(config["random_forest"])
    folds = int(config.get("folds", 5))
    random_fold, random_repeat, _, _ = within_site_cv(
        data,
        feature_sets,
        rf_config,
        validation="random",
        folds=folds,
        repeats=int(config.get("random_repeats", 5)),
    )
    sensitivity_frames: list[pd.DataFrame] = []
    combined_only = {"SC+SV": feature_sets["SC+SV"]}
    for block_size in config["candidate_block_sizes_m"]:
        _, repeat, _, _ = within_site_cv(
            data,
            combined_only,
            rf_config,
            validation="spatial",
            folds=folds,
            repeats=int(config.get("sensitivity_layouts", 10)),
            block_size_m=float(block_size),
        )
        sensitivity_frames.append(repeat)
    sensitivity_repeat = pd.concat(sensitivity_frames, ignore_index=True)
    final_block_size = float(config["final_block_size_m"])
    spatial_fold, spatial_repeat, feature_importance, group_importance = within_site_cv(
        data,
        feature_sets,
        rf_config,
        validation="spatial",
        folds=folds,
        repeats=int(config.get("spatial_layouts", 10)),
        block_size_m=final_block_size,
        permutation_repeats=int(config.get("permutation_repeats", 20)),
        ecological_groups=RF_ECOLOGICAL_GROUPS,
    )
    output = resolve_path(config["output_dir"], config)
    write_csv(output / "feature_screening.csv", screening)
    write_csv(output / "random_cv_fold_metrics.csv", random_fold)
    write_csv(output / "random_cv_repeat_metrics.csv", random_repeat)
    write_csv(output / "random_cv_summary.csv", summarize_cv(random_repeat))
    write_csv(output / "block_sensitivity_repeat_metrics.csv", sensitivity_repeat)
    write_csv(output / "block_sensitivity_summary.csv", summarize_cv(sensitivity_repeat))
    write_csv(output / "spatial_cv_fold_metrics.csv", spatial_fold)
    write_csv(output / "spatial_cv_repeat_metrics.csv", spatial_repeat)
    write_csv(output / "spatial_cv_summary.csv", summarize_cv(spatial_repeat))
    write_csv(output / "spatial_feature_permutation.csv", feature_importance)
    write_csv(output / "spatial_group_permutation.csv", group_importance)
    write_csv(
        output / "spatial_feature_permutation_summary.csv",
        summarize_permutation(feature_importance, "feature"),
    )
    write_csv(
        output / "spatial_group_permutation_summary.csv",
        summarize_permutation(group_importance, "group"),
    )
    write_json(
        output / "run_manifest.json",
        {
            "region": config["region"],
            "rows": len(data),
            "sites": sorted(data["site"].unique()),
            "candidate_block_sizes_m": config["candidate_block_sizes_m"],
            "final_block_size_m": final_block_size,
            "feature_sets": feature_sets,
            "random_forest": rf_config.__dict__,
        },
    )


if __name__ == "__main__":
    main()
