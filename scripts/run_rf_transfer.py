"""Run leave-one-site-out or reciprocal-site RF transfer without recalibration."""

from __future__ import annotations

import argparse

from forest_gpp.config import load_yaml, resolve_path
from forest_gpp.constants import RF_FEATURE_SETS, RF_SC_VARIABLES, RF_SV_VARIABLES, TARGET
from forest_gpp.data import clean_numeric_rows, load_china_metrics, load_us_metrics
from forest_gpp.io import write_csv, write_json
from forest_gpp.rf.model import RFConfig
from forest_gpp.rf.screening import screen_site_constant_features
from forest_gpp.rf.validation import geographic_transfer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    region = str(config["region"]).upper()
    inputs = config["inputs"]
    if region == "US":
        data = load_us_metrics(
            resolve_path(inputs["metrics_root"], config), sites=inputs.get("sites")
        )
    elif region == "CHINA":
        data = load_china_metrics(
            resolve_path(inputs["china_root"], config),
            inputs["files"],
            inputs["grid_widths"],
            float(inputs.get("cell_size_m", 30)),
        )
    else:
        raise ValueError(f"Unknown region: {region}")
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
    metrics, predictions = geographic_transfer(data, feature_sets, rf_config)
    output = resolve_path(config["output_dir"], config)
    write_csv(output / "feature_screening.csv", screening)
    write_csv(output / "transfer_metrics.csv", metrics)
    write_csv(output / "transfer_predictions.csv", predictions)
    write_json(
        output / "run_manifest.json",
        {
            "region": region,
            "validation": "leave_one_site_out" if region == "US" else "reciprocal_site_transfer",
            "target_site_recalibration": False,
            "feature_sets": feature_sets,
            "random_forest": rf_config.__dict__,
        },
    )


if __name__ == "__main__":
    main()
