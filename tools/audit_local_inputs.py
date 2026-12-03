"""Audit local private inputs against the public analysis contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forest_gpp.constants import RF_FEATURE_SETS, RF_SC_VARIABLES, RF_SV_VARIABLES, TARGET
from forest_gpp.data import clean_numeric_rows, load_china_metrics, load_us_metrics
from forest_gpp.rf.screening import screen_site_constant_features
from forest_gpp.sem.pca import fit_composite_definition
from forest_gpp.sem.selection import filter_predictor_outliers, select_region_indicators
from forest_gpp.sem.types import PCAConfig, SelectionConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--us-metrics-root", type=Path, required=True)
    parser.add_argument("--china-root", type=Path, required=True)
    parser.add_argument("--sem-selection", type=Path)
    parser.add_argument("--horn-iterations", type=int, default=50)
    args = parser.parse_args()
    required = [*RF_SC_VARIABLES, *RF_SV_VARIABLES, TARGET, "_x", "_y"]
    us = clean_numeric_rows(load_us_metrics(args.us_metrics_root), required)
    china = clean_numeric_rows(
        load_china_metrics(
            args.china_root,
            {
                "HEBEI": "hebei/final_complete_data_V3.xlsx",
                "JIANGXI": "jiangxi/final_complete_data_V4.xlsx",
            },
            {"HEBEI": 28, "JIANGXI": 12},
        ),
        required,
    )
    us_features, us_audit = screen_site_constant_features(us, RF_FEATURE_SETS)
    china_features, china_audit = screen_site_constant_features(china, RF_FEATURE_SETS)
    for region, data, feature_sets, audit in [
        ("US", us, us_features, us_audit),
        ("CHINA", china, china_features, china_audit),
    ]:
        print(f"{region}: {len(data)} clean rows")
        print(data.groupby("site").size().to_string())
        excluded_features = audit.loc[audit["excluded"], "feature"].tolist()
        feature_counts = {key: len(value) for key, value in feature_sets.items()}
        print(f"{region} excluded site-constant features: {excluded_features}")
        print(f"{region} active feature counts: {feature_counts}")
    print("Local input contract audit passed.")

    if args.sem_selection:
        fixed = json.loads(args.sem_selection.read_text(encoding="utf-8"))
        raw_regions = {
            "US": load_us_metrics(args.us_metrics_root),
            "CHINA": load_china_metrics(
                args.china_root,
                {
                    "HEBEI": "hebei/final_complete_data_V3.xlsx",
                    "JIANGXI": "jiangxi/final_complete_data_V4.xlsx",
                },
                {"HEBEI": 28, "JIANGXI": 12},
            ),
        }
        for region, raw in raw_regions.items():
            frames = {
                site: filter_predictor_outliers(group.reset_index(drop=True), SelectionConfig())[0]
                for site, group in raw.groupby("site", sort=True)
            }
            selection = select_region_indicators(region, frames, SelectionConfig(), fixed[region])
            definition, _, _ = fit_composite_definition(
                region,
                frames,
                selection,
                PCAConfig(iterations=args.horn_iterations),
            )
            print(
                f"{region} SEM measurement: {len(definition.sc_dimensions)} SC and "
                f"{len(definition.sv_dimensions)} SV components"
            )
        print("Local SEM measurement audit passed.")


if __name__ == "__main__":
    main()
