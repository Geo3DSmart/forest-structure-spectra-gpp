"""Screen indicators and construct fixed regional PCA components for SEM."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import pandas as pd

from forest_gpp.config import load_yaml, resolve_path
from forest_gpp.data import load_china_metrics, load_us_metrics
from forest_gpp.io import write_csv, write_json
from forest_gpp.sem.pca import apply_composite_definition, fit_composite_definition
from forest_gpp.sem.selection import (
    filter_predictor_outliers,
    select_region_indicators,
    standardize_complete_cases,
)
from forest_gpp.sem.types import PCAConfig, SelectionConfig


def load_regions(config: dict[str, object]) -> dict[str, dict[str, pd.DataFrame]]:
    inputs = config["inputs"]
    result: dict[str, dict[str, pd.DataFrame]] = {}
    if "us_metrics_root" in inputs:
        us = load_us_metrics(
            resolve_path(inputs["us_metrics_root"], config), sites=inputs.get("us_sites")
        )
        result["US"] = {
            site: group.reset_index(drop=True) for site, group in us.groupby("site", sort=True)
        }
    if "china_root" in inputs:
        china = load_china_metrics(
            resolve_path(inputs["china_root"], config),
            inputs["china_files"],
            inputs["china_grid_widths"],
            float(inputs.get("cell_size_m", 30)),
        )
        result["CHINA"] = {
            site: group.reset_index(drop=True) for site, group in china.groupby("site", sort=True)
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    selection_config = SelectionConfig(**config.get("selection", {}))
    pca_config = PCAConfig(**config.get("pca", {}))
    fixed = None
    if config.get("fixed_selection"):
        fixed_path = resolve_path(config["fixed_selection"], config)
        fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
    output_root = resolve_path(config["output_dir"], config)
    region_frames = load_regions(config)
    manifest: list[dict[str, object]] = []
    for region, frames in region_frames.items():
        cleaned: dict[str, pd.DataFrame] = {}
        for site, frame in frames.items():
            cleaned_frame, outliers = filter_predictor_outliers(frame, selection_config)
            cleaned[site] = cleaned_frame
            write_csv(output_root / region / site / "outlier_audit.csv", outliers)
        fixed_region = fixed.get(region) if fixed else None
        selection = select_region_indicators(region, cleaned, selection_config, fixed_region)
        definition, loadings, parallel = fit_composite_definition(
            region, cleaned, selection, pca_config
        )
        write_json(output_root / region / "selection.json", asdict(selection))
        write_json(output_root / region / "composite_definition.json", asdict(definition))
        write_csv(output_root / region / "component_loadings.csv", loadings)
        write_csv(output_root / region / "parallel_analysis.csv", parallel)
        write_csv(output_root / region / "screening_log.csv", pd.DataFrame(selection.screening_log))
        for site, frame in cleaned.items():
            standardized, scaling = standardize_complete_cases(frame, selection)
            scores, score_scaling = apply_composite_definition(standardized, definition)
            write_csv(output_root / region / site / "sem_scores.csv", scores)
            write_csv(output_root / region / site / "indicator_scaling.csv", scaling)
            write_csv(output_root / region / site / "score_scaling.csv", score_scaling)
            manifest.append(
                {
                    "region": region,
                    "site": site,
                    "rows_input": len(frames[site]),
                    "rows_after_predictor_filter": len(frame),
                    "rows_complete_case": len(scores),
                    "n_sc_components": len(definition.sc_dimensions),
                    "n_sv_components": len(definition.sv_dimensions),
                }
            )
    write_csv(output_root / "measurement_manifest.csv", pd.DataFrame(manifest))
    write_json(
        output_root / "run_manifest.json",
        {
            "outcome_used_for_indicator_screening_or_pca": False,
            "selection": asdict(selection_config),
            "pca": asdict(pca_config),
            "regions": sorted(region_frames),
        },
    )


if __name__ == "__main__":
    main()
