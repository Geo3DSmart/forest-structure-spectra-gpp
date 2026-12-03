"""Estimate Model B/C uncertainty with shifted-grid spatial-block bootstrap."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from forest_gpp.config import load_yaml, resolve_path
from forest_gpp.io import write_csv, write_json
from forest_gpp.sem.bootstrap import spatial_block_bootstrap
from forest_gpp.sem.types import CompositeDefinition


def block_size(config: dict[str, object], region: str, site: str) -> float:
    values = config["block_size_m"]
    if region == "US":
        return float(values["US"])
    return float(values["CHINA"][site])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)
    measurement_root = resolve_path(config["measurement_root"], config)
    model_root = resolve_path(config["model_root"], config)
    output_root = resolve_path(config["output_dir"], config)
    manifest = pd.read_csv(model_root / "model_manifest.csv")
    completed: list[dict[str, object]] = []
    for region, region_rows in manifest.groupby("region", sort=True):
        definition = CompositeDefinition(
            **json.loads(
                (measurement_root / region / "composite_definition.json").read_text(
                    encoding="utf-8"
                )
            )
        )
        for site in sorted(region_rows["site"]):
            scores = pd.read_csv(measurement_root / region / site / "sem_scores.csv")
            component_fit = pd.read_csv(model_root / region / site / "component_fit.csv")
            effects = pd.read_csv(model_root / region / site / "effects.csv")
            replicates, summary, metadata = spatial_block_bootstrap(
                scores,
                component_fit,
                effects,
                definition.sc_dimensions,
                definition.sv_dimensions,
                block_size_m=block_size(config, region, site),
                neighbors=int(config.get("neighbors", 8)),
                replicates=int(config.get("replicates", 1000)),
                layouts=int(config.get("grid_layouts", 10)),
                models=config.get("models", ["B", "C"]),
                random_state=int(config.get("random_state", 42)),
                show_progress=not args.no_progress,
            )
            for frame in [replicates, summary, metadata]:
                frame.insert(0, "region", region)
                frame.insert(1, "site", site)
            site_output = output_root / region / site
            write_csv(site_output / "bootstrap_replicates.csv", replicates)
            write_csv(site_output / "bootstrap_summary.csv", summary)
            write_csv(site_output / "bootstrap_metadata.csv", metadata)
            completed.append(
                {
                    "region": region,
                    "site": site,
                    "block_size_m": block_size(config, region, site),
                    "replicates": int(config.get("replicates", 1000)),
                }
            )
    write_csv(output_root / "bootstrap_manifest.csv", pd.DataFrame(completed))
    write_json(
        output_root / "run_manifest.json",
        {
            "models": config.get("models", ["B", "C"]),
            "block_size_m": config["block_size_m"],
            "grid_layouts": int(config.get("grid_layouts", 10)),
            "lambda_handling": "fixed_at_full_sample_equation_specific_estimate",
        },
    )


if __name__ == "__main__":
    main()
