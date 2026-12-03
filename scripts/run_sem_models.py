"""Fit spatial piecewise SEM Models A-D independently at every site."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from forest_gpp.config import load_yaml, resolve_path
from forest_gpp.io import write_csv, write_json
from forest_gpp.sem.models import fit_four_models
from forest_gpp.sem.types import CompositeDefinition, SpatialErrorConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    measurement_root = resolve_path(config["measurement_root"], config)
    output_root = resolve_path(config["output_dir"], config)
    spatial_config = SpatialErrorConfig(**config.get("spatial_error", {}))
    site_manifest = pd.read_csv(measurement_root / "measurement_manifest.csv")
    completed: list[dict[str, object]] = []
    for region, region_rows in site_manifest.groupby("region", sort=True):
        definition_data = json.loads(
            (measurement_root / region / "composite_definition.json").read_text(encoding="utf-8")
        )
        definition = CompositeDefinition(**definition_data)
        for site in sorted(region_rows["site"]):
            scores = pd.read_csv(measurement_root / region / site / "sem_scores.csv")
            result = fit_four_models(
                scores, definition.sc_dimensions, definition.sv_dimensions, spatial_config
            )
            site_output = output_root / region / site
            for name, frame in result.items():
                if not isinstance(frame, pd.DataFrame):
                    continue
                frame = frame.copy()
                if "region" not in frame:
                    frame.insert(0, "region", region)
                if "site" not in frame:
                    frame.insert(1, "site", site)
                write_csv(site_output / f"{name}.csv", frame)
            completed.append(
                {
                    "region": region,
                    "site": site,
                    "rows": len(scores),
                    "n_sc_components": len(definition.sc_dimensions),
                    "n_sv_components": len(definition.sv_dimensions),
                }
            )
    write_csv(output_root / "model_manifest.csv", pd.DataFrame(completed))
    write_json(
        output_root / "run_manifest.json",
        {
            "models": ["A", "B", "C", "D"],
            "spatial_error": spatial_config.__dict__,
            "aic_bic_formal_comparison": ["B", "C"],
        },
    )


if __name__ == "__main__":
    main()
