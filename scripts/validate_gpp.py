"""Validate annual satellite GPP against AmeriFlux tower GPP."""

from __future__ import annotations

import argparse

import pandas as pd

from forest_gpp.benchmark.gpp import (
    read_bif_location,
    read_tower_gpp,
    sample_raster_window,
    validation_statistics,
)
from forest_gpp.config import load_yaml, resolve_path
from forest_gpp.io import write_csv, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    records: list[dict[str, object]] = []
    for site, specification in config["sites"].items():
        if "bif_csv" in specification:
            latitude, longitude = read_bif_location(resolve_path(specification["bif_csv"], config))
        else:
            latitude = float(specification["latitude"])
            longitude = float(specification["longitude"])
        tower, tower_column = read_tower_gpp(
            resolve_path(specification["tower_yearly_csv"], config),
            int(config.get("year", 2023)),
            str(config.get("tower_gpp_column", "GPP_NT_VUT_REF")),
        )
        raster = sample_raster_window(
            resolve_path(specification["satellite_gpp_raster"], config),
            longitude,
            latitude,
            int(config.get("window_size", 3)),
            float(config.get("raster_scale", 1)),
        )
        records.append(
            {
                "site": site,
                "tower_gpp": tower,
                "tower_gpp_column": tower_column,
                "latitude": latitude,
                "longitude": longitude,
                **raster,
            }
        )
    pairs = pd.DataFrame(records)
    statistics = validation_statistics(pairs)
    output = resolve_path(config["output_dir"], config)
    write_csv(output / "site_pairs.csv", pairs)
    write_json(output / "validation_statistics.json", statistics)


if __name__ == "__main__":
    main()
