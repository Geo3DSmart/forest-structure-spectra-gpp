"""Synthesize the common US Model C paths by random-effects meta-analysis."""

from __future__ import annotations

import argparse

import pandas as pd

from forest_gpp.config import load_yaml, resolve_path
from forest_gpp.io import write_csv, write_json
from forest_gpp.meta.random_effects import structural_edges, synthesize_us_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    bootstrap_root = resolve_path(config["bootstrap_root"], config)
    frames = [
        pd.read_csv(path)
        for path in sorted((bootstrap_root / "US").glob("*/bootstrap_summary.csv"))
    ]
    if not frames:
        raise FileNotFoundError(f"No US bootstrap summaries under {bootstrap_root}")
    summary = pd.concat(frames, ignore_index=True)
    edges = structural_edges(summary)
    pooled = synthesize_us_paths(edges, float(config.get("alpha", 0.05)))
    output = resolve_path(config["output_dir"], config)
    write_csv(output / "site_path_effects.csv", edges)
    write_csv(output / "random_effects_paths.csv", pooled)
    write_json(
        output / "run_manifest.json",
        {
            "region": "US",
            "model": "C",
            "between_site_variance": "REML",
            "confidence_interval": "modified_Knapp_Hartung",
            "multiple_testing": "Benjamini_Hochberg",
            "sites": sorted(edges["site"].unique()),
        },
    )


if __name__ == "__main__":
    main()
