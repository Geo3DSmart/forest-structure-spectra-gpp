"""Load harmonized US and Chinese 30-m analysis tables."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import SITE_COLUMN, TARGET


def normalize_site(value: object) -> str:
    return str(value).strip().upper()


def add_spatial_coordinates(frame: pd.DataFrame, cell_size_m: float = 30.0) -> pd.DataFrame:
    """Add projected cell-center columns `_x` and `_y`."""

    data = frame.copy()
    if {"_x", "_y"}.issubset(data.columns):
        data["_x"] = pd.to_numeric(data["_x"], errors="coerce")
        data["_y"] = pd.to_numeric(data["_y"], errors="coerce")
        return data
    if {"left", "bottom"}.issubset(data.columns):
        left = pd.to_numeric(data["left"], errors="coerce")
        bottom = pd.to_numeric(data["bottom"], errors="coerce")
        if {"right", "top"}.issubset(data.columns):
            data["_x"] = (left + pd.to_numeric(data["right"], errors="coerce")) / 2
            data["_y"] = (bottom + pd.to_numeric(data["top"], errors="coerce")) / 2
        else:
            data["_x"] = left
            data["_y"] = bottom
        return data
    if {"gpp_col", "gpp_row"}.issubset(data.columns):
        data["_x"] = pd.to_numeric(data["gpp_col"], errors="coerce") * cell_size_m
        data["_y"] = pd.to_numeric(data["gpp_row"], errors="coerce") * cell_size_m
        return data
    raise ValueError("Expected _x/_y, projected bounds, or gpp_col/gpp_row coordinates")


def discover_us_metric_files(metrics_root: str | Path) -> dict[str, Path]:
    root = Path(metrics_root)
    files: dict[str, Path] = {}
    if not root.exists():
        raise FileNotFoundError(root)
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        site = normalize_site(directory.name)
        candidates = [
            directory / f"{site}_metrics.csv",
            directory / f"{directory.name}_metrics.csv",
        ]
        match = next((path for path in candidates if path.exists()), None)
        if match is not None:
            files[site] = match
    return files


def load_us_metrics(
    metrics_root: str | Path,
    sites: Sequence[str] | None = None,
    combined_file: str | Path | None = None,
) -> pd.DataFrame:
    """Load US metric tables without copying source data into the repository."""

    root = Path(metrics_root)
    if combined_file is not None:
        paths = {"COMBINED": Path(combined_file)}
    elif (root / "all_metrics.csv").exists():
        paths = {"COMBINED": root / "all_metrics.csv"}
    else:
        paths = discover_us_metric_files(root)
    frames: list[pd.DataFrame] = []
    wanted = {normalize_site(site) for site in sites} if sites else None
    for fallback_site, path in paths.items():
        frame = pd.read_csv(path)
        if TARGET not in frame and "GPP_Value" in frame:
            frame = frame.rename(columns={"GPP_Value": TARGET})
        if SITE_COLUMN not in frame:
            if fallback_site == "COMBINED":
                raise ValueError(f"Combined table lacks '{SITE_COLUMN}': {path}")
            frame[SITE_COLUMN] = fallback_site
        frame[SITE_COLUMN] = frame[SITE_COLUMN].map(normalize_site)
        if wanted is not None:
            frame = frame.loc[frame[SITE_COLUMN].isin(wanted)]
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No metric tables found under {root}")
    data = pd.concat(frames, ignore_index=True)
    data = add_spatial_coordinates(data)
    if "sample_id" not in data:
        data["sample_id"] = [f"US_{index:07d}" for index in range(len(data))]
    return data


def load_china_workbook(
    path: str | Path,
    site: str,
    grid_width: int,
    cell_size_m: float = 30.0,
    x_column: str | None = None,
    y_column: str | None = None,
) -> pd.DataFrame:
    """Load one Chinese site and reconstruct coordinates from Research_ID if needed."""

    source = Path(path)
    frame = pd.read_excel(source)
    frame = frame.rename(columns={"GPP_Value": TARGET, "Spectral_SD": "Spectral_SD_Mean"})
    site = normalize_site(site)
    if x_column and y_column:
        frame["_x"] = pd.to_numeric(frame[x_column], errors="coerce")
        frame["_y"] = pd.to_numeric(frame[y_column], errors="coerce")
    else:
        if "Research_ID" not in frame:
            raise ValueError(f"Research_ID is required to reconstruct coordinates: {source}")
        identifiers = pd.to_numeric(frame["Research_ID"], errors="coerce")
        if identifiers.isna().any() or (identifiers < 1).any() or identifiers.duplicated().any():
            raise ValueError(f"Research_ID must contain unique positive integers: {source}")
        zero_based = identifiers.astype(int) - 1
        frame["gpp_col"] = zero_based % int(grid_width)
        frame["gpp_row"] = zero_based // int(grid_width)
        frame["_x"] = frame["gpp_col"] * float(cell_size_m)
        frame["_y"] = frame["gpp_row"] * float(cell_size_m)
    frame[SITE_COLUMN] = site
    if "sample_id" not in frame:
        frame["sample_id"] = site + "_" + pd.Series(range(1, len(frame) + 1)).astype(str)
    return frame


def load_china_metrics(
    china_root: str | Path,
    file_map: dict[str, str],
    grid_widths: dict[str, int],
    cell_size_m: float = 30.0,
) -> pd.DataFrame:
    root = Path(china_root)
    frames = [
        load_china_workbook(root / relative, site, grid_widths[normalize_site(site)], cell_size_m)
        for site, relative in file_map.items()
    ]
    return pd.concat(frames, ignore_index=True)


def clean_numeric_rows(
    frame: pd.DataFrame,
    required_columns: Iterable[str],
    absurd_abs: float = 1e12,
) -> pd.DataFrame:
    """Convert required fields and retain finite, non-negative-target rows."""

    data = frame.copy()
    required = list(dict.fromkeys(required_columns))
    missing = [column for column in required if column not in data]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    for column in required:
        if column != SITE_COLUMN and column != "sample_id":
            data[column] = pd.to_numeric(data[column], errors="coerce")
    numeric = [column for column in required if column not in {SITE_COLUMN, "sample_id"}]
    data[numeric] = data[numeric].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=numeric)
    bounded = np.ones(len(data), dtype=bool)
    for column in numeric:
        bounded &= data[column].abs().to_numpy(dtype=float) <= absurd_abs
    data = data.loc[bounded]
    if TARGET in data:
        data = data.loc[data[TARGET] >= 0]
    return data.reset_index(drop=True)
