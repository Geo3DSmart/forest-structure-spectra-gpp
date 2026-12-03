"""Compare annual satellite GPP with AmeriFlux tower GPP."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def read_bif_location(path: str | Path) -> tuple[float, float]:
    """Read WGS84 tower latitude and longitude from an AmeriFlux BIF file."""

    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {row.get("VARIABLE"): row.get("DATAVALUE") for row in rows}
    try:
        return float(values["LOCATION_LAT"]), float(values["LOCATION_LONG"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Missing valid LOCATION_LAT/LOCATION_LONG in {path}") from error


def read_tower_gpp(
    yearly_file: str | Path,
    year: int,
    preferred_column: str = "GPP_NT_VUT_REF",
) -> tuple[float, str]:
    data = pd.read_csv(yearly_file)
    if "TIMESTAMP" not in data:
        raise ValueError(f"Missing TIMESTAMP column: {yearly_file}")
    row = data.loc[pd.to_numeric(data["TIMESTAMP"], errors="coerce") == year]
    if row.empty:
        raise ValueError(f"No {year} record: {yearly_file}")
    fallbacks = [
        preferred_column,
        "GPP_NT_VUT_50",
        "GPP_NT_CUT_REF",
        "GPP_DT_VUT_REF",
        "GPP_DT_VUT_50",
    ]
    for column in dict.fromkeys(fallbacks):
        if column not in data:
            continue
        value = pd.to_numeric(row.iloc[0][column], errors="coerce")
        if pd.notna(value) and float(value) != -9999:
            return float(value), column
    raise ValueError(f"No valid annual GPP field: {yearly_file}")


def sample_raster_window(
    raster_path: str | Path,
    longitude: float,
    latitude: float,
    window_size: int = 3,
    scale: float = 1.0,
) -> dict[str, float | int]:
    """Average valid pixels in a centered odd-sized window."""

    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    try:
        import rasterio
        from rasterio.warp import transform
        from rasterio.windows import Window
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError("Install the preprocessing dependencies to read rasters") from error
    with rasterio.open(raster_path) as dataset:
        if dataset.crs is None:
            x, y = longitude, latitude
        else:
            transformed_x, transformed_y = transform(
                "EPSG:4326", dataset.crs, [longitude], [latitude]
            )
            x, y = transformed_x[0], transformed_y[0]
        row, column = dataset.index(x, y)
        half = window_size // 2
        window = Window(column - half, row - half, window_size, window_size).intersection(
            Window(0, 0, dataset.width, dataset.height)
        )
        values = dataset.read(1, window=window, masked=True).astype(float)
        valid = np.asarray(values.compressed(), dtype=float)
        valid = valid[np.isfinite(valid) & (valid != -9999)] * scale
        if not len(valid):
            raise ValueError(f"No valid pixels around tower: {raster_path}")
        return {
            "satellite_gpp": float(np.mean(valid)),
            "satellite_gpp_window_sd": float(np.std(valid, ddof=0)),
            "satellite_gpp_valid_pixels": int(len(valid)),
            "raster_row": int(row),
            "raster_column": int(column),
        }


def discover_ameriflux_yearly_files(root: str | Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in Path(root).rglob("*_YY_*.csv"):
        if "ERA5" in path.name or "BIFVARINFO" in path.name:
            continue
        match = re.search(r"AMF_(US-x[A-Z0-9]+)_", path.name, re.IGNORECASE)
        if match and (match.group(1) not in files or "FLUXMET" in path.name):
            files[match.group(1)] = path
    return files


def validation_statistics(frame: pd.DataFrame) -> dict[str, float | int]:
    clean = frame.dropna(subset=["tower_gpp", "satellite_gpp"])
    tower = clean["tower_gpp"].to_numpy(dtype=float)
    satellite = clean["satellite_gpp"].to_numpy(dtype=float)
    if len(clean) < 2:
        raise ValueError("At least two site pairs are required")
    slope, intercept = np.polyfit(tower, satellite, 1)
    fitted = slope * tower + intercept
    residual = satellite - fitted
    total = satellite - satellite.mean()
    difference = satellite - tower
    r_value, p_value = pearsonr(tower, satellite)
    mean_tower = float(np.mean(tower))
    mean_bias = float(np.mean(difference))
    return {
        "n_sites": len(clean),
        "pearson_r": float(r_value),
        "pearson_p": float(p_value),
        "ols_slope": float(slope),
        "ols_intercept": float(intercept),
        "r2": float(1 - np.sum(residual**2) / np.sum(total**2)),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "mae": float(np.mean(np.abs(difference))),
        "bias_satellite_minus_tower": mean_bias,
        "relative_bias_pct": 100.0 * mean_bias / mean_tower if mean_tower != 0 else np.nan,
    }
