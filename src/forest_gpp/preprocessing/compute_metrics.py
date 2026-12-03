"""
Compute LiDAR and hyperspectral metrics for the prepared forest sample dataset.

Inputs:
  DataBase_forest/<SITE>/samples_forest.csv   # default manifest root
  DataBase/<SITE>/samples/<sample_id>/...     # default source sample files

Per sample files:
  hyperspectral.npy
  sub_cloud.laz
  metadata.json

Outputs:
  Metrics/<SITE>/<SITE>_metrics.csv
  Metrics/all_metrics.csv
  Metrics/run_summary.json

The script ports the useful metric ideas from old_code/CE_HSI.py and
old_code/New_CSC.py, but intentionally does not compute CE.

Dependencies:
  pip install numpy pandas laspy[lazrs] tqdm scipy scikit-image scikit-learn
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_ROOT = ROOT / "DataBase_forest"
DEFAULT_SOURCE_DATABASE = ROOT / "DataBase"
DEFAULT_OUTPUT = ROOT / "Metrics"
DEFAULT_WAVELENGTH_START_NM = 380.0
DEFAULT_WAVELENGTH_STEP_NM = 5.0
RANDOM_SEED = 42

INDEX_RANGES = {
    "NDVI": (-1, 1),
    "EVI": (-1, 1),
    "NDRE": (-1, 1),
    "GRVI": (-1, 1),
    "CI": (-1, 1),
    "CCI": (-5, 5),
    "PRI": (-1, 1),
    "NDWI": (-1, 1),
    "REP": (680, 760),
    "SIF": (-0.1, 0.5),
}


def band_index(wavelength_nm: float, band_count: int, start_nm: float, step_nm: float) -> int:
    idx = int(round((wavelength_nm - start_nm) / step_nm))
    return max(0, min(idx, band_count - 1))


def safe_divide(numerator, denominator):
    import numpy as np

    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype="float32"),
        where=np.abs(denominator) > 1e-8,
    )


def nan_stats(name: str, values, hist_range: tuple[float, float] | None = None) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(values, dtype="float32")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            f"{name}_Mean": 0.0,
            f"{name}_Std": 0.0,
            f"{name}_P05": 0.0,
            f"{name}_P50": 0.0,
            f"{name}_P95": 0.0,
            f"{name}_Entropy": 0.0,
        }

    if hist_range is None:
        low = float(np.nanmin(arr))
        high = float(np.nanmax(arr))
        if high <= low:
            high = low + 1e-6
        hist_range = (low, high)

    counts, _ = np.histogram(arr, bins=50, range=hist_range)
    p = counts / (np.sum(counts) + 1e-10)
    entropy = -np.sum(p[p > 0] * np.log2(p[p > 0]))
    return {
        f"{name}_Mean": float(np.mean(arr)),
        f"{name}_Std": float(np.std(arr)),
        f"{name}_P05": float(np.percentile(arr, 5)),
        f"{name}_P50": float(np.percentile(arr, 50)),
        f"{name}_P95": float(np.percentile(arr, 95)),
        f"{name}_Entropy": float(entropy),
    }


def load_metadata(sample_dir: Path) -> dict[str, Any]:
    path = sample_dir / "metadata.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def hyperspectral_scale(metadata: dict[str, Any], scale_override: float | None) -> float:
    if scale_override:
        return scale_override
    if metadata.get("hyperspectral_scaled") is True:
        return 1.0
    value = metadata.get("hyperspectral_scale_factor")
    return float(value) if value else 10000.0


def compute_hsi_metrics(
    hyperspectral_path: Path,
    metadata: dict[str, Any],
    wavelength_start_nm: float,
    wavelength_step_nm: float,
    scale_override: float | None,
) -> dict[str, float | int | str]:
    import numpy as np

    patch = np.load(hyperspectral_path, mmap_mode="r")
    if patch.ndim != 3:
        raise RuntimeError(f"Expected 3D hyperspectral patch, got shape={patch.shape}")

    bands = patch.shape[2]
    scale = hyperspectral_scale(metadata, scale_override)

    needed_nm = {
        "blue_470": 470,
        "blue_490": 490,
        "green_531": 531,
        "green_550": 550,
        "green_560": 560,
        "green_570": 570,
        "red_662": 662,
        "red_670": 670,
        "red_698": 698,
        "red_702": 702,
        "red_706": 706,
        "red_edge_718": 718,
        "red_edge_722": 722,
        "red_edge_742": 742,
        "red_edge_750": 750,
        "sif_758": 758,
        "sif_762": 762,
        "red_edge_782": 782,
        "nir_802": 802,
        "nir_850": 850,
        "nir_862": 862,
        "nir_865": 865,
        "swir_1240": 1240,
        "swir_1610": 1610,
    }

    band_values = {}
    band_indices = {}
    for name, wavelength in needed_nm.items():
        idx = band_index(wavelength, bands, wavelength_start_nm, wavelength_step_nm)
        band_indices[f"{name}_band"] = idx
        band_values[name] = patch[:, :, idx].astype("float32") / scale

    blue = band_values["blue_470"]
    green = band_values["green_550"]
    red = band_values["red_662"]
    nir = band_values["nir_850"]
    r722 = band_values["red_edge_722"]
    nir_802 = band_values["nir_802"]
    r706 = band_values["red_706"]
    r750 = band_values["red_edge_750"]
    r718 = band_values["red_edge_718"]
    r698 = band_values["red_698"]
    r702 = band_values["red_702"]
    r531 = band_values["green_531"]
    r570 = band_values["green_570"]
    r670 = band_values["red_670"]
    r742 = band_values["red_edge_742"]
    r782 = band_values["red_edge_782"]
    r758 = band_values["sif_758"]
    r762 = band_values["sif_762"]
    r862 = band_values["nir_862"]
    swir1240 = band_values["swir_1240"]
    swir1610 = band_values["swir_1610"]

    selected_stack = np.stack(list(band_values.values()), axis=0)
    valid = np.all(np.isfinite(selected_stack), axis=0) & np.all(selected_stack > 0, axis=0) & np.all(selected_stack < 2.0, axis=0)
    valid_fraction = float(valid.mean())
    if valid.sum() == 0:
        return {
            "HSI_Valid_Fraction": valid_fraction,
            "HSI_Error": "no_valid_reflectance",
        }

    ndvi = safe_divide(nir - red, nir + red)
    ndre = safe_divide(nir_802 - r722, nir_802 + r722)
    evi = 2.5 * safe_divide(nir - red, nir + 6 * red - 7.5 * blue + 1)
    grvi = safe_divide(green - red, green + red)
    ci = safe_divide(r750 - r706, r750 + r706)
    cci = safe_divide((r722 - r718) / 4.0, (r702 - r698) / 4.0)
    pri = safe_divide(r531 - r570, r531 + r570)
    ndwi = safe_divide(green - r862, green + r862)
    ndmi = safe_divide(nir - swir1240, nir + swir1240)
    nbr = safe_divide(nir - swir1610, nir + swir1610)

    re_reflectance = (r670 + r782) / 2.0
    rep = 700 + 40 * safe_divide(re_reflectance - r702, r742 - r702)
    sif_proxy = r758 - r762

    spectral_sd = np.nanstd(
        np.stack([blue, green, red, nir, r706, r531, r570, r742], axis=0),
        axis=0,
    )

    metrics: dict[str, float | int | str] = {
        "HSI_Valid_Fraction": valid_fraction,
        "HSI_Bands": bands,
        "HSI_Patch_Rows": patch.shape[0],
        "HSI_Patch_Cols": patch.shape[1],
        "HSI_Scale": scale,
    }
    metrics.update({k: int(v) for k, v in band_indices.items()})

    index_arrays = {
        "NDVI": ndvi,
        "NDRE": ndre,
        "EVI": evi,
        "GRVI": grvi,
        "CI": ci,
        "CCI": cci,
        "PRI": pri,
        "NDWI": ndwi,
        "NDMI": ndmi,
        "NBR": nbr,
        "REP": rep,
        "SIF": sif_proxy,
    }

    for name, arr in index_arrays.items():
        arr_valid = arr[valid]
        metrics.update(nan_stats(name, arr_valid, INDEX_RANGES.get(name)))

    metrics.update(nan_stats("Spectral_SD", spectral_sd[valid]))
    metrics["Vegetation_Fraction_NDVI_045"] = float(np.mean(ndvi[valid] >= 0.45))
    metrics["Vegetation_Fraction_NDVI_060"] = float(np.mean(ndvi[valid] >= 0.60))
    metrics["RedEdge_Fraction"] = float(np.mean((r742[valid] > r722[valid]) & (r722[valid] > red[valid])))
    metrics["NIR_Red_Ratio_Mean"] = float(np.nanmean(safe_divide(nir, red)[valid]))
    metrics["Active_Area_m2"] = float(valid.sum())
    metrics["Bio_Capacity"] = float(metrics.get("CCI_Mean", 0.0) * metrics["Active_Area_m2"])
    return metrics


def filter_pts_by_relative_height(points, intensities, target_percent=0.9):
    import numpy as np

    if len(points) == 0:
        return points, intensities
    cutoff_height = np.percentile(points[:, 2], (1 - target_percent) * 100)
    mask = points[:, 2] >= cutoff_height
    return points[mask], intensities[mask]


def lidar_basic_metrics(points, intensities) -> dict[str, float | int]:
    import numpy as np

    if len(points) == 0:
        return {
            "Lidar_Point_Count": 0,
            "Lidar_Z_Mean": 0.0,
            "Lidar_Z_Std": 0.0,
            "Lidar_Z_Min": 0.0,
            "Lidar_Z_Max": 0.0,
            "Lidar_P05": 0.0,
            "Lidar_P25": 0.0,
            "Lidar_P50": 0.0,
            "Lidar_P75": 0.0,
            "Lidar_P90": 0.0,
            "Lidar_P95": 0.0,
            "Lidar_P99": 0.0,
            "Lidar_Fraction_Above_2m": 0.0,
            "Lidar_Fraction_Above_3m": 0.0,
            "Lidar_Fraction_Above_5m": 0.0,
            "Lidar_Int_Mean": 0.0,
            "Lidar_Int_Std": 0.0,
        }

    z = points[:, 2]
    return {
        "Lidar_Point_Count": int(len(points)),
        "Lidar_Z_Mean": float(np.mean(z)),
        "Lidar_Z_Std": float(np.std(z)),
        "Lidar_Z_Min": float(np.min(z)),
        "Lidar_Z_Max": float(np.max(z)),
        "Lidar_P05": float(np.percentile(z, 5)),
        "Lidar_P25": float(np.percentile(z, 25)),
        "Lidar_P50": float(np.percentile(z, 50)),
        "Lidar_P75": float(np.percentile(z, 75)),
        "Lidar_P90": float(np.percentile(z, 90)),
        "Lidar_P95": float(np.percentile(z, 95)),
        "Lidar_P99": float(np.percentile(z, 99)),
        "Lidar_Fraction_Above_2m": float(np.mean(z >= 2.0)),
        "Lidar_Fraction_Above_3m": float(np.mean(z >= 3.0)),
        "Lidar_Fraction_Above_5m": float(np.mean(z >= 5.0)),
        "Lidar_Int_Mean": float(np.mean(intensities)) if len(intensities) else 0.0,
        "Lidar_Int_Std": float(np.std(intensities)) if len(intensities) else 0.0,
    }


def calculate_lidar_topology_metrics(points, intensities, voxel_size=0.5, density_coef=0.3, lpi_value=0.0):
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import KDTree
    from skimage import measure
    from sklearn.linear_model import LinearRegression

    metric_keys = [
        "V", "S", "Chi", "TP", "CV_VAP", "Cs", "Hmean", "H_CV", "LPI",
        "Rugosity", "P25", "P50", "P75", "Int_Mean",
    ]
    if len(points) < 100:
        base_res = {f"Topo_{key}": 0.0 for key in metric_keys}
        base_res.update({"Gap_Lambda": 0.0, "Gap_R_Index": 0.0, "VCI_Entropy": 0.0})
        return base_res

    z_coords = points[:, 2]
    p25 = np.percentile(z_coords, 25)
    p50 = np.percentile(z_coords, 50)
    p75 = np.percentile(z_coords, 75)
    int_mean = np.mean(intensities) if len(intensities) else 0.0

    p_min = points.min(axis=0)
    indices = ((points - p_min) / voxel_size).astype(int)
    dims = indices.max(axis=0) + 1
    if np.any(dims <= 1) or np.prod(dims) > 40_000_000:
        base_res = {f"Topo_{key}": 0.0 for key in metric_keys}
        base_res.update({"Gap_Lambda": 0.0, "Gap_R_Index": 0.0, "VCI_Entropy": 0.0})
        return base_res

    grid = np.zeros(dims, dtype=np.uint16)
    np.add.at(grid, (indices[:, 0], indices[:, 1], indices[:, 2]), 1)

    avg_pts = np.mean(grid[grid > 0])
    voxels = grid >= max(1, int(avg_pts * density_coef))
    h_proj = np.any(voxels, axis=2)
    h_proj_count = np.sum(voxels, axis=2)

    if np.any(h_proj):
        max_height_idx = np.argmax(voxels, axis=2)
        canopy_heights = max_height_idx[h_proj] * voxel_size
        topo_rugosity = np.std(canopy_heights)
    else:
        topo_rugosity = 0.0

    topo_h_cv = (
        np.std(h_proj_count[h_proj_count > 0]) / np.mean(h_proj_count[h_proj_count > 0])
        if np.any(h_proj_count > 0)
        else 0.0
    )

    filled_indices = np.argwhere(voxels)
    v_hmean = np.mean(filled_indices[:, 2] * voxel_size + p_min[2]) if len(filled_indices) else 0.0

    try:
        v_filled = np.sum(voxels) * (voxel_size ** 3)
        layer_counts = np.sum(voxels, axis=(0, 1))
        cv_vap = np.std(layer_counts) / np.mean(layer_counts) if np.mean(layer_counts) > 0 else 0.0

        verts, faces, _, _ = measure.marching_cubes(voxels, level=0.5)
        surface_area = measure.mesh_surface_area(verts, faces) * (voxel_size ** 2)
        euler_chi = measure.euler_number(voxels, connectivity=3)
        tp = abs(euler_chi) / v_filled if v_filled > 0 else 0.0
        cs_shape = surface_area / (v_filled ** (2 / 3)) if v_filled > 1e-5 else 0.0

        base_results = {
            "Topo_V": round(float(v_filled), 4),
            "Topo_S": round(float(surface_area), 4),
            "Topo_Chi": int(euler_chi),
            "Topo_TP": round(float(tp), 4),
            "Topo_CV_VAP": round(float(cv_vap), 4),
            "Topo_Cs": round(float(cs_shape), 4),
            "Topo_Hmean": round(float(v_hmean), 4),
            "Topo_H_CV": round(float(topo_h_cv), 4),
            "Topo_LPI": round(float(lpi_value), 4),
            "Topo_Rugosity": round(float(topo_rugosity), 4),
            "Topo_P25": round(float(p25), 4),
            "Topo_P50": round(float(p50), 4),
            "Topo_P75": round(float(p75), 4),
            "Topo_Int_Mean": round(float(int_mean), 4),
        }
    except Exception:
        base_results = {f"Topo_{key}": 0.0 for key in metric_keys}

    try:
        layer_counts = np.sum(voxels, axis=(0, 1))
        p_layer = layer_counts / (dims[0] * dims[1] + 1e-10)
        p_layer = p_layer[p_layer > 0.001]
        vci = (
            -np.sum((p_layer / np.sum(p_layer)) * np.log(p_layer / np.sum(p_layer))) / np.log(len(p_layer))
            if len(p_layer) > 1
            else 0.0
        )

        void_grid = ~voxels
        labeled_voids, num_features = ndimage.label(void_grid)
        gap_lambda, gap_r = 0.0, 1.0
        if num_features >= 5:
            void_vols = ndimage.sum(void_grid, labeled_voids, range(1, num_features + 1))
            diams = np.cbrt(void_vols * (voxel_size ** 3) * 6 / np.pi)
            counts, bin_edges = np.histogram(diams, bins=10)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            mask = counts > 0
            if np.sum(mask) > 1:
                gap_lambda = -LinearRegression().fit(
                    np.log(bin_centers[mask]).reshape(-1, 1),
                    np.log(counts[mask]),
                ).coef_[0]

            centers = np.array(ndimage.center_of_mass(void_grid, labeled_voids, range(1, num_features + 1)))
            if len(centers) > 1:
                r_obs = np.mean(KDTree(centers).query(centers, k=2)[0][:, 1])
                gap_r = r_obs / (1 / (2 * np.sqrt(num_features / (np.prod(dims) * (voxel_size ** 3)))))

        base_results.update({
            "Gap_Lambda": round(float(gap_lambda), 4),
            "Gap_R_Index": round(float(gap_r), 4),
            "VCI_Entropy": round(float(vci), 4),
        })
    except Exception:
        base_results.update({"Gap_Lambda": 0.0, "Gap_R_Index": 1.0, "VCI_Entropy": 0.0})

    return base_results


def compute_lidar_metrics(
    lidar_path: Path,
    voxel_size: float,
    density_coef: float,
    canopy_percent: float,
    topology: bool,
) -> dict[str, float | int | str]:
    import laspy
    import numpy as np

    with laspy.open(lidar_path) as file:
        las = file.read()

    points = np.vstack((las.x, las.y, las.z)).T.astype("float32")
    intensities = np.asarray(las.intensity)

    metrics = lidar_basic_metrics(points, intensities)
    if len(points) == 0:
        return metrics

    lpi = float(np.mean(points[:, 2] < 2.0))
    canopy_points, canopy_intensities = filter_pts_by_relative_height(points, intensities, target_percent=canopy_percent)
    metrics["Lidar_LPI"] = lpi
    metrics["Lidar_Canopy_Point_Count"] = int(len(canopy_points))

    if topology:
        metrics.update(calculate_lidar_topology_metrics(
            canopy_points,
            canopy_intensities,
            voxel_size=voxel_size,
            density_coef=density_coef,
            lpi_value=lpi,
        ))
    return metrics


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def site_manifest_path(manifest_root: Path, site: str) -> Path | None:
    candidates = [
        manifest_root / site / "samples_forest.csv",
        manifest_root / site / "samples.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def locate_sample_dir(row: dict[str, str], site: str, manifest_root: Path, source_database: Path) -> Path:
    sample_id = row["sample_id"]
    candidates = [
        manifest_root / site / "samples" / sample_id,
        source_database / site / "samples" / sample_id,
    ]
    for path in candidates:
        if (path / "hyperspectral.npy").exists() and (path / "sub_cloud.laz").exists():
            return path
    return candidates[-1]


def process_sample(job: dict[str, Any]) -> dict[str, Any]:
    row = job["row"]
    site = job["site"]
    sample_dir = locate_sample_dir(row, site, Path(job["manifest_root"]), Path(job["source_database"]))
    metadata = load_metadata(sample_dir)
    result: dict[str, Any] = {
        "sample_id": row.get("sample_id"),
        "site": site,
        "gpp_value": row.get("gpp_value"),
        "gpp_row": row.get("gpp_row"),
        "gpp_col": row.get("gpp_col"),
        "left": row.get("left"),
        "bottom": row.get("bottom"),
        "right": row.get("right"),
        "top": row.get("top"),
        "crs": row.get("crs"),
    }

    try:
        result.update(compute_hsi_metrics(
            sample_dir / "hyperspectral.npy",
            metadata,
            wavelength_start_nm=job["wavelength_start_nm"],
            wavelength_step_nm=job["wavelength_step_nm"],
            scale_override=job["scale_override"],
        ))
        result.update(compute_lidar_metrics(
            sample_dir / "sub_cloud.laz",
            voxel_size=job["voxel_size"],
            density_coef=job["density_coef"],
            canopy_percent=job["canopy_percent"],
            topology=job["topology"],
        ))
        result["status"] = "success"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)
    return result


def process_site(job: dict[str, Any]) -> dict[str, Any]:
    from tqdm import tqdm

    site = job["site"]
    manifest_path = Path(job["manifest_path"])
    rows = read_rows(manifest_path)
    if job["limit"] and job["limit"] > 0:
        rows = rows[: job["limit"]]

    sample_jobs = []
    for row in rows:
        sample_jobs.append({**job, "row": row})

    workers = max(1, min(job["sample_workers"], len(sample_jobs), os.cpu_count() or 1))
    results: list[dict[str, Any]] = []
    if workers == 1:
        iterator = map(process_sample, sample_jobs)
        for result in tqdm(
            iterator,
            total=len(sample_jobs),
            desc=f"{site} metrics",
            unit="sample",
            position=job["position"],
            dynamic_ncols=True,
        ):
            results.append(result)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            iterator = executor.map(process_sample, sample_jobs, chunksize=job["chunksize"])
            for result in tqdm(
                iterator,
                total=len(sample_jobs),
                desc=f"{site} metrics",
                unit="sample",
                position=job["position"],
                dynamic_ncols=True,
            ):
                results.append(result)

    out_dir = Path(job["out_root"]) / site
    out_path = out_dir / f"{site}_metrics.csv"
    results = sorted(results, key=lambda item: str(item.get("sample_id", "")))
    write_csv(out_path, results)
    success = sum(1 for item in results if item.get("status") == "success")
    return {
        "site": site,
        "input_samples": len(rows),
        "success": success,
        "errors": len(results) - success,
        "metrics_csv": str(out_path),
    }


def main() -> int:
    from tqdm import tqdm

    parser = argparse.ArgumentParser(
        description="Compute LiDAR and hyperspectral metrics for prepared samples. CE is not computed."
    )
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument("--source-database", type=Path, default=DEFAULT_SOURCE_DATABASE)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sites", nargs="+", help="Optional site codes, for example: --sites ABBY RMNP")
    parser.add_argument("--site-workers", type=int, default=1)
    parser.add_argument("--sample-workers", type=int, default=None)
    parser.add_argument(
        "--chunksize",
        type=int,
        default=16,
        help="Samples per worker task batch. Larger values reduce scheduling overhead. Default: 16.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Debug limit per site. Default 0 means all samples.")
    parser.add_argument("--wavelength-start-nm", type=float, default=DEFAULT_WAVELENGTH_START_NM)
    parser.add_argument("--wavelength-step-nm", type=float, default=DEFAULT_WAVELENGTH_STEP_NM)
    parser.add_argument("--scale-override", type=float, default=None)
    parser.add_argument("--voxel-size", type=float, default=0.5)
    parser.add_argument("--density-coef", type=float, default=0.3)
    parser.add_argument("--canopy-percent", type=float, default=0.9)
    parser.add_argument(
        "--no-topology",
        action="store_true",
        help="Skip expensive voxel topology metrics and compute only fast LiDAR height/intensity metrics.",
    )
    args = parser.parse_args()

    manifest_root = args.manifest_root.resolve()
    source_database = args.source_database.resolve()
    out_root = args.out_root.resolve()

    if not manifest_root.exists():
        print(f"Manifest root does not exist: {manifest_root}", file=sys.stderr)
        return 1

    site_dirs = sorted(path for path in manifest_root.iterdir() if path.is_dir())
    if args.sites:
        requested = {site.upper() for site in args.sites}
        site_dirs = [path for path in site_dirs if path.name.upper() in requested]

    jobs = []
    default_sample_workers = args.sample_workers or max(1, (os.cpu_count() or 1) // max(1, args.site_workers))
    for idx, site_dir in enumerate(site_dirs, start=1):
        manifest_path = site_manifest_path(manifest_root, site_dir.name)
        if not manifest_path:
            continue
        jobs.append(
            {
                "site": site_dir.name,
                "manifest_path": str(manifest_path),
                "manifest_root": str(manifest_root),
                "source_database": str(source_database),
                "out_root": str(out_root),
                "sample_workers": default_sample_workers,
                "chunksize": args.chunksize,
                "position": idx,
                "limit": args.limit,
                "wavelength_start_nm": args.wavelength_start_nm,
                "wavelength_step_nm": args.wavelength_step_nm,
                "scale_override": args.scale_override,
                "voxel_size": args.voxel_size,
                "density_coef": args.density_coef,
                "canopy_percent": args.canopy_percent,
                "topology": not args.no_topology,
            }
        )

    if not jobs:
        print(f"No site manifests found under {manifest_root}", file=sys.stderr)
        return 1

    site_workers = max(1, min(args.site_workers, len(jobs), os.cpu_count() or 1))
    tqdm.write(f"Manifest root   : {manifest_root}")
    tqdm.write(f"Source database : {source_database}")
    tqdm.write(f"Output          : {out_root}")
    tqdm.write(f"Sites           : {', '.join(job['site'] for job in jobs)}")
    tqdm.write(f"Site workers    : {site_workers}")
    tqdm.write(f"Sample workers  : {default_sample_workers} per site")
    tqdm.write(f"Chunksize       : {args.chunksize}")
    tqdm.write(f"Topology metrics: {not args.no_topology}")
    tqdm.write(f"Wavelength grid : start={args.wavelength_start_nm} nm, step={args.wavelength_step_nm} nm")

    start = time.time()
    summaries: list[dict[str, Any]] = []
    if site_workers == 1:
        for job in tqdm(jobs, desc="Sites", unit="site", position=0, dynamic_ncols=True):
            summaries.append(process_site(job))
    else:
        with ProcessPoolExecutor(max_workers=site_workers) as executor:
            futures = {executor.submit(process_site, job): job["site"] for job in jobs}
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Sites",
                unit="site",
                position=0,
                dynamic_ncols=True,
            ):
                site = futures[future]
                try:
                    summaries.append(future.result())
                except Exception as exc:
                    summaries.append({"site": site, "status": "error", "message": str(exc)})
                    print(f"[{site}] ERROR: {exc}", file=sys.stderr)
                    return 1

    all_rows: list[dict[str, Any]] = []
    for summary in summaries:
        path = Path(summary.get("metrics_csv", ""))
        if path.exists() and path.stat().st_size > 0:
            all_rows.extend(read_rows(path))

    write_csv(out_root / "all_metrics.csv", all_rows)
    run_summary = {
        "elapsed_minutes": (time.time() - start) / 60,
        "site_summaries": summaries,
        "all_metrics_csv": str(out_root / "all_metrics.csv"),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "run_summary.json").write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tqdm.write(f"Done. Metrics rows: {len(all_rows):,}")
    tqdm.write(f"All metrics CSV: {out_root / 'all_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
