"""
Build per-site datasets from GPP, normalized LiDAR, and NEON NIS hyperspectral data.

Current project layout, discovered from US_data.json:
  US_data/<SITE>/<SITE>_GPP_2023_30m_utm.tif
  US_data/<SITE>/<SITE>_Lidar_normalized.laz
  US_data/<SITE>/<SITE>_NIS_mosaic.h5

Output layout:
  DataBase/<SITE>/
    samples/<sample_id>/
      hyperspectral.npy      # 30 x 30 x 426 by default, raw int16 reflectance
      sub_cloud.laz          # normalized LiDAR points inside the GPP cell
      metadata.json
    samples.csv

Each sample is one valid GPP pixel. A pixel is kept only when:
  1. GPP > 0 and not nodata
  2. at least one normalized LiDAR point falls inside the GPP pixel

Dependencies:
  pip install rasterio h5py laspy[lazrs] numpy tqdm
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INVENTORY = ROOT / "US_data.json"
DEFAULT_US_DATA = ROOT / "US_data"
DEFAULT_OUTPUT = ROOT / "DataBase"
DEFAULT_YEAR = "2023"


def load_inventory(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RuntimeError(f"Inventory JSON not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Inventory JSON is not valid JSON: {path}; {exc}") from exc


def site_from_relative_path(relative_path: str) -> str:
    return relative_path.replace("\\", "/").split("/")[0].upper()


def collect_site_inputs(
    inventory: dict[str, Any],
    us_data_root: Path,
    year: str,
) -> dict[str, dict[str, Path]]:
    sites: dict[str, dict[str, Path]] = {}

    for item in inventory.get("files", []):
        relative_path = item.get("relative_path")
        name = item.get("name", "")
        if not relative_path:
            continue

        site = site_from_relative_path(relative_path)
        current = sites.setdefault(site, {})

        if name == f"{site}_GPP_{year}_30m_utm.tif":
            current["gpp"] = us_data_root / relative_path
        elif name == f"{site}_Lidar_normalized.laz":
            current["lidar"] = us_data_root / relative_path
        elif name == f"{site}_NIS_mosaic.h5":
            current["nis"] = us_data_root / relative_path

    return {
        site: paths
        for site, paths in sorted(sites.items())
        if {"gpp", "lidar", "nis"}.issubset(paths)
    }


def clean_site_output(site_dir: Path, overwrite: bool) -> None:
    if site_dir.exists() and overwrite:
        shutil.rmtree(site_dir)
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "samples").mkdir(exist_ok=True)


def read_gpp(gpp_path: Path):
    import rasterio

    dataset = rasterio.open(gpp_path)
    gpp = dataset.read(1, masked=False)
    return dataset, gpp


def valid_gpp_mask(gpp, nodata) -> Any:
    import numpy as np

    mask = np.isfinite(gpp) & (gpp > 0)
    if nodata is not None:
        mask &= gpp != nodata
    return mask


def find_reflectance_dataset(h5_file):
    if "reflectance" in h5_file:
        return h5_file["reflectance"]

    candidates = []

    def visitor(name, obj):
        shape = getattr(obj, "shape", None)
        if shape is None:
            return
        lower_name = name.lower()
        if "reflectance_data" in lower_name:
            candidates.insert(0, name)
        elif len(shape) == 3 and all(dim > 1 for dim in shape):
            candidates.append(name)

    h5_file.visititems(visitor)
    if not candidates:
        raise RuntimeError("No 3D reflectance-like dataset found in NIS HDF5.")
    return h5_file[candidates[0]]


def reflectance_axes(shape: tuple[int, ...]) -> tuple[int, int, int]:
    if len(shape) != 3:
        raise RuntimeError(f"Expected 3D reflectance data, got shape={shape}")

    # NEON NIS from tile.py is normally (rows, cols, bands). If a future file is
    # stored differently, treat the smallest dimension as bands.
    band_axis = min(range(3), key=lambda axis: shape[axis])
    spatial_axes = [axis for axis in range(3) if axis != band_axis]
    row_axis, col_axis = sorted(spatial_axes)
    return row_axis, col_axis, band_axis


def read_hyperspectral_patch(
    reflectance,
    row_axis: int,
    col_axis: int,
    band_axis: int,
    row0: int,
    row1: int,
    col0: int,
    col1: int,
    scale: bool,
    scale_factor: float | None,
):
    import numpy as np

    src = [slice(None)] * 3
    src[row_axis] = slice(row0, row1)
    src[col_axis] = slice(col0, col1)
    patch = reflectance[tuple(src)]

    if (row_axis, col_axis, band_axis) != (0, 1, 2):
        patch = np.moveaxis(patch, (row_axis, col_axis, band_axis), (0, 1, 2))

    if scale:
        patch = patch.astype("float32")
        if scale_factor and scale_factor != 0:
            patch /= float(scale_factor)

    return patch


def json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    return str(value)


def point_pixel_lookup(las, gpp_dataset, valid_pixels: set[int]):
    import numpy as np

    rows_count = gpp_dataset.height
    cols_count = gpp_dataset.width
    inv_transform = ~gpp_dataset.transform

    point_cols_f, point_rows_f = inv_transform * (las.x, las.y)
    point_cols = np.floor(point_cols_f).astype(np.int32)
    point_rows = np.floor(point_rows_f).astype(np.int32)

    in_grid = (
        (point_cols >= 0)
        & (point_cols < cols_count)
        & (point_rows >= 0)
        & (point_rows < rows_count)
    )
    point_indices = np.where(in_grid)[0]
    point_ids = point_rows[in_grid].astype(np.int64) * cols_count + point_cols[in_grid]

    if valid_pixels:
        wanted = np.fromiter(valid_pixels, dtype=np.int64)
        keep = np.isin(point_ids, wanted)
        point_ids = point_ids[keep]
        point_indices = point_indices[keep]

    if len(point_ids) == 0:
        return {}

    order = np.argsort(point_ids, kind="mergesort")
    sorted_ids = point_ids[order]
    sorted_indices = point_indices[order]

    boundaries = np.flatnonzero(np.diff(sorted_ids)) + 1
    unique_ids = sorted_ids[np.r_[0, boundaries]]
    split_indices = np.split(sorted_indices, boundaries)
    return dict(zip(unique_ids.tolist(), split_indices))


def pixel_bounds(dataset, row: int, col: int) -> tuple[float, float, float, float]:
    left, top = dataset.transform * (col, row)
    right, bottom = dataset.transform * (col + 1, row + 1)
    minx, maxx = sorted((left, right))
    miny, maxy = sorted((bottom, top))
    return minx, miny, maxx, maxy


def write_lidar_subset(las, indices, out_path: Path) -> int:
    import laspy

    subset = laspy.LasData(las.header)
    subset.points = las.points[indices]
    subset.write(out_path)
    return len(indices)


def write_sample_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def build_site_dataset(
    site: str,
    paths: dict[str, Path],
    out_root: Path,
    overwrite: bool,
    scale_hyperspectral: bool,
    progress_position: int = 1,
) -> dict[str, Any]:
    import h5py
    import laspy
    import numpy as np
    from tqdm import tqdm

    start = time.time()
    site_dir = out_root / site
    samples_dir = site_dir / "samples"
    clean_site_output(site_dir, overwrite)

    summary_path = site_dir / "samples.csv"
    if summary_path.exists() and not overwrite:
        return {
            "site": site,
            "status": "skipped_existing",
            "summary": str(summary_path),
        }

    tqdm.write(f"[{site}] loading GPP: {paths['gpp']}")
    gpp_dataset, gpp = read_gpp(paths["gpp"])
    try:
        mask = valid_gpp_mask(gpp, gpp_dataset.nodata)
        valid_rows, valid_cols = np.where(mask)
        valid_pixels = {
            int(row) * gpp_dataset.width + int(col)
            for row, col in zip(valid_rows, valid_cols)
        }

        tqdm.write(f"[{site}] loading normalized LiDAR: {paths['lidar']}")
        las = laspy.read(paths["lidar"])
        tqdm.write(f"[{site}] building LiDAR-to-GPP pixel index...")
        lookup = point_pixel_lookup(las, gpp_dataset, valid_pixels)
        task_pixel_ids = sorted(set(valid_pixels) & set(lookup))
        tqdm.write(
            f"[{site}] valid GPP pixels={len(valid_pixels):,}, "
            f"samples with LiDAR={len(task_pixel_ids):,}"
        )

        tqdm.write(f"[{site}] opening NIS HDF5: {paths['nis']}")
        with h5py.File(paths["nis"], "r") as h5_file:
            reflectance = find_reflectance_dataset(h5_file)
            shape = tuple(reflectance.shape)
            row_axis, col_axis, band_axis = reflectance_axes(shape)
            nis_rows = shape[row_axis]
            nis_cols = shape[col_axis]
            patch_rows = nis_rows / gpp_dataset.height
            patch_cols = nis_cols / gpp_dataset.width
            if not patch_rows.is_integer() or not patch_cols.is_integer():
                raise RuntimeError(
                    f"NIS shape {shape} is not an integer multiple of GPP "
                    f"shape {(gpp_dataset.height, gpp_dataset.width)}"
                )
            patch_rows = int(patch_rows)
            patch_cols = int(patch_cols)

            scale_factor = reflectance.attrs.get("Scale_Factor", None)
            if scale_factor is not None:
                scale_factor = float(np.asarray(scale_factor).reshape(-1)[0])

            rows = []
            sample_bar = tqdm(
                task_pixel_ids,
                desc=f"{site} samples",
                unit="sample",
                position=progress_position,
                leave=True,
                dynamic_ncols=True,
            )
            for sample_idx, pixel_id in enumerate(sample_bar, start=1):
                row = pixel_id // gpp_dataset.width
                col = pixel_id % gpp_dataset.width
                sample_id = f"{site}_{sample_idx:05d}_r{row:03d}_c{col:03d}"
                sample_dir = samples_dir / sample_id
                sample_dir.mkdir(parents=True, exist_ok=True)

                hy_row0 = row * patch_rows
                hy_row1 = hy_row0 + patch_rows
                hy_col0 = col * patch_cols
                hy_col1 = hy_col0 + patch_cols
                patch = read_hyperspectral_patch(
                    reflectance=reflectance,
                    row_axis=row_axis,
                    col_axis=col_axis,
                    band_axis=band_axis,
                    row0=hy_row0,
                    row1=hy_row1,
                    col0=hy_col0,
                    col1=hy_col1,
                    scale=scale_hyperspectral,
                    scale_factor=scale_factor,
                )

                hy_path = sample_dir / "hyperspectral.npy"
                np.save(hy_path, patch)

                lidar_path = sample_dir / "sub_cloud.laz"
                point_count = write_lidar_subset(las, lookup[pixel_id], lidar_path)
                sample_bar.set_postfix(
                    row=int(row),
                    col=int(col),
                    pts=f"{point_count:,}",
                    refresh=False,
                )

                minx, miny, maxx, maxy = pixel_bounds(gpp_dataset, row, col)
                gpp_value = json_safe(gpp[row, col])
                metadata = {
                    "sample_id": sample_id,
                    "site": site,
                    "gpp_value": gpp_value,
                    "gpp_row": int(row),
                    "gpp_col": int(col),
                    "bounds": {
                        "left": minx,
                        "bottom": miny,
                        "right": maxx,
                        "top": maxy,
                    },
                    "crs": gpp_dataset.crs.to_string() if gpp_dataset.crs else None,
                    "hyperspectral_path": hy_path.name,
                    "hyperspectral_shape": list(patch.shape),
                    "hyperspectral_scaled": scale_hyperspectral,
                    "hyperspectral_scale_factor": scale_factor,
                    "lidar_path": lidar_path.name,
                    "lidar_point_count": point_count,
                }
                write_sample_metadata(sample_dir / "metadata.json", metadata)

                rows.append(
                    {
                        "sample_id": sample_id,
                        "site": site,
                        "gpp_value": gpp_value,
                        "gpp_row": int(row),
                        "gpp_col": int(col),
                        "left": minx,
                        "bottom": miny,
                        "right": maxx,
                        "top": maxy,
                        "crs": metadata["crs"],
                        "hyperspectral": str(hy_path.relative_to(site_dir)),
                        "lidar": str(lidar_path.relative_to(site_dir)),
                        "lidar_point_count": point_count,
                    }
                )

        with summary_path.open("w", newline="", encoding="utf-8") as csv_file:
            fieldnames = [
                "sample_id",
                "site",
                "gpp_value",
                "gpp_row",
                "gpp_col",
                "left",
                "bottom",
                "right",
                "top",
                "crs",
                "hyperspectral",
                "lidar",
                "lidar_point_count",
            ]
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    finally:
        gpp_dataset.close()

    elapsed = time.time() - start
    return {
        "site": site,
        "status": "success",
        "samples": len(task_pixel_ids),
        "summary": str(summary_path),
        "elapsed_minutes": elapsed / 60,
    }


def build_site_worker(job: dict[str, Any]) -> dict[str, Any]:
    return build_site_dataset(
        site=job["site"],
        paths=job["paths"],
        out_root=job["out_root"],
        overwrite=job["overwrite"],
        scale_hyperspectral=job["scale_hyperspectral"],
        progress_position=job["progress_position"],
    )


def write_run_summary(out_root: Path, results: list[dict[str, Any]]) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "run_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    from tqdm import tqdm

    parser = argparse.ArgumentParser(
        description="Build GPP-cell datasets from normalized LiDAR and NIS HDF5."
    )
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--us-data", type=Path, default=DEFAULT_US_DATA)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--year", default=DEFAULT_YEAR)
    parser.add_argument("--sites", nargs="+", help="Optional site codes, for example: --sites ABBY RMNP")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of sites to build in parallel. Default: 1. Use carefully because each worker loads one LAZ.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--scale-hyperspectral",
        action="store_true",
        help="Save hyperspectral.npy as float32 reflectance divided by Scale_Factor. Default saves raw int16.",
    )
    args = parser.parse_args()

    inventory = load_inventory(args.inventory.resolve())
    us_data_root = args.us_data.resolve()
    out_root = args.out_root.resolve()
    site_inputs = collect_site_inputs(inventory, us_data_root, args.year)

    if args.sites:
        requested = {site.upper() for site in args.sites}
        site_inputs = {site: paths for site, paths in site_inputs.items() if site in requested}

    if not site_inputs:
        print("No complete site inputs were found.", file=sys.stderr)
        return 1

    jobs = []
    for progress_position, (site, paths) in enumerate(site_inputs.items(), start=1):
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            print(f"[{site}] skip missing files: {missing}", file=sys.stderr)
            continue
        jobs.append(
            {
                "site": site,
                "paths": paths,
                "out_root": out_root,
                "overwrite": args.overwrite,
                "scale_hyperspectral": args.scale_hyperspectral,
                "progress_position": progress_position,
            }
        )

    if not jobs:
        print("No runnable site jobs were found.", file=sys.stderr)
        return 1

    workers = max(1, min(args.workers, len(jobs), os.cpu_count() or 1))
    tqdm.write(f"Sites: {', '.join(job['site'] for job in jobs)}")
    tqdm.write(f"Output: {out_root}")
    tqdm.write(f"Workers: {workers}")
    tqdm.write("LiDAR mode: save one raw normalized sub_cloud.laz per GPP sample")
    tqdm.write("Hyperspectral mode: save one hyperspectral.npy per GPP sample")

    results: list[dict[str, Any]] = []
    if workers == 1:
        for job in tqdm(jobs, desc="Sites", unit="site", position=0, dynamic_ncols=True):
            result = build_site_worker(job)
            results.append(result)
            tqdm.write(f"[{result['site']}] {result['status']}: {result}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(build_site_worker, job): job["site"] for job in jobs}
            future_iter = as_completed(futures)
            for future in tqdm(
                future_iter,
                total=len(futures),
                desc="Sites finished",
                unit="site",
                position=0,
                dynamic_ncols=True,
            ):
                site = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    tqdm.write(f"[{site}] {result['status']}: {result}")
                except Exception as exc:
                    result = {"site": site, "status": "error", "message": str(exc)}
                    results.append(result)
                    tqdm.write(f"[{site}] ERROR: {exc}", file=sys.stderr)
                    write_run_summary(out_root, results)
                    return 1

    write_run_summary(out_root, results)
    tqdm.write(f"Done. Run summary: {out_root / 'run_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
