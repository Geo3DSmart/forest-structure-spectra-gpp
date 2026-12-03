"""
Normalize merged LiDAR point-cloud heights by each site's DTM.

Inputs, discovered from US_data.json:
  US_data/<SITE>/<SITE>_DTM_mosaic.tif
  US_data/<SITE>/<SITE>_Lidar_merged.laz

Outputs:
  US_data/<SITE>/<SITE>_Lidar_normalized.laz

Normalization:
  normalized_z = original_z - DTM_elevation_at_point_xy

The output point cloud keeps the original X/Y coordinates and all original LAS
attributes, but replaces Z with height above ground. Points outside the DTM or
on DTM nodata pixels are skipped by default.

Dependencies:
  pip install rasterio laspy[lazrs] numpy tqdm
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INVENTORY = ROOT / "US_data.json"
DEFAULT_US_DATA = ROOT / "US_data"
DEFAULT_CHUNK_SIZE = 5_000_000


def load_inventory(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RuntimeError(f"Inventory JSON not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Inventory JSON is not valid JSON: {path}; {exc}") from exc


def site_from_relative_path(relative_path: str) -> str:
    return relative_path.replace("\\", "/").split("/")[0].upper()


def collect_site_inputs(inventory: dict[str, Any], us_data_root: Path) -> dict[str, dict[str, Path]]:
    sites: dict[str, dict[str, Path]] = {}

    for item in inventory.get("files", []):
        relative_path = item.get("relative_path")
        name = item.get("name", "")
        if not relative_path:
            continue

        site = site_from_relative_path(relative_path)
        site_inputs = sites.setdefault(site, {})

        if name.endswith("_DTM_mosaic.tif"):
            site_inputs["dtm"] = us_data_root / relative_path
        elif name.endswith("_Lidar_merged.laz"):
            site_inputs["lidar"] = us_data_root / relative_path

    return {
        site: paths
        for site, paths in sorted(sites.items())
        if "dtm" in paths and "lidar" in paths
    }


def read_dtm(dtm_path: Path):
    try:
        import rasterio
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'rasterio'. Install it with: pip install rasterio") from exc

    dataset = rasterio.open(dtm_path)
    dtm = dataset.read(1, masked=False)
    nodata = dataset.nodata
    return dataset, dtm, nodata


def dtm_ground_for_points(xs, ys, dataset, dtm, nodata):
    import numpy as np
    from rasterio.transform import rowcol

    rows, cols = rowcol(dataset.transform, xs, ys, op=np.floor)
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)

    valid = (
        (rows >= 0)
        & (rows < dataset.height)
        & (cols >= 0)
        & (cols < dataset.width)
    )

    ground = np.full(xs.shape, np.nan, dtype="float64")
    ground[valid] = dtm[rows[valid], cols[valid]]

    if nodata is not None:
        valid &= ground != nodata
    valid &= np.isfinite(ground)

    return ground, valid


def normalize_site(
    site: str,
    dtm_path: Path,
    lidar_path: Path,
    out_path: Path,
    chunk_size: int,
    overwrite: bool,
    keep_invalid: bool,
    progress_position: int = 0,
    show_progress: bool = True,
) -> Path:
    try:
        import laspy
        import numpy as np
        from tqdm import tqdm
    except ImportError as exc:
        raise RuntimeError("Missing dependency. Install with: pip install laspy[lazrs] numpy tqdm") from exc

    if out_path.exists() and not overwrite:
        print(f"[{site}] skip existing: {out_path}")
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(f"{out_path.stem}.tmp{out_path.suffix}")
    if temp_path.exists():
        temp_path.unlink()

    dataset, dtm, nodata = read_dtm(dtm_path)
    total_in = 0
    total_written = 0
    total_skipped = 0

    try:
        with laspy.open(lidar_path) as reader:
            header = reader.header.copy()
            header.offsets = [header.offsets[0], header.offsets[1], 0.0]

            with laspy.open(temp_path, mode="w", header=header, do_compress=True) as writer:
                progress = tqdm(
                    total=header.point_count,
                    desc=site,
                    unit="pts",
                    unit_scale=True,
                    position=progress_position,
                    disable=not show_progress,
                    leave=True,
                )
                for points in reader.chunk_iterator(chunk_size):
                    total_in += len(points)

                    xs = np.asarray(points.x)
                    ys = np.asarray(points.y)
                    zs = np.asarray(points.z)

                    ground, valid = dtm_ground_for_points(xs, ys, dataset, dtm, nodata)
                    normalized_z = zs - ground

                    if keep_invalid:
                        normalized_z[~valid] = zs[~valid]
                        points.z = normalized_z
                        writer.write_points(points)
                        total_written += len(points)
                    else:
                        valid_points = points[valid]
                        valid_points.z = normalized_z[valid]
                        writer.write_points(valid_points)
                        total_written += len(valid_points)
                        total_skipped += int((~valid).sum())

                    progress.set_postfix(
                        written=f"{total_written:,}",
                        skipped=f"{total_skipped:,}",
                    )
                    progress.update(len(points))
                progress.close()

        if out_path.exists():
            out_path.unlink()
        temp_path.replace(out_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    finally:
        dataset.close()

    print(
        f"[{site}] done: input={total_in:,}, written={total_written:,}, "
        f"skipped={total_skipped:,}, output={out_path}"
    )
    return out_path


def normalize_site_worker(job: dict[str, Any]) -> tuple[str, str]:
    out_path = normalize_site(
        site=job["site"],
        dtm_path=job["dtm_path"],
        lidar_path=job["lidar_path"],
        out_path=job["out_path"],
        chunk_size=job["chunk_size"],
        overwrite=job["overwrite"],
        keep_invalid=job["keep_invalid"],
        progress_position=job["progress_position"],
        show_progress=job["show_progress"],
    )
    return job["site"], str(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize each site's merged LiDAR LAZ by its DTM mosaic."
    )
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--us-data", type=Path, default=DEFAULT_US_DATA)
    parser.add_argument("--sites", nargs="+", help="Optional site codes, for example: --sites ABBY RMNP")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of sites to process in parallel. Default: min(site_count, CPU cores). Use 1 for serial.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--keep-invalid",
        action="store_true",
        help="Keep points outside DTM/nodata pixels with original Z. Default: skip them.",
    )
    args = parser.parse_args()

    inventory = load_inventory(args.inventory.resolve())
    us_data_root = args.us_data.resolve()
    site_inputs = collect_site_inputs(inventory, us_data_root)

    if args.sites:
        requested = {site.upper() for site in args.sites}
        site_inputs = {site: paths for site, paths in site_inputs.items() if site in requested}

    if not site_inputs:
        print("No sites with both DTM and merged LiDAR were found.", file=sys.stderr)
        return 1

    jobs = []
    for position, (site, paths) in enumerate(site_inputs.items()):
        dtm_path = paths["dtm"]
        lidar_path = paths["lidar"]
        missing = [str(path) for path in (dtm_path, lidar_path) if not path.exists()]
        if missing:
            print(f"[{site}] skip missing files: {missing}", file=sys.stderr)
            continue

        out_path = us_data_root / site / f"{site}_Lidar_normalized.laz"
        jobs.append(
            {
                "site": site,
                "dtm_path": dtm_path,
                "lidar_path": lidar_path,
                "out_path": out_path,
                "chunk_size": args.chunk_size,
                "overwrite": args.overwrite,
                "keep_invalid": args.keep_invalid,
                "progress_position": position,
                "show_progress": True,
            }
        )

    if not jobs:
        print("No runnable jobs were found.", file=sys.stderr)
        return 1

    workers = args.workers or min(len(jobs), os.cpu_count() or 1)
    workers = max(1, min(workers, len(jobs)))

    print(f"Sites: {', '.join(job['site'] for job in jobs)}")
    print(f"Workers: {workers}")
    print(f"Chunk size: {args.chunk_size:,} points")

    if workers == 1:
        for job in jobs:
            normalize_site_worker(job)
    else:
        try:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {executor.submit(normalize_site_worker, job): job["site"] for job in jobs}
                for future in as_completed(futures):
                    site = futures[future]
                    try:
                        _, out_path = future.result()
                        print(f"[{site}] finished: {out_path}")
                    except Exception as exc:
                        print(f"[{site}] ERROR: {exc}", file=sys.stderr)
                        return 1
        except KeyboardInterrupt:
            print("\nInterrupted by user. Partial .tmp files can be ignored or deleted.", file=sys.stderr)
            return 130

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
