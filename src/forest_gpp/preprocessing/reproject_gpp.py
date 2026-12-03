"""
Reproject downloaded GPP GeoTIFFs to each site's DTM CRS.

Inputs:
  GEE_study_areas/uGPP_2023_<SITE>.tif
  US_data.json

Outputs:
  US_data/<SITE>/<SITE>_GPP_2023_30m_utm.tif

The target CRS and bounds come from each site's DTM mosaic metadata in
US_data.json. The target pixel size defaults to 30 meters, which preserves the
meaningful GPP resolution while making the files compatible with DTM/Lidar/NIS
site coordinates.

Dependency:
  pip install rasterio
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GPP_DIR = ROOT / "GEE_study_areas"
DEFAULT_INVENTORY = ROOT / "US_data.json"
DEFAULT_OUT_ROOT = ROOT / "US_data"
DEFAULT_YEAR = "2023"
SITE_RE = re.compile(r"uGPP_(?P<year>\d{4})_(?P<site>[A-Z0-9]+)\.tif$", re.IGNORECASE)


def load_inventory(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RuntimeError(f"Inventory JSON not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Inventory JSON is not valid JSON: {path}; {exc}") from exc


def site_from_relative_path(relative_path: str) -> str:
    return relative_path.replace("\\", "/").split("/")[0].upper()


def collect_dtm_reference(inventory: dict[str, Any]) -> dict[str, dict[str, Any]]:
    references: dict[str, dict[str, Any]] = {}

    for item in inventory.get("files", []):
        if item.get("suffix") != ".tif":
            continue
        name = item.get("name", "")
        if not name.endswith("_DTM_mosaic.tif"):
            continue

        raster = item.get("raster") or {}
        bounds = raster.get("bounds")
        crs = raster.get("crs")
        if not bounds or not crs:
            continue

        site = site_from_relative_path(item.get("relative_path", name))
        references[site] = {
            "site": site,
            "source_file": item.get("relative_path", name),
            "crs": crs,
            "crs_wkt": raster.get("crs_wkt"),
            "bounds": {
                "left": float(bounds["left"]),
                "bottom": float(bounds["bottom"]),
                "right": float(bounds["right"]),
                "top": float(bounds["top"]),
            },
        }

    return dict(sorted(references.items()))


def parse_gpp_name(path: Path) -> tuple[str, str] | None:
    match = SITE_RE.match(path.name)
    if not match:
        return None
    return match.group("site").upper(), match.group("year")


def output_grid(bounds: dict[str, float], resolution: float):
    from rasterio.transform import from_origin

    width = math.ceil((bounds["right"] - bounds["left"]) / resolution)
    height = math.ceil((bounds["top"] - bounds["bottom"]) / resolution)
    transform = from_origin(bounds["left"], bounds["top"], resolution, resolution)
    return transform, width, height


def choose_nodata(source_nodata: float | int | None, dtype: str) -> float | int | None:
    if source_nodata is not None:
        return source_nodata
    if dtype.startswith("float"):
        return -9999.0
    return 0


def reproject_one(
    src_path: Path,
    out_path: Path,
    dtm_reference: dict[str, Any],
    resolution: float,
    overwrite: bool,
) -> Path:
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.warp import reproject
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'rasterio'. Install it with: pip install rasterio") from exc

    if out_path.exists() and not overwrite:
        print(f"skip existing: {out_path}")
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(f"{out_path.stem}.tmp{out_path.suffix}")
    if temp_path.exists():
        temp_path.unlink()

    dst_transform, dst_width, dst_height = output_grid(dtm_reference["bounds"], resolution)
    dst_crs = dtm_reference["crs"]

    try:
        with rasterio.open(src_path) as src:
            nodata = choose_nodata(src.nodata, src.dtypes[0])
            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                crs=dst_crs,
                transform=dst_transform,
                width=dst_width,
                height=dst_height,
                nodata=nodata,
                tiled=True,
                blockxsize=256,
                blockysize=256,
                compress="deflate",
                predictor=2 if src.dtypes[0].startswith("float") else 1,
                bigtiff="IF_SAFER",
            )

            with rasterio.open(temp_path, "w", **profile) as dst:
                for band_idx in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, band_idx),
                        destination=rasterio.band(dst, band_idx),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=src.nodata,
                        dst_transform=dst_transform,
                        dst_crs=dst_crs,
                        dst_nodata=nodata,
                        resampling=Resampling.bilinear,
                    )
                dst.update_tags(
                    source_gpp=src_path.name,
                    target_dtm=dtm_reference.get("source_file", ""),
                    target_resolution_m=str(resolution),
                )

        if out_path.exists():
            out_path.unlink()
        temp_path.replace(out_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproject GPP GeoTIFFs to each site's DTM CRS and 30 m UTM grid."
    )
    parser.add_argument("--gpp-dir", type=Path, default=DEFAULT_GPP_DIR)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--year", default=DEFAULT_YEAR)
    parser.add_argument("--resolution", type=float, default=30.0, help="Target pixel size in meters.")
    parser.add_argument("--sites", nargs="+", help="Optional site codes, for example: --sites ABBY RMNP")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    inventory = load_inventory(args.inventory.resolve())
    dtm_refs = collect_dtm_reference(inventory)

    requested_sites = {site.upper() for site in args.sites} if args.sites else None
    gpp_files = sorted(args.gpp_dir.resolve().glob(f"uGPP_{args.year}_*.tif"))
    if not gpp_files:
        print(f"No GPP files found in {args.gpp_dir} for year {args.year}.", file=sys.stderr)
        return 1

    processed = 0
    for src_path in gpp_files:
        parsed = parse_gpp_name(src_path)
        if not parsed:
            continue
        site, year = parsed
        if requested_sites and site not in requested_sites:
            continue
        if site not in dtm_refs:
            print(f"[{site}] skip: no DTM reference in {args.inventory}", file=sys.stderr)
            continue

        out_path = args.out_root.resolve() / site / f"{site}_GPP_{year}_30m_utm.tif"
        result = reproject_one(
            src_path=src_path,
            out_path=out_path,
            dtm_reference=dtm_refs[site],
            resolution=args.resolution,
            overwrite=args.overwrite,
        )
        ref = dtm_refs[site]
        print(
            f"[{site}] wrote {result} | "
            f"target_crs={ref['crs']} | "
            f"resolution={args.resolution}m | "
            f"bounds=({ref['bounds']['left']}, {ref['bounds']['bottom']}, "
            f"{ref['bounds']['right']}, {ref['bounds']['top']})"
        )
        processed += 1

    if processed == 0:
        print("No matching GPP files were processed.", file=sys.stderr)
        return 1

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
