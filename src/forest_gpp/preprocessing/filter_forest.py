"""
Filter GPP-cell samples to keep forest-like plots using hyperspectral patches.

Input dataset:
  DataBase/<SITE>/samples.csv
  DataBase/<SITE>/samples/<sample_id>/hyperspectral.npy
  DataBase/<SITE>/samples/<sample_id>/sub_cloud.laz
  DataBase/<SITE>/samples/<sample_id>/metadata.json

Output dataset:
  DataBase_forest/<SITE>/samples/<sample_id>/...
  DataBase_forest/<SITE>/samples_forest.csv
  DataBase_forest/<SITE>/samples_rejected.csv
  DataBase_forest/all_samples_forest.csv

The default filter is conservative and rule-based. It uses only hyperspectral
data, as requested. The strict mode is a forest-purity filter, not a
high-closure forest filter:
  - valid reflectance coverage
  - forest-like subpixel fraction
  - non-forest subpixel fractions: bare, artificial/road/building, water/shadow
  - modest mean NDVI floor only to reject obvious non-vegetation
  - red-edge and NIR > red evidence for vegetation
  - normalized LiDAR height structure to distinguish forest from grass/low vegetation

Dependencies:
  pip install numpy tqdm laspy[lazrs]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATABASE = ROOT / "DataBase"
DEFAULT_OUTPUT = ROOT / "DataBase_forest"

WAVELENGTH_START_NM = 380.0
WAVELENGTH_STEP_NM = 5.0
DEFAULT_FOREST_PURITY = 0.95
DEFAULT_MAX_NON_FOREST = 0.05
DEFAULT_MIN_LIDAR_P95 = 3.0
DEFAULT_MIN_CANOPY_FRACTION_2M = 0.10


def band_index(wavelength_nm: float, band_count: int) -> int:
    idx = int(round((wavelength_nm - WAVELENGTH_START_NM) / WAVELENGTH_STEP_NM))
    return max(0, min(idx, band_count - 1))


def safe_divide(numerator, denominator):
    import numpy as np

    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype="float32"),
        where=np.abs(denominator) > 1e-6,
    )


def load_metadata(sample_dir: Path) -> dict[str, Any]:
    path = sample_dir / "metadata.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def reflectance_scale(metadata: dict[str, Any], scale_override: float | None) -> float:
    if scale_override:
        return scale_override
    value = metadata.get("hyperspectral_scale_factor")
    if value:
        return float(value)
    return 10000.0


def compute_forest_metrics(
    hyperspectral_path: Path,
    metadata: dict[str, Any],
    scale_override: float | None,
) -> dict[str, float | int | bool | str]:
    import numpy as np

    patch = np.load(hyperspectral_path, mmap_mode="r")
    if patch.ndim != 3:
        raise RuntimeError(f"Expected 3D hyperspectral patch, got shape={patch.shape}")

    bands = patch.shape[2]
    scale = reflectance_scale(metadata, scale_override)

    band_map = {
        "blue": band_index(490, bands),
        "green": band_index(560, bands),
        "red": band_index(665, bands),
        "red_edge_705": band_index(705, bands),
        "red_edge_740": band_index(740, bands),
        "nir": band_index(865, bands),
        "swir_1240": band_index(1240, bands),
        "swir_1610": band_index(1610, bands),
    }

    selected = {
        name: patch[:, :, idx].astype("float32") / scale
        for name, idx in band_map.items()
    }

    stack = np.stack(list(selected.values()), axis=0)
    valid = np.all(np.isfinite(stack), axis=0) & np.all(stack > 0, axis=0) & np.all(stack < 2.0, axis=0)
    valid_fraction = float(valid.mean())

    if valid.sum() == 0:
        return {
            "forest_like": False,
            "forest_score": 0.0,
            "valid_fraction": valid_fraction,
            "error": "no_valid_reflectance",
        }

    blue = selected["blue"]
    green = selected["green"]
    red = selected["red"]
    red_edge_705 = selected["red_edge_705"]
    red_edge_740 = selected["red_edge_740"]
    nir = selected["nir"]
    swir_1240 = selected["swir_1240"]
    swir_1610 = selected["swir_1610"]

    ndvi = safe_divide(nir - red, nir + red)
    ndre = safe_divide(nir - red_edge_705, nir + red_edge_705)
    ndwi = safe_divide(nir - swir_1240, nir + swir_1240)
    nbr = safe_divide(nir - swir_1610, nir + swir_1610)
    red_edge_rise = safe_divide(red_edge_740 - red, red_edge_740 + red)
    nir_red_ratio = safe_divide(nir, red)
    visible_brightness = (blue + green + red) / 3.0
    total_brightness = (blue + green + red + nir + swir_1240 + swir_1610) / 6.0

    def mean_valid(array) -> float:
        return float(np.nanmean(array[valid]))

    def std_valid(array) -> float:
        return float(np.nanstd(array[valid]))

    vegetation = valid & (ndvi >= 0.45)
    strong_vegetation = valid & (ndvi >= 0.60)
    red_edge_ok = valid & (red_edge_740 > red_edge_705) & (red_edge_705 > red)
    nir_red_ok = valid & (nir_red_ratio >= 1.8)
    moisture_ok = valid & (nbr >= 0.05)
    forest_like = vegetation & red_edge_ok & nir_red_ok & moisture_ok

    water_shadow_like = valid & (
        ((nir < 0.08) & (visible_brightness < 0.08))
        | ((ndvi < 0.15) & (total_brightness < 0.10))
    )
    bare_like = valid & (
        (ndvi < 0.35)
        & (nir_red_ratio < 1.6)
        & (swir_1610 > nir * 0.75)
        & ~water_shadow_like
    )
    artificial_like = valid & (
        (ndvi < 0.30)
        & (visible_brightness > 0.12)
        & (np.abs(blue - red) < 0.08)
        & (np.abs(green - red) < 0.08)
        & ~water_shadow_like
    )
    non_forest_like = valid & ~forest_like
    valid_count = int(valid.sum())

    metrics: dict[str, float | int | bool | str] = {
        "forest_like": False,
        "forest_score": 0.0,
        "valid_fraction": valid_fraction,
        "forest_like_fraction": float(forest_like.sum() / valid_count),
        "non_forest_like_fraction": float(non_forest_like.sum() / valid_count),
        "vegetation_fraction": float(vegetation.sum() / valid_count),
        "strong_vegetation_fraction": float(strong_vegetation.sum() / valid_count),
        "red_edge_fraction": float(red_edge_ok.sum() / valid_count),
        "nir_red_fraction": float(nir_red_ok.sum() / valid_count),
        "moisture_fraction": float(moisture_ok.sum() / valid_count),
        "bare_like_fraction": float(bare_like.sum() / valid_count),
        "artificial_like_fraction": float(artificial_like.sum() / valid_count),
        "water_shadow_fraction": float(water_shadow_like.sum() / valid_count),
        "mean_ndvi": mean_valid(ndvi),
        "std_ndvi": std_valid(ndvi),
        "mean_ndre": mean_valid(ndre),
        "mean_ndwi": mean_valid(ndwi),
        "mean_nbr": mean_valid(nbr),
        "mean_red_edge_rise": mean_valid(red_edge_rise),
        "mean_nir_red_ratio": mean_valid(nir_red_ratio),
        "mean_blue": mean_valid(blue),
        "mean_green": mean_valid(green),
        "mean_red": mean_valid(red),
        "mean_nir": mean_valid(nir),
        "mean_swir_1240": mean_valid(swir_1240),
        "mean_swir_1610": mean_valid(swir_1610),
        "mean_visible_brightness": mean_valid(visible_brightness),
        "mean_total_brightness": mean_valid(total_brightness),
    }

    score = 0.0
    score += 1.0 if metrics["valid_fraction"] >= 0.95 else 0.0
    score += 3.0 * metrics["forest_like_fraction"]
    score += 1.0 if metrics["vegetation_fraction"] >= 0.95 else 0.0
    score += 1.0 if metrics["red_edge_fraction"] >= 0.90 else 0.0
    score += 1.0 if metrics["nir_red_fraction"] >= 0.90 else 0.0
    score += 1.0 if metrics["mean_ndvi"] >= 0.45 else 0.0
    score += 0.75 if metrics["mean_nbr"] >= 0.05 else 0.0
    score -= 2.0 * metrics["bare_like_fraction"]
    score -= 2.0 * metrics["artificial_like_fraction"]
    score -= 2.0 * metrics["water_shadow_fraction"]

    metrics["forest_score"] = float(score)
    return metrics


def compute_lidar_metrics(sample_dir: Path) -> dict[str, float | int | bool | str]:
    import numpy as np

    try:
        import laspy
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'laspy'. Install with: pip install laspy[lazrs]") from exc

    path = sample_dir / "sub_cloud.laz"
    if not path.exists():
        return {
            "lidar_available": False,
            "lidar_point_count": 0,
            "lidar_error": "missing_sub_cloud",
        }

    las = laspy.read(path)
    z = np.asarray(las.z, dtype="float32")
    if z.size == 0:
        return {
            "lidar_available": False,
            "lidar_point_count": 0,
            "lidar_error": "empty_sub_cloud",
        }

    finite = np.isfinite(z)
    z = z[finite]
    if z.size == 0:
        return {
            "lidar_available": False,
            "lidar_point_count": 0,
            "lidar_error": "no_finite_z",
        }

    return {
        "lidar_available": True,
        "lidar_point_count": int(z.size),
        "lidar_z_mean": float(np.mean(z)),
        "lidar_z_std": float(np.std(z)),
        "lidar_z_min": float(np.min(z)),
        "lidar_z_max": float(np.max(z)),
        "lidar_z_p50": float(np.percentile(z, 50)),
        "lidar_z_p75": float(np.percentile(z, 75)),
        "lidar_z_p90": float(np.percentile(z, 90)),
        "lidar_z_p95": float(np.percentile(z, 95)),
        "lidar_z_p99": float(np.percentile(z, 99)),
        "lidar_fraction_above_2m": float(np.mean(z >= 2.0)),
        "lidar_fraction_above_3m": float(np.mean(z >= 3.0)),
        "lidar_fraction_above_5m": float(np.mean(z >= 5.0)),
    }


def pass_default_thresholds(
    metrics: dict[str, Any],
    min_score: float,
    strict: bool,
    forest_purity: float,
    max_non_forest: float,
    min_lidar_p95: float,
    min_canopy_fraction_2m: float,
) -> bool:
    if metrics.get("error"):
        return False
    lidar_ok = (
        metrics.get("lidar_available") is True
        and metrics.get("lidar_z_p95", -9999.0) >= min_lidar_p95
        and metrics.get("lidar_fraction_above_2m", 0.0) >= min_canopy_fraction_2m
    )
    if strict:
        return (
            lidar_ok
            and metrics["valid_fraction"] >= 0.95
            and metrics["non_forest_like_fraction"] <= max_non_forest
            and metrics["mean_ndvi"] >= 0.45
            and metrics["red_edge_fraction"] >= 0.90
            and metrics["nir_red_fraction"] >= 0.90
            and metrics["bare_like_fraction"] <= max_non_forest
            and metrics["artificial_like_fraction"] <= max_non_forest
            and metrics["water_shadow_fraction"] <= max_non_forest
            and metrics["vegetation_fraction"] >= forest_purity
        )
    return (
        lidar_ok
        and metrics["forest_score"] >= min_score
        and metrics["valid_fraction"] >= 0.90
        and metrics["vegetation_fraction"] >= 0.70
        and metrics["mean_ndvi"] >= 0.45
        and metrics["red_edge_fraction"] >= 0.85
        and metrics["bare_like_fraction"] <= 0.05
        and metrics["artificial_like_fraction"] <= 0.05
        and metrics["water_shadow_fraction"] <= 0.05
    )


def read_site_samples(site_dir: Path) -> list[dict[str, str]]:
    csv_path = site_dir / "samples.csv"
    if not csv_path.exists():
        raise RuntimeError(f"Missing site samples.csv: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def sample_dir_from_row(site_dir: Path, row: dict[str, str]) -> Path:
    return site_dir / "samples" / row["sample_id"]


def score_sample(job: dict[str, Any]) -> dict[str, Any]:
    site_dir = Path(job["site_dir"])
    row = job["row"]
    sample_dir = sample_dir_from_row(site_dir, row)
    metadata = load_metadata(sample_dir)
    hyperspectral_path = sample_dir / "hyperspectral.npy"

    try:
        metrics = compute_forest_metrics(
            hyperspectral_path=hyperspectral_path,
            metadata=metadata,
            scale_override=job["scale_override"],
        )
        metrics.update(compute_lidar_metrics(sample_dir))
        keep = pass_default_thresholds(
            metrics,
            job["min_score"],
            job["strict"],
            job["forest_purity"],
            job["max_non_forest"],
            job["min_lidar_p95"],
            job["min_canopy_fraction_2m"],
        )
        status = "forest" if keep else "reject"
    except Exception as exc:
        metrics = {"error": str(exc), "forest_like": False, "forest_score": 0.0}
        keep = False
        status = "error"

    result = dict(row)
    result.update(metrics)
    result["status"] = status
    result["keep"] = keep
    return result


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()

    if mode == "copy":
        shutil.copy2(src, dst)
        return
    if mode == "symlink":
        dst.symlink_to(src.resolve())
        return

    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def materialize_sample(src_sample_dir: Path, dst_sample_dir: Path, mode: str) -> None:
    dst_sample_dir.mkdir(parents=True, exist_ok=True)
    for name in ("hyperspectral.npy", "sub_cloud.laz", "metadata.json"):
        src = src_sample_dir / name
        if src.exists():
            link_or_copy(src, dst_sample_dir / name, mode)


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


def filter_site(job: dict[str, Any]) -> dict[str, Any]:
    from tqdm import tqdm

    site = job["site"]
    src_site_dir = Path(job["src_site_dir"])
    dst_site_dir = Path(job["dst_site_dir"])
    overwrite = job["overwrite"]

    if dst_site_dir.exists() and overwrite:
        shutil.rmtree(dst_site_dir)
    dst_samples_dir = dst_site_dir / "samples"
    dst_samples_dir.mkdir(parents=True, exist_ok=True)

    rows = read_site_samples(src_site_dir)
    score_jobs = [
        {
            "site_dir": str(src_site_dir),
            "row": row,
            "scale_override": job["scale_override"],
            "min_score": job["min_score"],
            "strict": job["strict"],
            "forest_purity": job["forest_purity"],
            "max_non_forest": job["max_non_forest"],
            "min_lidar_p95": job["min_lidar_p95"],
            "min_canopy_fraction_2m": job["min_canopy_fraction_2m"],
        }
        for row in rows
    ]

    results: list[dict[str, Any]] = []
    score_workers = max(1, min(job["score_workers"], len(score_jobs), os.cpu_count() or 1))
    if score_workers == 1:
        iterator = map(score_sample, score_jobs)
        for result in tqdm(iterator, total=len(score_jobs), desc=f"{site} score", unit="sample", position=job["position"]):
            results.append(result)
    else:
        with ProcessPoolExecutor(max_workers=score_workers) as executor:
            futures = [executor.submit(score_sample, item) for item in score_jobs]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"{site} score",
                unit="sample",
                position=job["position"],
            ):
                results.append(future.result())

    kept = [row for row in results if row.get("keep")]
    rejected = [row for row in results if not row.get("keep")]

    if job["materialize"]:
        for row in tqdm(
            kept,
            desc=f"{site} write",
            unit="sample",
            position=job["position"],
            leave=True,
        ):
            src_sample_dir = src_site_dir / "samples" / row["sample_id"]
            dst_sample_dir = dst_samples_dir / row["sample_id"]
            materialize_sample(src_sample_dir, dst_sample_dir, job["link_mode"])

    write_csv(dst_site_dir / "samples_forest.csv", kept)
    write_csv(dst_site_dir / "samples_rejected.csv", rejected)

    return {
        "site": site,
        "input_samples": len(rows),
        "forest_samples": len(kept),
        "rejected_samples": len(rejected),
        "forest_fraction": len(kept) / len(rows) if rows else 0.0,
        "samples_forest_csv": str(dst_site_dir / "samples_forest.csv"),
        "samples_rejected_csv": str(dst_site_dir / "samples_rejected.csv"),
    }


def main() -> int:
    from tqdm import tqdm

    parser = argparse.ArgumentParser(
        description="Filter DataBase samples to forest-like plots using hyperspectral reflectance."
    )
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sites", nargs="+", help="Optional site codes, for example: --sites ABBY RMNP")
    parser.add_argument("--min-score", type=float, default=8.0)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Use stricter thresholds for plots that should be almost entirely forest.",
    )
    parser.add_argument(
        "--forest-purity",
        type=float,
        default=DEFAULT_FOREST_PURITY,
        help="Minimum forest-like subpixel fraction in strict mode. Default: 0.95.",
    )
    parser.add_argument(
        "--max-non-forest",
        type=float,
        default=DEFAULT_MAX_NON_FOREST,
        help="Maximum non-forest-like subpixel fraction in strict mode. Default: 0.05.",
    )
    parser.add_argument(
        "--min-lidar-p95",
        type=float,
        default=DEFAULT_MIN_LIDAR_P95,
        help="Minimum normalized LiDAR p95 height in meters. Default: 3.0.",
    )
    parser.add_argument(
        "--min-canopy-fraction-2m",
        type=float,
        default=DEFAULT_MIN_CANOPY_FRACTION_2M,
        help="Minimum fraction of LiDAR points above 2 m. Default: 0.10.",
    )
    parser.add_argument("--score-workers", type=int, default=None, help="Workers per site for hyperspectral scoring.")
    parser.add_argument("--site-workers", type=int, default=1, help="Number of sites to process in parallel.")
    parser.add_argument("--scale-override", type=float, default=None, help="Reflectance scale factor. Default reads metadata or 10000.")
    parser.add_argument(
        "--link-mode",
        choices=["hardlink", "copy", "symlink"],
        default="copy",
        help="How to materialize kept samples. hardlink is fastest and saves disk when possible.",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Only write CSV manifests; do not create DataBase_forest sample files.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    database = args.database.resolve()
    out_root = args.out_root.resolve()

    site_dirs = sorted(path for path in database.iterdir() if path.is_dir())
    if args.sites:
        requested = {site.upper() for site in args.sites}
        site_dirs = [path for path in site_dirs if path.name.upper() in requested]

    if not site_dirs:
        print(f"No site folders found in {database}", file=sys.stderr)
        return 1

    score_workers = args.score_workers or max(1, (os.cpu_count() or 1) // max(1, args.site_workers))
    jobs = [
        {
            "site": site_dir.name,
            "src_site_dir": str(site_dir),
            "dst_site_dir": str(out_root / site_dir.name),
            "overwrite": args.overwrite,
            "scale_override": args.scale_override,
            "min_score": args.min_score,
            "strict": args.strict,
            "forest_purity": args.forest_purity,
            "max_non_forest": args.max_non_forest,
            "min_lidar_p95": args.min_lidar_p95,
            "min_canopy_fraction_2m": args.min_canopy_fraction_2m,
            "score_workers": score_workers,
            "materialize": not args.manifest_only,
            "link_mode": args.link_mode,
            "position": idx + 1,
        }
        for idx, site_dir in enumerate(site_dirs)
    ]

    site_workers = max(1, min(args.site_workers, len(jobs), os.cpu_count() or 1))
    tqdm.write(f"Input DataBase : {database}")
    tqdm.write(f"Output         : {out_root}")
    tqdm.write(f"Sites          : {', '.join(job['site'] for job in jobs)}")
    tqdm.write(f"Site workers   : {site_workers}")
    tqdm.write(f"Score workers  : {score_workers} per site")
    tqdm.write(f"Min score      : {args.min_score}")
    tqdm.write(f"Strict mode    : {args.strict}")
    tqdm.write(f"Forest purity  : {args.forest_purity}")
    tqdm.write(f"Max non-forest : {args.max_non_forest}")
    tqdm.write(f"Min LiDAR p95  : {args.min_lidar_p95} m")
    tqdm.write(f"Min canopy >2m : {args.min_canopy_fraction_2m}")
    tqdm.write(f"Materialize    : {not args.manifest_only} ({args.link_mode})")

    summaries: list[dict[str, Any]] = []
    if site_workers == 1:
        for job in tqdm(jobs, desc="Sites", unit="site", position=0):
            summaries.append(filter_site(job))
    else:
        with ProcessPoolExecutor(max_workers=site_workers) as executor:
            futures = {executor.submit(filter_site, job): job["site"] for job in jobs}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Sites", unit="site", position=0):
                site = futures[future]
                try:
                    summaries.append(future.result())
                except Exception as exc:
                    summaries.append({"site": site, "status": "error", "message": str(exc)})
                    print(f"[{site}] ERROR: {exc}", file=sys.stderr)
                    return 1

    all_rows: list[dict[str, Any]] = []
    for summary in summaries:
        csv_path = summary.get("samples_forest_csv")
        if not csv_path:
            continue
        path = Path(csv_path)
        if not path.exists() or path.stat().st_size == 0:
            continue
        with path.open("r", encoding="utf-8", newline="") as file:
            all_rows.extend(csv.DictReader(file))

    write_csv(out_root / "all_samples_forest.csv", all_rows)
    (out_root / "forest_filter_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tqdm.write(f"Done. Forest samples: {len(all_rows):,}")
    tqdm.write(f"Summary: {out_root / 'forest_filter_summary.json'}")
    tqdm.write(f"All forest CSV: {out_root / 'all_samples_forest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
