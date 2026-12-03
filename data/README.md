# Data inputs

The repository intentionally excludes raw Earth-observation products and
cell-level analysis tables. Formal product names, versions, access paths,
licences, and the restriction that applies to the Chinese UAV data are recorded
in [`docs/DATA_AVAILABILITY.md`](../docs/DATA_AVAILABILITY.md).

## Response variable

All eight study sites use the GPW Annual uncalibrated GPP (uGPP) v1 product at
30 m (Earth Engine asset
`projects/global-pasture-watch/assets/ggpp-30m/v1/ugpp_m`, CC BY 4.0): the 2024
annual layer for the two Chinese sites and the 2023 annual layer for the six US
sites. Cite Isik et al. (2025), *PeerJ* 13, e19774,
<https://doi.org/10.7717/peerj.19774>.

## US data (ABBY, BONA, DEJU, JERC, RMNP, TALL)

The optional preprocessing scripts expect annual uGPP rasters, NEON aerial
LiDAR (`DP1.30003.001`), NEON imaging spectroscopy (`DP3.30006.001`), and 1-m
digital terrain models (`DP3.30024.001`), all from the 2023 AOP acquisitions.
The primary analysis scripts accept the resulting
`data/processed/us_metrics/<SITE>/<SITE>_metrics.csv` tables.

The GPP reprojection stage expects annual uGPP rasters named
`uGPP_<YEAR>_<SITE>.tif` and writes `<SITE>_GPP_<YEAR>_30m_utm.tif` in the
local DTM coordinate reference system.

## Chinese data (Hebei, Jiangxi)

The RF and SEM scripts accept one workbook per site. `Research_ID` is treated
as a one-based row-major cell identifier on the 30-m uGPP grid, using 28
columns for Hebei (1,456 forest cells) and 12 for Jiangxi (335 forest cells).
Raw UAV LiDAR (DJI Matrice 100 with LiAir VH Pro, June 2025) and 164-band
hyperspectral imagery (DJI M350 RTK with X20P) are not distributed in this
repository; they are restricted by the project agreement and survey permit
described in [`docs/DATA_AVAILABILITY.md`](../docs/DATA_AVAILABILITY.md). Use
institutionally approved copies or request access from the corresponding author.

## Public files in this repository

- `examples/harmonized_metrics_example.csv`: synthetic rows for learning the
  interface; values are not observations.
- `schemas/harmonized_metrics_columns.csv`: required field meanings and units.
- `../results/source_data/`: shareable site-level values reported in the
  manuscript (Table 2, block sensitivity, and Table 3).

Never commit files under `data/raw/`, `data/interim/`, or `data/processed/`.
