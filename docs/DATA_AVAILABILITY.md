# Data and code availability

This page records the formal product names, versions, access paths, and
licensing for every input used in the associated manuscript, together with the
restrictions that apply to the Chinese UAV acquisitions.

## Response variable: satellite-based GPP

All eight study sites use the same response product: the **Global Pasture Watch
(GPW) Annual uncalibrated Gross Primary Productivity (uGPP) v1** layer at 30 m.
This is a global light-use-efficiency product driven by gap-filled bimonthly
GLAD Landsat analysis-ready data, MOD11A1 land-surface temperature, and CERES
photosynthetically active radiation. Maximum light-use efficiency is fixed at
1 gC m<sup>-2</sup> d<sup>-1</sup> MJ<sup>-1</sup> for all land cover, and
bimonthly estimates are accumulated to annual totals.

| Item | Value |
|---|---|
| Product | GPW Annual uncalibrated GPP (uGPP) v1 |
| Resolution | 30 m |
| Units | gC m<sup>-2</sup> yr<sup>-1</sup> |
| Earth Engine asset | `projects/global-pasture-watch/assets/ggpp-30m/v1/ugpp_m` |
| STAC | <https://stac.openlandmap.org/gpw_ugpp-30m/collection.json> |
| Layer used, China | 2024 annual layer |
| Layer used, US | 2023 annual layer |
| Accessed | March 2026 |
| Licence | CC BY 4.0 |
| Producer | Land and Carbon Lab Global Pasture Watch (WRI) |

Reference:

> Isik, M.S., Parente, L., Consoli, D., Sloat, L., Mesquita, V.V., Ferreira,
> L.G., Sabbatini, S., Stanimirova, R., Teles, N.M., Robinson, N., Costa
> Junior, C., Hengl, T. (2025). Light use efficiency (LUE) based bimonthly
> gross primary productivity (GPP) for global grasslands at 30 m spatial
> resolution (2000-2022). *PeerJ* 13, e19774.
> <https://doi.org/10.7717/peerj.19774>

**Layer selection rationale.** At the US sites the 2023 layer was chosen to
match the NEON AOP acquisition year, so the response and predictors are
contemporaneous. At the Chinese sites the UAV campaign was flown in June 2025
when the 2025 uGPP layer was not yet released, so the 2024 layer was used. This
one-year offset is a known limitation and is why the Chinese results are
interpreted as spatial diagnostics only, not as interannual physiological
responses.

## Chinese UAV dataset (Hebei and Jiangxi)

Satellite-based GPP was obtained from the 2024 GPW annual uGPP v1 product and
retained at its native 30-m resolution.

UAV LiDAR was acquired during the peak growing season in June 2025 using a DJI
Matrice 100 platform equipped with a LiAir VH Pro scanning system (GreenValley
International). Ground returns were classified with the cloth simulation filter
in CloudCompare and point heights were terrain-normalized relative to those
ground returns.

UAV canopy hyperspectral imagery was acquired with a DJI M350 RTK platform
equipped with an X20P hyperspectral camera and represented as 164-band
radiometrically calibrated reflectance cubes. Co-registration between UAV LiDAR
and hyperspectral imagery was performed in ENVI using manually selected control
points, and calibrated reflectance cubes were aggregated to the 30-m uGPP grid.

**Restriction.** Raw UAV LiDAR point clouds and hyperspectral cubes for Hebei
and Jiangxi are not redistributed here. The acquisitions were funded and
commissioned under a project agreement that assigns the raw airborne data to
the host institution, and release requires institutional approval that has not
been granted for public redistribution. The imagery also covers managed forest
holdings whose precise locations are restricted under the survey permit. These
data are available from the corresponding author (`wen.xiao@cug.edu.cn`)
subject to institutional approval.

Because the raw data cannot be released, the Chinese sites enter the public
workflow at the harmonized-table stage. The exact field contract, units, and
identifier convention are documented in
[`data/schemas/harmonized_metrics_columns.csv`](../data/schemas/harmonized_metrics_columns.csv)
so that the analysis can be reproduced on equivalent inputs. `Research_ID` is a
one-based row-major cell identifier using 28 columns for Hebei (1,456 forest
cells) and 12 for Jiangxi (335 forest cells).

## US NEON dataset (ABBY, BONA, DEJU, JERC, RMNP, TALL)

Each site was covered by a 3 km by 3 km airborne mosaic composed of nine
adjacent 1-km tiles from NEON's Airborne Observation Platform (AOP), acquired
in 2023 (4,085 cells at ABBY, 5,105 at BONA, 925 at DEJU, 2,153 at JERC, 270
at RMNP, and 8,533 at TALL after forest filtering). Data included:

1. a 1-m digital terrain model (DTM) from airborne LiDAR;
2. normalized point clouds with approximately 4 points m<sup>-2</sup> ground
   density;
3. NEON Imaging Spectroscopy (NIS) bidirectional reflectance data with 426
   bands, 5 nm spectral resolution, and a 380-2510 nm spectral range;
4. 2023 satellite-based GPP bilinearly reprojected to 30 m in the local UTM
   projection.

| Input | NEON product ID | Access |
|---|---|---|
| Discrete-return LiDAR point cloud | DP1.30003.001 | <https://data.neonscience.org> |
| Digital terrain model, 1 m | DP3.30024.001 | <https://data.neonscience.org> |
| Imaging spectroscopy, bidirectional reflectance | DP3.30006.001 | <https://data.neonscience.org> |

NEON data are provided under the NEON data policy and were accessed in 2025.

Tower GPP used for the site-level benchmark comparison is from the
**AmeriFlux** network (<https://ameriflux.lbl.gov>) under the AmeriFlux CC BY
4.0 data policy, for the six NEON-AmeriFlux site pairs (US-xAB, US-xBN, US-xDJ,
US-xJE, US-xRM, and US-xTA).

Terrestrial ecoregion attribution follows Olson et al. (2001), *BioScience*
51(11), 933-938.

## What this repository distributes

- `results/source_data/` - shareable site-level values underlying the
  manuscript tables and figures (Table 2 variance partitioning, spatial block
  sensitivity, and Table 3 SEM diagnostics).
- `data/schemas/` - required field meanings and units for the harmonized 30-m
  table.
- `data/examples/` - a small synthetic example table for learning the
  interface. Values are not observations.
- `configs/` - the manuscript analysis settings, including site lists, random
  seeds, block widths, and bootstrap replicate counts.
- `src/`, `scripts/`, `tests/`, `tools/` - the analysis implementation,
  experiment entry points, interface tests, and verification utilities.

## What this repository does not distribute

- Raw LiDAR point clouds and hyperspectral imagery for any site.
- Cell-level analysis tables for the Chinese sites, for the restriction reason
  given above.
- Cell-level analysis tables for the US sites. These are not withheld for
  licensing reasons; they are fully reconstructible from the public NEON and
  GPW products using the preprocessing scripts in `scripts/`.

## Licensing and citation

Code is released under the MIT License (see [`LICENSE`](../LICENSE)).
Documentation, schemas, examples, and source-data tables are released under
CC BY 4.0 (see [`LICENSE-DATA`](../LICENSE-DATA)). Citation metadata are in
[`CITATION.cff`](../CITATION.cff).

Analysis code, manuscript configurations, tests, and shareable site-level
source data are archived at
[Geo3DSmart/forest-structure-spectra-gpp](https://github.com/Geo3DSmart/forest-structure-spectra-gpp).
