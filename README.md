# Forest Structure, Spectra, and Satellite-Based GPP

[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)

Official analysis code, manuscript configurations, unit tests, and shareable site-level source data for:

> **Disentangling the coupled explanatory roles of forest structural complexity and spectral variables in satellite-based GPP across forest sites**
> Zheng Xu, Yuqi Lei, Guang Zheng, Wen Xiao\*, Lunche Wang, Shaoqiang Wang
> *International Journal of Applied Earth Observation and Geoinformation* (2026)

---

## Overview

Combining LiDAR-derived **structural complexity (SC)** with imaging-spectroscopy **spectral variables (SV)** improves forest gross primary productivity (GPP) estimation, yet how much of their explanatory power is unique versus shared—and how SC and SV relate to GPP across contrasting forests—remains poorly resolved.

This repository implements the core analytical framework applied across **eight forest sites** (two Chinese UAV sites and six US NEON sites) at 30-m resolution:

1. **Satellite GPP benchmarking** against co-located AmeriFlux eddy-covariance towers (*r* = 0.92, *p* = 0.010, *n* = 6).
2. **Random forest (RF) modeling and additive variance partitioning** under repeated random 5-fold CV, shifted-grid spatial-block CV, and cross-site geographic transfer. Across the eight sites, the **shared SC–SV component averaged 72.1%** of explained GPP variation (vs. 13.7% unique SC and 14.3% unique SV).
3. **Spatial piecewise structural equation modeling (SEM)** comparing four association structures (Models A–D) with concentrated-ML spatial-error regression, shifted-grid spatial-block bootstrap (1,000 replicates), collinearity (VIF) and combined-SV-effect diagnostics, and **REML random-effects cross-site synthesis** across the six US sites.

---

## Study Area

The study spans **two Chinese UAV forest sites** (Hebei, Jiangxi) and **six US NEON forest sites** (ABBY, BONA, DEJU, JERC, RMNP, TALL) across boreal, temperate, montane, and subtropical forest biomes.

[![Study-area map for the two Chinese UAV sites and six US NEON forest sites](docs/assets/Study_Area_Map_China_US.png)](docs/assets/Study_Area_Map_China_US.pdf)

*Click the map to open the publication-quality PDF.*

### Observations and Products

| Role | China (Hebei, Jiangxi) | US (6 NEON sites: ABBY, BONA, DEJU, JERC, RMNP, TALL) |
|---|---|---|
| **Response: GPP** | GPW annual uGPP v1, 2024 layer, native 30 m | GPW annual uGPP v1, 2023 layer, bilinearly reprojected to 30 m UTM |
| **Structure (SC)** | UAV LiDAR, DJI Matrice 100 + LiAir VH Pro, June 2025 | NEON AOP LiDAR (DP1.30003.001, ~4 pts m<sup>-2</sup>) + 1-m DTM (DP3.30024.001), 2023 |
| **Spectra (SV)** | UAV HSI, DJI M350 RTK + X20P, 164-band reflectance cubes | NEON NIS bidirectional reflectance (DP3.30006.001, 426 bands, 380–2510 nm), 2023 |
| **Spatial extent** | 2.0 km<sup>2</sup> (Hebei, 1,456 cells); 0.9 km<sup>2</sup> (Jiangxi, 335 cells) | 3 km × 3 km mosaic per site (nine 1-km tiles; 270–8,533 forest cells/site) |

All eight sites use the **Global Pasture Watch (GPW) Annual uncalibrated GPP (uGPP) v1** 30-m layer, distributed under CC BY 4.0 via Google Earth Engine asset `projects/global-pasture-watch/assets/ggpp-30m/v1/ugpp_m` (Isik et al., 2025, *PeerJ* 13, e19774, <https://doi.org/10.7717/peerj.19774>). At the US sites, the 2023 layer matches the NEON AOP acquisition year; at the Chinese sites, the 2024 layer was the latest available at the time of the June 2025 UAV campaign, so Chinese results are interpreted as spatial diagnostics only.

Full product identifiers, versions, access links, licensing, and Chinese UAV data-access restrictions are documented in [docs/DATA_AVAILABILITY.md](docs/DATA_AVAILABILITY.md).

---

## Repository Layout

```text
.
├── configs/                 # Manuscript YAML settings & frozen SEM indicator selection
├── data/
│   ├── examples/            # Small synthetic 30-m table for interface testing
│   └── schemas/             # Harmonized 30-m table column contract & units
├── docs/                    # Data availability, method mapping, reproducibility guide, map assets
├── results/source_data/     # Shareable site-level manuscript tables (CC BY 4.0)
├── scripts/                 # Independent experiment & optional preprocessing CLI entry points
├── src/forest_gpp/          # Core Python package (rf, sem, meta, benchmark, preprocessing)
├── tests/                   # Unit and synthetic smoke tests
├── tools/                   # Installation check & local input contract auditor
├── CITATION.cff             # Citation metadata
├── environment.yml          # Conda environment (includes geospatial preprocessing stack)
└── pyproject.toml           # Package metadata and dependencies
```

---

## Quick Start

Python **3.9 or newer** is required.

### Option A: Analysis from harmonized 30-m tables (recommended)

```bash
python -m pip install -e ".[test]"
pytest
python tools/verify_installation.py
```

> **Important:** Install the package in editable mode with `pip install -e ".[test]"` before running `pytest` or any script so that `forest_gpp` is importable.

### Option B: Full environment (including optional US geospatial preprocessing)

```bash
conda env create -f environment.yml
conda activate forest-gpp
python -m pip install -e ".[test]"
pytest
```

### Auditing local input tables

Before running full experiments on local data, verify column schemas, row counts, and SEM measurement contracts:

```bash
python tools/audit_local_inputs.py \
  --us-metrics-root data/processed/us_metrics \
  --china-root data/processed/china \
  --sem-selection configs/sem_fixed_selection.json
```

---

## Data Placement

The default configurations expect local, git-ignored harmonized 30-m tables at:

```text
data/processed/us_metrics/<SITE>/<SITE>_metrics.csv   # ABBY, BONA, DEJU, JERC, RMNP, TALL
data/processed/china/hebei/final_complete_data_V3.xlsx
data/processed/china/jiangxi/final_complete_data_V4.xlsx
```

Paths can be customized in a copied YAML file. Do not commit raw Earth-observation files or private/large tables. See [data/README.md](data/README.md) and [data/schemas/harmonized_metrics_columns.csv](data/schemas/harmonized_metrics_columns.csv) for the exact field contract.

---

## Running the Experiments

There is deliberately no monolithic "one-click" script. Each analysis is an independent command with explicit inputs, outputs, and a `run_manifest.json` audit log.

### 1. Satellite GPP benchmark (6 US NEON–AmeriFlux pairs)

Complete the local AmeriFlux CSV and uGPP raster paths in `configs/gpp_validation.yml`, then run:

```bash
python scripts/validate_gpp.py --config configs/gpp_validation.yml
```

### 2. RF model comparison and additive variance partitioning

```bash
python scripts/run_rf_comparison.py --config configs/rf_comparison.yml
```

Runs 5 repeated random 5-fold partitions across all 8 sites for SC-only, SV-only, and SC+SV models, outputting out-of-fold predictions, per-repeat metrics, and averaged variance-partitioning tables.

### 3. RF block sensitivity and within-site spatial validation

```bash
python scripts/run_rf_within_site.py --config configs/rf_within_site_us.yml
python scripts/run_rf_within_site.py --config configs/rf_within_site_china.yml
```

Evaluates candidate block widths (US: 300/600/900 m → 600 m; China: 90/150/300 m → 150 m), repeated random 5-fold CV (5 repeats), shifted-grid spatial-block 5-fold CV (10 layouts), and spatially held-out permutation importance (20 repeats).

### 4. RF geographic transfer

```bash
python scripts/run_rf_transfer.py --config configs/rf_transfer_us.yml
python scripts/run_rf_transfer.py --config configs/rf_transfer_china.yml
```

Performs leave-one-site-out (LOSO) transfer across the six US sites and reciprocal transfer between Hebei and Jiangxi without target-site recalibration.

### 5. SEM measurement components

```bash
python scripts/prepare_sem_components.py --config configs/sem_components.yml
```

Applies outcome-blind IQR filtering, validates the frozen regional indicator sets ([configs/sem_fixed_selection.json](configs/sem_fixed_selection.json)), runs equal-site PCA with Horn parallel analysis (1,000 iterations), and writes site-standardized SC and SV composite scores.

### 6. Spatial piecewise SEM (Models A–D)

```bash
python scripts/run_sem_models.py --config configs/sem_models.yml
```

Fits every endogenous equation via concentrated maximum-likelihood spatial-error regression (|*λ*| ≤ 0.95) with a sparse symmetrically normalized binary 8-nearest-neighbor matrix **W**. Outputs standardized paths, fixed-structure *R*<sup>2</sup>, spatial *λ*, structural-residual and innovation Moran's *I* (computed on the same **W**, 999 permutations), GPP-equation VIFs, direct/indirect/total/combined-SV effects, and formal Model B vs. Model C AIC/BIC comparisons.

### 7. Spatial-block bootstrap (Models B & C)

```bash
python scripts/run_sem_bootstrap.py --config configs/sem_bootstrap.yml
```

Runs 1,000 replicates across 10 shifted block layouts (600-m US blocks; 150-m blocks at both Hebei and Jiangxi), rebuilding block-diagonal **W** within each drawn block copy while holding measurement definitions, PCA weights, and full-sample equation-specific *λ* fixed.

### 8. Cross-site path synthesis (6 US sites)

```bash
python scripts/run_path_meta_analysis.py --config configs/path_meta_analysis.yml
```

Pools the 17 common US Model C paths using REML random effects, modified Knapp–Hartung 95% confidence intervals, 95% prediction intervals, *I*<sup>2</sup> heterogeneity, and Benjamini–Hochberg FDR adjustment (*q*<sub>FDR</sub>).

### Optional: US Earth-observation preprocessing

To reconstruct US 30-m harmonized tables from public NEON AOP (2023) and GPW uGPP v1 (2023) products, run the five independent preprocessing stages; pass `--help` to inspect required paths and options:

```bash
python scripts/preprocess_reproject_gpp.py --help
python scripts/preprocess_normalize_lidar.py --help
python scripts/preprocess_build_cells.py --help
python scripts/preprocess_filter_forest.py --help
python scripts/preprocess_compute_metrics.py --help
```

---

## Reproducibility Boundaries

- **US sites:** All raw source products (NEON AOP, GPW uGPP v1, AmeriFlux) are publicly available and can be reconstructed end-to-end with the preprocessing and analysis scripts in this repository.
- **Chinese sites:** Raw UAV LiDAR point clouds and hyperspectral cubes are restricted under the host institution's project agreement and survey permit; they are available from the corresponding author ([wen.xiao@cug.edu.cn](mailto:wen.xiao@cug.edu.cn)) subject to institutional approval.
- **Synthetic tests:** `pytest` and `tools/verify_installation.py` verify interfaces, fold isolation, and statistical invariants on synthetic inputs; they are not numerical regression tests against restricted observations.

---

## Citation

If you use this code or source data, please cite the accompanying article (see also [CITATION.cff](CITATION.cff)):

```bibtex
@article{xu2026disentangling,
  title   = {Disentangling the coupled explanatory roles of forest structural complexity and spectral variables in satellite-based GPP across forest sites},
  author  = {Xu, Zheng and Lei, Yuqi and Zheng, Guang and Xiao, Wen and Wang, Lunche and Wang, Shaoqiang},
  journal = {International Journal of Applied Earth Observation and Geoinformation},
  year    = {2026}
}
```

## License

- **Code:** [MIT License](LICENSE)
- **Documentation, schemas, examples, and source-data tables:** [CC BY 4.0](LICENSE-DATA)
