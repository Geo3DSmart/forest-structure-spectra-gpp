# Manuscript-to-code mapping

| Manuscript section / output | Public entry point | Config | Main implementation |
|---|---|---|---|
| Sec. 2.2--2.3: US EO alignment & metric extraction | `scripts/preprocess_*.py` | CLI flags | `forest_gpp.preprocessing` |
| Sec. 2.2.1 / Fig. 2: uGPP vs AmeriFlux benchmark | `scripts/validate_gpp.py` | `configs/gpp_validation.yml` | `forest_gpp.benchmark.gpp` |
| Sec. 2.4 / Table 2: Repeated RF comparison & variance partition | `scripts/run_rf_comparison.py` | `configs/rf_comparison.yml` | `forest_gpp.rf.comparison` |
| Sec. 2.4 / Fig. 3 / Tables S1--S2: Block sensitivity, random & spatial CV, permutation importance | `scripts/run_rf_within_site.py` | `configs/rf_within_site_{us,china}.yml` | `forest_gpp.rf.validation`, `forest_gpp.rf.splits` |
| Sec. 2.4 / Fig. 4: US LOSO & Chinese reciprocal transfer | `scripts/run_rf_transfer.py` | `configs/rf_transfer_{us,china}.yml` | `forest_gpp.rf.validation.geographic_transfer` |
| Sec. 2.5.1: Outcome-blind SEM screening, equal-site PCA & Horn parallel analysis | `scripts/prepare_sem_components.py` | `configs/sem_components.yml` | `forest_gpp.sem.selection`, `forest_gpp.sem.pca` |
| Sec. 2.5.2 / Table 3 / Fig. 5--6: Spatial-error Models A--D, Moran's $I$, VIF, B/C AIC & BIC | `scripts/run_sem_models.py` | `configs/sem_models.yml` | `forest_gpp.sem.spatial`, `forest_gpp.sem.models` |
| Sec. 2.5.3 / Tables S6--S9: Shifted-grid spatial-block bootstrap (direct, indirect, total, combined SV) | `scripts/run_sem_bootstrap.py` | `configs/sem_bootstrap.yml` | `forest_gpp.sem.bootstrap` |
| Sec. 2.5.3 / Fig. 6b: US 6-site random-effects path synthesis | `scripts/run_path_meta_analysis.py` | `configs/path_meta_analysis.yml` | `forest_gpp.meta.random_effects` |

## Scope notes

- **Excluded plotting & exploratory scripts**: Publication figure rendering and
  exploratory scripts not supporting a reported manuscript result are excluded.
- **Supplementary sensitivity checks (Tables S3--S4)**: The full-spectrum / PCA
  / PLS spectral-representation sensitivity check (requiring raw 426-band NEON
  reflectance cubes) and the standalone canonical correlation analysis (CCA)
  diagnostics are documented in the manuscript Supplementary Material and are
  not bundled as separate entry points in the core pipeline.
