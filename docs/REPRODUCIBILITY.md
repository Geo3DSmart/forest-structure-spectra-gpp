# Reproducibility guide

## Levels of reproduction

1. **Algorithm and contract verification** uses `pytest` and
   `tools/verify_installation.py` on synthetic data. It verifies spatial-block
   fold isolation, additive variance partitioning across repeated partitions,
   Horn parallel analysis and PCA decisions, spatial-error fitting, Moran's $I$
   on the exact fitting weights, VIF diagnostics, Model A--D equations,
   combined SV effect mapping, and REML random-effects pooling.
2. **Analysis reproduction** starts from harmonized 30-m tables and runs each
   RF and SEM experiment independently with the manuscript YAML files in
   `configs/`. Run `tools/audit_local_inputs.py` first to verify column
   contracts and row counts.
3. **US raw-data reconstruction** uses the optional geospatial preprocessing
   stages (`scripts/preprocess_*.py`). It requires the public NEON AOP (2023)
   and GPW uGPP v1 (2023) products and substantial local storage.

Raw Chinese UAV observations are not publicly redistributable, so the third
level is not claimed for China.

## Determinism

All stochastic stages use a base seed of `42`. Stage-specific seeds are derived
from stable SHA-256 labels so results do not depend on Python's randomized hash
seed. Random forests, fold assignments, shifted grids, permutations, Horn null
matrices, bootstrap samples, and Moran permutations are seeded explicitly.

Parallel tree fitting (`n_jobs: -1`) may produce negligible floating-point
differences across operating systems or library versions. The environment files
bound the major dependency versions.

## Expected run time

The full RF spatial validation (10 shifted layouts x 5 folds x 20 permutation
repeats) and 1,000-replicate SEM spatial-block bootstrap are computationally
intensive. Use the configured manuscript settings for reported results; reduced
settings are suitable only for software verification.

## Output contracts

Each script writes into its own output directory together with a
`run_manifest.json`. Outputs from one SEM stage become explicit inputs to the
next stage (`prepare_sem_components.py` -> `run_sem_models.py` ->
`run_sem_bootstrap.py` -> `run_path_meta_analysis.py`). No script searches
historical folders or silently reuses stale files.
