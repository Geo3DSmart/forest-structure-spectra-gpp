# Manuscript source data

These tables contain site-level values reported in the final manuscript across
the eight study sites (two Chinese UAV sites and six US NEON sites). They are
provided for auditing and reuse under CC BY 4.0. Cell-level observations are not
included.

- `rf_variance_partition.csv`: site-level RF combined-model $R^2$ and additive
  variance partitioning components (unique SC, unique SV, shared SC--SV),
  averaged across five random five-fold partitions (Manuscript Table 2).
- `rf_block_sensitivity.csv`: combined-model spatial-block CV $R^2$ across
  candidate block widths (US unweighted six-site means at 300/600/900 m; Chinese
  site values at 90/150/300 m).
- `sem_site_diagnostics.csv`: Model C GPP-equation spatial-error parameter
  ($\lambda_{\mathrm{GPP}}$), structural-residual and innovation Moran's $I$,
  and Model C minus Model B $\Delta\mathrm{AIC}$ and $\Delta\mathrm{BIC}$
  (Manuscript Table 3).
