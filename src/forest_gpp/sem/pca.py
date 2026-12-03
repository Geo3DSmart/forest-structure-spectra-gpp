"""Equal-site PCA, Horn parallel analysis, and hierarchical recomposition."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..constants import SITE_COLUMN, TARGET
from ..rf.splits import stable_seed
from .types import CompositeDefinition, PCAConfig, SelectionResult


def _within_site_z_pool(
    frames: Mapping[str, pd.DataFrame], variables: Sequence[str]
) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    for site, frame in frames.items():
        part = pd.DataFrame(index=frame.index)
        for variable in variables:
            values = pd.to_numeric(frame[variable], errors="coerce")
            sd = float(values.std(ddof=0))
            part[variable] = (values - values.mean()) / sd if sd > 0 else np.nan
        part[SITE_COLUMN] = site
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


def random_null_correlation(n_rows: int, n_variables: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a normal-theory null correlation using Bartlett decomposition."""

    degrees_freedom = n_rows - 1
    if degrees_freedom < n_variables:
        raise ValueError("Horn parallel analysis requires rows > variables")
    bartlett = np.zeros((n_variables, n_variables), dtype=float)
    for row in range(n_variables):
        bartlett[row, row] = math.sqrt(rng.chisquare(degrees_freedom - row))
        if row:
            bartlett[row, :row] = rng.normal(size=row)
    wishart = bartlett @ bartlett.T
    scale = np.sqrt(np.diag(wishart))
    return wishart / np.outer(scale, scale)


def horn_parallel_analysis(
    observed: np.ndarray,
    site_complete_counts: Mapping[str, int],
    config: PCAConfig,
    seed: int,
) -> tuple[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    null = np.empty((config.iterations, len(observed)), dtype=float)
    for iteration in range(config.iterations):
        site_matrices = [
            random_null_correlation(count, len(observed), rng)
            for count in site_complete_counts.values()
        ]
        null[iteration] = np.linalg.eigvalsh(np.mean(site_matrices, axis=0))[::-1]
    critical = np.percentile(null, config.percentile, axis=0)
    retained = 0
    for eigenvalue, threshold in zip(observed, critical):
        if eigenvalue <= threshold:
            break
        retained += 1
    return retained, critical


def pca_statistics(
    region: str,
    group: str,
    role: str,
    indicators: Sequence[str],
    anchor: str,
    pooled: pd.DataFrame,
    sites: Sequence[str],
    config: PCAConfig,
) -> dict[str, Any]:
    indicators = list(indicators)
    counts: dict[str, int] = {}
    correlations: list[np.ndarray] = []
    for site in sites:
        matrix = pooled.loc[pooled[SITE_COLUMN] == site, indicators].dropna().to_numpy(dtype=float)
        counts[site] = len(matrix)
        if len(matrix) < max(5, len(indicators) + 1):
            raise ValueError(f"Insufficient rows for {region}/{site}/{group}/{role}")
        if len(indicators) > 1:
            correlations.append(np.corrcoef(matrix, rowvar=False))
    if len(indicators) == 1:
        eigenvalues = weights = loadings = coverage = np.ones(1)
        retained, critical, ratio = 1, np.array([np.nan]), 1.0
    else:
        regional = np.mean(correlations, axis=0)
        raw_values, vectors = np.linalg.eigh(regional)
        order = np.argsort(raw_values)[::-1]
        eigenvalues = raw_values[order]
        weights = vectors[:, order[0]].astype(float)
        anchor_index = indicators.index(anchor) if anchor in indicators else 0
        if weights[anchor_index] < 0:
            weights *= -1
        weights /= np.linalg.norm(weights)
        ratio = float(max(eigenvalues[0], 0) / np.clip(eigenvalues, 0, None).sum())
        loadings = weights * math.sqrt(max(float(eigenvalues[0]), 0))
        coverage = loadings**2
        retained, critical = horn_parallel_analysis(
            eigenvalues,
            counts,
            config,
            stable_seed(region, group, role, base=config.random_state),
        )
    return {
        "indicators": indicators,
        "anchor": anchor if anchor in indicators else indicators[0],
        "site_complete_counts": counts,
        "eigenvalues": eigenvalues,
        "weights": weights,
        "loadings": loadings,
        "coverage": coverage,
        "variance_ratio": ratio,
        "minimum_coverage": float(np.min(coverage)),
        "parallel_retained": retained,
        "parallel_critical": critical,
    }


def pc1_accepted(statistics: Mapping[str, Any], config: PCAConfig) -> tuple[bool, str]:
    if len(statistics["indicators"]) == 1:
        return True, "single_indicator"
    if statistics["parallel_retained"] != 1:
        return False, f"horn_retained_{statistics['parallel_retained']}"
    ratio = float(statistics["variance_ratio"])
    if ratio >= config.strong_variance:
        return True, "pc1_variance_at_least_80_percent"
    if (
        ratio >= config.minimum_variance
        and statistics["minimum_coverage"] >= config.indicator_coverage
    ):
        return True, "pc1_variance_60_to_80_percent_with_complete_coverage"
    return False, "pc1_failed_variance_or_coverage_rule"


def fit_composite_definition(
    region: str,
    frames: Mapping[str, pd.DataFrame],
    selection: SelectionResult,
    config: PCAConfig,
) -> tuple[CompositeDefinition, pd.DataFrame, pd.DataFrame]:
    grouped = {**selection.sc_groups, **selection.sv_groups}
    variables = [variable for group in grouped.values() for variable in group]
    pooled = _within_site_z_pool(frames, variables)
    loadings: dict[str, dict[str, float]] = {}
    anchors: dict[str, str] = {}
    sources: dict[str, str] = {}
    strategies: dict[str, str] = {}
    details: dict[str, dict[str, Any]] = {}
    originals: dict[str, dict[str, Any]] = {}
    decisions: dict[str, dict[str, Any]] = {}
    sc_dimensions: list[str] = []
    sv_dimensions: list[str] = []
    audit_rows: list[dict[str, object]] = []
    parallel_rows: list[dict[str, object]] = []

    def add_score(
        score: str,
        source_group: str,
        role: str,
        strategy: str,
        stats: Mapping[str, Any],
        acceptance_reason: str,
    ) -> None:
        weight_map = dict(zip(stats["indicators"], map(float, stats["weights"])))
        loadings[score] = weight_map
        anchors[score] = str(stats["anchor"])
        sources[score] = source_group
        strategies[score] = strategy
        details[score] = {
            "source_group": source_group,
            "role": role,
            "strategy": strategy,
            "indicators": list(stats["indicators"]),
            "weights": weight_map,
            "correlation_loadings": dict(zip(stats["indicators"], map(float, stats["loadings"]))),
            "coverage": dict(zip(stats["indicators"], map(float, stats["coverage"]))),
            "variance_ratio": float(stats["variance_ratio"]),
            "parallel_retained": int(stats["parallel_retained"]),
            "acceptance_reason": acceptance_reason,
        }
        for variable in stats["indicators"]:
            audit_rows.append(
                {
                    "region": region,
                    "group": source_group,
                    "score": score,
                    "variable": variable,
                    "weight": weight_map[variable],
                    "strategy": strategy,
                }
            )

    for group, indicators in grouped.items():
        domain = "SC" if group.startswith("SC_") else "SV"
        anchor = selection.anchors.get(group, indicators[0])
        original = pca_statistics(
            region, group, "full", indicators, anchor, pooled, list(frames), config
        )
        accepted, reason = pc1_accepted(original, config)
        coverage_map = dict(zip(indicators, map(float, original["coverage"])))
        originals[group] = {
            "indicators": list(indicators),
            "weights": dict(zip(indicators, map(float, original["weights"]))),
            "coverage": coverage_map,
            "variance_ratio": float(original["variance_ratio"]),
            "parallel_retained": int(original["parallel_retained"]),
        }
        for component, (observed, critical) in enumerate(
            zip(original["eigenvalues"], original["parallel_critical"]), start=1
        ):
            parallel_rows.append(
                {
                    "region": region,
                    "group": group,
                    "role": "full",
                    "component": component,
                    "observed_eigenvalue": float(observed),
                    "null_percentile_eigenvalue": float(critical),
                    "retained": component <= original["parallel_retained"],
                }
            )
        output: list[str] = []
        if accepted:
            add_score(group, group, "full", "single_pc1", original, reason)
            output.append(group)
            decision = "single_pc1"
        else:
            high = [
                variable
                for variable in indicators
                if coverage_map[variable] >= config.indicator_coverage
            ]
            low = [variable for variable in indicators if variable not in high]
            for role, subset in (("high_coverage", high), ("low_coverage", low)):
                if not subset:
                    continue
                if len(subset) == 1:
                    stats = pca_statistics(
                        region, group, role, subset, subset[0], pooled, list(frames), config
                    )
                    score = f"{group}__{role.upper()}__{subset[0]}"
                    add_score(score, group, role, "individual", stats, "single_indicator")
                    output.append(score)
                    continue
                stats = pca_statistics(
                    region,
                    group,
                    role,
                    subset,
                    anchor if anchor in subset else subset[0],
                    pooled,
                    list(frames),
                    config,
                )
                subset_accepted, subset_reason = pc1_accepted(stats, config)
                if subset_accepted:
                    score = f"{group}__PC1_{'high' if role == 'high_coverage' else 'low'}"
                    add_score(score, group, role, "recomposed_pc1", stats, subset_reason)
                    output.append(score)
                else:
                    for variable in subset:
                        individual = pca_statistics(
                            region, group, role, [variable], variable, pooled, list(frames), config
                        )
                        score = f"{group}__{role.upper()}__{variable}"
                        add_score(score, group, role, "individual", individual, subset_reason)
                        output.append(score)
            decision = "hierarchical_recomposition"
        decisions[group] = {
            "decision": decision,
            "output_dimensions": output,
            "full_pc1_variance_ratio": float(original["variance_ratio"]),
            "full_pc1_parallel_retained": int(original["parallel_retained"]),
            "high_coverage_indicators": [
                variable
                for variable in indicators
                if coverage_map[variable] >= config.indicator_coverage
            ],
            "low_coverage_indicators": [
                variable
                for variable in indicators
                if coverage_map[variable] < config.indicator_coverage
            ],
        }
        (sc_dimensions if domain == "SC" else sv_dimensions).extend(output)
    definition = CompositeDefinition(
        region=region,
        group_loadings=loadings,
        group_anchors=anchors,
        score_source_groups=sources,
        score_strategies=strategies,
        score_component_details=details,
        original_group_pc1=originals,
        measurement_decisions=decisions,
        sc_dimensions=sc_dimensions,
        sv_dimensions=sv_dimensions,
    )
    return definition, pd.DataFrame(audit_rows), pd.DataFrame(parallel_rows)


def apply_composite_definition(
    standardized: pd.DataFrame,
    definition: CompositeDefinition,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply fixed regional weights, then standardize scores within each site."""

    result = standardized[["sample_id", "_x", "_y", TARGET]].copy()
    rows: list[dict[str, object]] = []
    for score, weight_map in definition.group_loadings.items():
        indicators = list(weight_map)
        weights = np.array([weight_map[variable] for variable in indicators], dtype=float)
        raw = standardized[indicators].to_numpy(dtype=float) @ weights
        mean = float(np.mean(raw))
        sd = float(np.std(raw, ddof=0))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"Composite score has zero SD: {score}")
        result[score] = (raw - mean) / sd
        rows.append(
            {
                "score": score,
                "source_group": definition.score_source_groups[score],
                "strategy": definition.score_strategies[score],
                "raw_mean": mean,
                "raw_sd_population": sd,
            }
        )
    columns = [
        "sample_id",
        "_x",
        "_y",
        TARGET,
        *definition.sc_dimensions,
        *definition.sv_dimensions,
    ]
    return result[columns], pd.DataFrame(rows)
