"""Configuration and result types for SEM measurement construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SelectionConfig:
    max_missing_fraction: float = 0.10
    min_variance: float = 1e-12
    sc_correlation_threshold: float = 0.90
    sv_correlation_threshold: float = 0.95
    global_correlation_threshold: float = 0.999
    min_sv_indicators: int = 2
    outlier_iqr_multiplier: float = 2.0
    absurd_abs: float = 1e12


@dataclass(frozen=True)
class PCAConfig:
    iterations: int = 1000
    percentile: float = 95.0
    strong_variance: float = 0.80
    minimum_variance: float = 0.60
    indicator_coverage: float = 0.40
    random_state: int = 42


@dataclass(frozen=True)
class SpatialErrorConfig:
    neighbors: int = 8
    lambda_bound: float = 0.95
    lambda_tolerance: float = 1e-3
    optimizer_iterations: int = 40
    moran_permutations: int = 999
    random_state: int = 42


@dataclass(frozen=True)
class SelectionResult:
    region: str
    sc_groups: dict[str, list[str]]
    sv_groups: dict[str, list[str]]
    sc_indicators: list[str]
    sv_indicators: list[str]
    anchors: dict[str, str]
    screening_log: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class CompositeDefinition:
    region: str
    group_loadings: dict[str, dict[str, float]]
    group_anchors: dict[str, str]
    score_source_groups: dict[str, str]
    score_strategies: dict[str, str]
    score_component_details: dict[str, dict[str, Any]]
    original_group_pc1: dict[str, dict[str, Any]]
    measurement_decisions: dict[str, dict[str, Any]]
    sc_dimensions: list[str]
    sv_dimensions: list[str]
