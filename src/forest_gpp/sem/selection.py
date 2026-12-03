"""Outcome-blind row filtering and regional indicator screening."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..constants import SEM_SC_GROUPS, SEM_SV_GROUPS, TARGET, sem_candidate_variables
from .types import SelectionConfig, SelectionResult


def filter_predictor_outliers(
    frame: pd.DataFrame,
    config: SelectionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove rows outside site-specific Q1 +/- k IQR for any predictor.

    The response is used only to remove missing or negative records; it is not
    included in the predictor-quality fences.
    """

    data = frame.copy()
    numeric = [*sem_candidate_variables(), TARGET, "_x", "_y"]
    for variable in numeric:
        if variable in data:
            data[variable] = pd.to_numeric(data[variable], errors="coerce")
            data.loc[data[variable].abs() > config.absurd_abs, variable] = np.nan
    data = data.dropna(subset=[TARGET, "_x", "_y"])
    data = data.loc[data[TARGET] >= 0].copy()
    flagged = pd.Series(False, index=data.index)
    triggers: dict[object, list[str]] = {}
    for variable in sem_candidate_variables():
        if variable not in data:
            continue
        finite = data[variable].dropna()
        if finite.empty:
            continue
        q1, q3 = (float(value) for value in finite.quantile([0.25, 0.75]))
        iqr = q3 - q1
        lower = q1 - config.outlier_iqr_multiplier * iqr
        upper = q3 + config.outlier_iqr_multiplier * iqr
        current = data[variable].notna() & ((data[variable] < lower) | (data[variable] > upper))
        flagged |= current
        for index in data.index[current]:
            triggers.setdefault(index, []).append(variable)
    audit = pd.DataFrame(
        [
            {
                "sample_id": data.loc[index, "sample_id"] if "sample_id" in data else index,
                "triggering_predictors": "|".join(variables),
                "n_triggering_predictors": len(variables),
                "target_used_for_filter": False,
            }
            for index, variables in triggers.items()
        ]
    )
    return data.loc[~flagged].reset_index(drop=True), audit


def equal_site_mean_correlation(
    frames: Mapping[str, pd.DataFrame], variables: Sequence[str]
) -> pd.DataFrame:
    matrices: list[np.ndarray] = []
    for site, frame in frames.items():
        correlation = frame[list(variables)].apply(pd.to_numeric, errors="coerce").corr()
        if (
            correlation.shape != (len(variables), len(variables))
            or not np.isfinite(correlation).all().all()
        ):
            raise ValueError(f"Non-finite correlation matrix for {site}: {list(variables)}")
        matrices.append(correlation.to_numpy(dtype=float))
    mean = np.mean(matrices, axis=0)
    return pd.DataFrame(mean, index=variables, columns=variables)


def _correlation_components(
    variables: Sequence[str], correlation: pd.DataFrame, threshold: float
) -> list[list[str]]:
    remaining = set(variables)
    components: list[list[str]] = []
    while remaining:
        seed = next(variable for variable in variables if variable in remaining)
        stack = [seed]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(
                other
                for other in variables
                if other not in component
                and abs(float(correlation.loc[current, other])) >= threshold
            )
        remaining -= component
        components.append([variable for variable in variables if variable in component])
    return components


def _screen_group(
    region: str,
    group: str,
    candidates: Sequence[str],
    frames: Mapping[str, pd.DataFrame],
    threshold: float,
    minimum: int,
    config: SelectionConfig,
) -> tuple[list[str], list[dict[str, object]]]:
    log: list[dict[str, object]] = []
    eligible: list[str] = []
    completeness: dict[str, float] = {}
    priority = {variable: index for index, variable in enumerate(candidates)}
    for variable in candidates:
        if any(variable not in frame for frame in frames.values()):
            log.append(
                {
                    "region": region,
                    "group": group,
                    "variable": variable,
                    "decision": "drop",
                    "reason": "missing_column",
                }
            )
            continue
        missing = [
            float(pd.to_numeric(frame[variable], errors="coerce").isna().mean())
            for frame in frames.values()
        ]
        variances = [
            float(pd.to_numeric(frame[variable], errors="coerce").var(ddof=0))
            for frame in frames.values()
        ]
        if max(missing) > config.max_missing_fraction:
            log.append(
                {
                    "region": region,
                    "group": group,
                    "variable": variable,
                    "decision": "drop",
                    "reason": "missingness",
                }
            )
            continue
        if any(not np.isfinite(value) or value <= config.min_variance for value in variances):
            log.append(
                {
                    "region": region,
                    "group": group,
                    "variable": variable,
                    "decision": "drop",
                    "reason": "near_zero_variance",
                }
            )
            continue
        eligible.append(variable)
        completeness[variable] = 1 - float(np.mean(missing))
    if len(eligible) < minimum:
        raise ValueError(f"{region}/{group}: only {len(eligible)} eligible indicators")
    correlation = equal_site_mean_correlation(frames, eligible)
    retained: list[str] = []
    dropped: list[str] = []
    for component in _correlation_components(eligible, correlation, threshold):
        representative = max(
            component,
            key=lambda variable: (
                completeness[variable],
                float(
                    np.mean(
                        [
                            abs(correlation.loc[variable, other])
                            for other in component
                            if other != variable
                        ]
                    )
                )
                if len(component) > 1
                else 1.0,
                -priority[variable],
            ),
        )
        retained.append(representative)
        for variable in component:
            if variable != representative:
                dropped.append(variable)
                log.append(
                    {
                        "region": region,
                        "group": group,
                        "variable": variable,
                        "decision": "drop",
                        "reason": f"represented_by:{representative}",
                    }
                )
    for variable in sorted(dropped, key=priority.get):
        if len(retained) >= minimum:
            break
        retained.append(variable)
        log.append(
            {
                "region": region,
                "group": group,
                "variable": variable,
                "decision": "retain",
                "reason": "minimum_group_size",
            }
        )
    retained.sort(key=priority.get)
    return retained, log


def _screen_global_collinearity(
    region: str,
    groups: dict[str, list[str]],
    frames: Mapping[str, pd.DataFrame],
    config: SelectionConfig,
) -> tuple[dict[str, list[str]], list[dict[str, object]]]:
    """Remove near-duplicate indicators across ecological groups."""

    result = {group: list(variables) for group, variables in groups.items()}
    log: list[dict[str, object]] = []
    protected: set[frozenset[str]] = set()
    while True:
        variables = [variable for values in result.values() for variable in values]
        correlation = equal_site_mean_correlation(frames, variables).abs()
        pairs = [
            (left, right, float(correlation.loc[left, right]))
            for index, left in enumerate(variables)
            for right in variables[index + 1 :]
            if float(correlation.loc[left, right]) >= config.global_correlation_threshold
            and frozenset((left, right)) not in protected
        ]
        if not pairs:
            break
        left, right, value = max(pairs, key=lambda item: item[2])
        left_group = next(group for group, values in result.items() if left in values)
        right_group = next(group for group, values in result.items() if right in values)

        def removable(variable: str, group: str) -> bool:
            minimum = config.min_sv_indicators if group.startswith("SV_") else 1
            return len(result[group]) > minimum

        candidates = [
            (variable, group)
            for variable, group in [(left, left_group), (right, right_group)]
            if removable(variable, group)
        ]
        if not candidates:
            protected.add(frozenset((left, right)))
            log.append(
                {
                    "region": region,
                    "group": f"{left_group}|{right_group}",
                    "variable": f"{left}|{right}",
                    "decision": "retain",
                    "reason": f"global_abs_r={value:.6g};minimum_group_size",
                }
            )
            continue
        redundancy = {
            variable: float(correlation.loc[variable, variables].drop(variable).mean())
            for variable, _ in candidates
        }
        drop, drop_group = max(candidates, key=lambda item: redundancy[item[0]])
        result[drop_group].remove(drop)
        log.append(
            {
                "region": region,
                "group": drop_group,
                "variable": drop,
                "decision": "drop",
                "reason": f"global_abs_r={value:.6g};higher_mean_redundancy",
            }
        )
    return result, log


def select_region_indicators(
    region: str,
    frames: Mapping[str, pd.DataFrame],
    config: SelectionConfig,
    fixed_selection: dict[str, list[str]] | None = None,
) -> SelectionResult:
    """Select common indicators or validate a frozen manuscript selection."""

    if fixed_selection:
        sc = list(fixed_selection["SC"])
        sc_groups = {
            group: [variable for variable in candidates if variable in sc]
            for group, candidates in SEM_SC_GROUPS.items()
        }
        sv_groups = {group: list(fixed_selection[group]) for group in SEM_SV_GROUPS}
        all_selected = sc + [variable for group in sv_groups.values() for variable in group]
        missing = [
            f"{site}:{variable}"
            for site, frame in frames.items()
            for variable in all_selected
            if variable not in frame
        ]
        if missing:
            raise ValueError(f"Fixed SEM selection contains unavailable fields: {missing}")
        log = [
            {
                "region": region,
                "group": "ALL",
                "variable": "|".join(all_selected),
                "decision": "retain",
                "reason": "fixed_manuscript_selection",
            }
        ]
    else:
        log: list[dict[str, object]] = []
        sc_groups: dict[str, list[str]] = {}
        for group, candidates in SEM_SC_GROUPS.items():
            selected, records = _screen_group(
                region, group, candidates, frames, config.sc_correlation_threshold, 1, config
            )
            sc_groups[group] = selected
            log.extend(records)
        sv_groups = {}
        for group, candidates in SEM_SV_GROUPS.items():
            selected, records = _screen_group(
                region,
                group,
                candidates,
                frames,
                config.sv_correlation_threshold,
                config.min_sv_indicators,
                config,
            )
            sv_groups[group] = selected
            log.extend(records)
        screened_groups, global_log = _screen_global_collinearity(
            region, {**sc_groups, **sv_groups}, frames, config
        )
        sc_groups = {group: screened_groups[group] for group in SEM_SC_GROUPS}
        sv_groups = {group: screened_groups[group] for group in SEM_SV_GROUPS}
        log.extend(global_log)
        sc = [variable for values in sc_groups.values() for variable in values]
    anchors = {group: values[0] for group, values in {**sc_groups, **sv_groups}.items() if values}
    return SelectionResult(
        region=region,
        sc_groups=sc_groups,
        sv_groups=sv_groups,
        sc_indicators=[variable for values in sc_groups.values() for variable in values],
        sv_indicators=[variable for values in sv_groups.values() for variable in values],
        anchors=anchors,
        screening_log=log,
    )


def standardize_complete_cases(
    frame: pd.DataFrame, selection: SelectionResult
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variables = [*selection.sc_indicators, *selection.sv_indicators, TARGET]
    required = [*variables, "_x", "_y"]
    complete = frame.dropna(subset=required).copy().reset_index(drop=True)
    if len(complete) < 50:
        raise ValueError(f"Only {len(complete)} complete SEM cases remain")
    standardized = complete.copy()
    scaling: list[dict[str, float | str]] = []
    for variable in variables:
        mean = float(complete[variable].mean())
        sd = float(complete[variable].std(ddof=0))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"Zero or non-finite SD for {variable}")
        standardized[variable] = (complete[variable] - mean) / sd
        scaling.append({"variable": variable, "mean": mean, "sd_population": sd})
    return standardized, pd.DataFrame(scaling)
