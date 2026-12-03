"""Random-effects synthesis of common Model C spatial SEM paths."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, t


def effect_to_edge(effect: str) -> tuple[str, str, str] | None:
    if effect.startswith("b__"):
        return effect.removeprefix("b__"), "gpp_value", "b"
    if effect.startswith("direct__"):
        return effect.removeprefix("direct__"), "gpp_value", "direct"
    if effect.startswith("a__"):
        body = effect.removeprefix("a__")
        marker = body.rfind("__SV_")
        if marker >= 0:
            return body[:marker], body[marker + 2 :], "a"
    return None


def structural_edges(bootstrap_summary: pd.DataFrame) -> pd.DataFrame:
    """Extract primitive a, b, and direct paths from bootstrap summaries."""

    rows: list[dict[str, object]] = []
    for row in bootstrap_summary.to_dict("records"):
        mapped = effect_to_edge(str(row["effect"]))
        if mapped is None:
            continue
        source, target, edge_class = mapped
        rows.append(
            {
                "region": row.get("region", "US"),
                "site": row["site"],
                "model": row["model"],
                "effect": row["effect"],
                "source": source,
                "target": target,
                "edge_class": edge_class,
                "estimate": float(row["point_estimate_std"]),
                "se": float(row["se"]),
                "ci_low": float(row["ci_low_2.5"]),
                "ci_high": float(row["ci_high_97.5"]),
            }
        )
    return pd.DataFrame(rows)


def _profile_reml(tau_squared: float, effect: np.ndarray, variance: np.ndarray) -> float:
    total_variance = variance + tau_squared
    weights = 1 / total_variance
    mean = float(np.sum(weights * effect) / np.sum(weights))
    return float(
        np.sum(np.log(total_variance))
        + np.log(np.sum(weights))
        + np.sum(weights * (effect - mean) ** 2)
    )


def estimate_tau_squared(effect: np.ndarray, variance: np.ndarray) -> float:
    if len(effect) < 2:
        return 0.0
    scale = max(float(np.var(effect, ddof=1)), float(np.max(variance)), 1e-8)
    result = minimize_scalar(
        _profile_reml,
        bounds=(0, max(1.0, scale * 100)),
        args=(effect, variance),
        method="bounded",
        options={"xatol": 1e-12, "maxiter": 1000},
    )
    if not result.success or _profile_reml(0, effect, variance) <= result.fun:
        return 0.0
    return float(max(result.x, 0))


def pool_path(frame: pd.DataFrame, alpha: float = 0.05) -> dict[str, object]:
    clean = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["estimate", "se"])
    clean = clean.loc[clean["se"] > 0]
    effect = clean["estimate"].to_numpy(dtype=float)
    variance = clean["se"].to_numpy(dtype=float) ** 2
    k = len(effect)
    if k < 3:
        return {"k": k, "status": "insufficient_sites"}
    fixed_weights = 1 / variance
    fixed_mean = float(np.sum(fixed_weights * effect) / np.sum(fixed_weights))
    q = float(np.sum(fixed_weights * (effect - fixed_mean) ** 2))
    q_df = k - 1
    i_squared = max(0.0, (q - q_df) / q) * 100 if q > 0 else 0.0
    tau_squared = estimate_tau_squared(effect, variance)
    weights = 1 / (variance + tau_squared)
    pooled = float(np.sum(weights * effect) / np.sum(weights))
    q_random = float(np.sum(weights * (effect - pooled) ** 2))
    scale = max(1.0, q_random / (k - 1))
    pooled_se = float(math.sqrt(scale / np.sum(weights)))
    critical = float(t.ppf(1 - alpha / 2, df=k - 1))
    statistic = pooled / pooled_se if pooled_se > 0 else np.nan
    p_value = float(2 * t.sf(abs(statistic), df=k - 1)) if np.isfinite(statistic) else np.nan
    prediction_critical = float(t.ppf(1 - alpha / 2, df=max(k - 2, 1)))
    prediction_se = math.sqrt(tau_squared + pooled_se**2)
    return {
        "k": k,
        "pooled_beta": pooled,
        "pooled_se": pooled_se,
        "ci_low": pooled - critical * pooled_se,
        "ci_high": pooled + critical * pooled_se,
        "p_value": p_value,
        "tau2_reml": tau_squared,
        "i2_percent": i_squared,
        "q": q,
        "q_df": q_df,
        "q_p": float(chi2.sf(q, q_df)),
        "prediction_low": pooled - prediction_critical * prediction_se,
        "prediction_high": pooled + prediction_critical * prediction_se,
        "status": "modified_knapp_hartung",
    }


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    values = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=float)
    adjusted = np.full(values.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    if not len(finite):
        return pd.Series(adjusted, index=p_values.index)
    order = finite[np.argsort(values[finite])]
    ranked = values[order]
    raw = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted[order] = np.clip(np.minimum.accumulate(raw[::-1])[::-1], 0, 1)
    return pd.Series(adjusted, index=p_values.index)


def synthesize_us_paths(edges: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Pool each common US Model C path separately."""

    subset = edges.loc[(edges["region"] == "US") & (edges["model"] == "C")].copy()
    sites = sorted(subset["site"].unique())
    rows: list[dict[str, object]] = []
    for effect, group in subset.groupby("effect", sort=False):
        if sorted(group["site"].unique()) != sites:
            continue
        first = group.iloc[0]
        rows.append(
            {
                "effect": effect,
                "source": first["source"],
                "target": first["target"],
                "edge_class": first["edge_class"],
                "sites": "|".join(sites),
                **pool_path(group, alpha),
            }
        )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["fdr_q"] = benjamini_hochberg(result["p_value"])
        result["fdr_q_lt_0_05"] = result["fdr_q"] < 0.05
    return result
