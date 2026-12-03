"""Random-forest specification shared by all manuscript RF experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import RandomForestRegressor


@dataclass(frozen=True)
class RFConfig:
    n_estimators: int = 500
    max_depth: int | None = 15
    min_samples_leaf: int = 3
    max_features: str | float = "sqrt"
    random_state: int = 42
    n_jobs: int = -1

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> RFConfig:
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: item for key, item in value.items() if key in allowed})


def make_random_forest(config: RFConfig, seed_offset: int = 0) -> RandomForestRegressor:
    seed = (int(config.random_state) + int(seed_offset)) % (2**32 - 1)
    return RandomForestRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features,
        random_state=seed,
        n_jobs=config.n_jobs,
    )
