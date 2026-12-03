"""Random and shifted-grid spatial cross-validation partitions."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def stable_seed(*parts: object, base: int = 42) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return (int(base) + int.from_bytes(digest[:4], "little")) % (2**32 - 1)


def random_folds(n_rows: int, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    if n_rows < n_splits:
        raise ValueError(f"Cannot split {n_rows} rows into {n_splits} folds")
    indices = np.arange(n_rows)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(train, test) for train, test in splitter.split(indices)]


def spatial_block_labels(
    frame: pd.DataFrame,
    block_size_m: float,
    layout: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """Assign square blocks for one unshifted and subsequent shifted layouts."""

    if block_size_m <= 0:
        raise ValueError("block_size_m must be positive")
    rng = np.random.default_rng(stable_seed("layout", layout, block_size_m, base=seed))
    offset_x = 0.0 if layout == 0 else float(rng.uniform(0, block_size_m))
    offset_y = 0.0 if layout == 0 else float(rng.uniform(0, block_size_m))
    x = frame["_x"].to_numpy(dtype=float)
    y = frame["_y"].to_numpy(dtype=float)
    block_x = np.floor((x - np.min(x) + offset_x) / block_size_m).astype(int)
    block_y = np.floor((y - np.min(y) + offset_y) / block_size_m).astype(int)
    labels = np.array([f"{left}:{right}" for left, right in zip(block_x, block_y)], dtype=object)
    return labels, offset_x, offset_y


def balanced_group_folds(
    groups: Sequence[object],
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Allocate complete blocks to folds while balancing sample counts."""

    groups = np.asarray(groups)
    unique, counts = np.unique(groups, return_counts=True)
    if len(unique) < n_splits:
        raise ValueError(f"Only {len(unique)} spatial blocks are available for {n_splits} folds")
    rng = np.random.default_rng(seed)
    order = np.arange(len(unique))
    rng.shuffle(order)
    order = order[np.argsort(-counts[order], kind="stable")]
    loads = np.zeros(n_splits, dtype=int)
    assignments: dict[object, int] = {}
    for rank, group_index in enumerate(order):
        if rank < n_splits:
            fold = rank
        else:
            candidates = np.flatnonzero(loads == loads.min())
            fold = int(rng.choice(candidates))
        assignments[unique[group_index]] = fold
        loads[fold] += int(counts[group_index])
    fold_id = np.array([assignments[group] for group in groups], dtype=int)
    indices = np.arange(len(groups))
    return [(indices[fold_id != fold], indices[fold_id == fold]) for fold in range(n_splits)]
