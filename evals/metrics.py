from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from claimguard import config

BOOTSTRAP_ROUNDS = 1000
Metric = Callable[[np.ndarray, np.ndarray], float]


def precision(y: np.ndarray, called: np.ndarray) -> float:
    return float(y[called].mean()) if called.any() else float("nan")


def recall(y: np.ndarray, called: np.ndarray) -> float:
    return float(called[y].mean()) if y.any() else float("nan")


def f1(y: np.ndarray, called: np.ndarray) -> float:
    p, r = precision(y, called), recall(y, called)
    if np.isnan(p) or np.isnan(r) or p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def bootstrap(
    metric: Metric, y: Sequence[bool], x: Sequence[float] | Sequence[bool]
) -> tuple[float, float, float]:
    y_arr, x_arr = np.asarray(y, dtype=bool), np.asarray(x)
    rng = np.random.default_rng(config.SEED)
    n = len(y_arr)
    values = []
    for _ in range(BOOTSTRAP_ROUNDS):
        index = rng.integers(0, n, n)
        values.append(metric(y_arr[index], x_arr[index]))
    finite = [v for v in values if not np.isnan(v)]
    low, high = np.percentile(finite, [2.5, 97.5]) if finite else (np.nan, np.nan)
    return metric(y_arr, x_arr), float(low), float(high)


def fmt(estimate: tuple[float, float, float], digits: int = 2) -> str:
    value, low, high = estimate
    if np.isnan(value):
        return "n/a"
    return f"{value:.{digits}f} ({low:.{digits}f}–{high:.{digits}f})"
