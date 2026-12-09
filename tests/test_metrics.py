import math

import numpy as np

from evals import metrics

Y = np.array([True, True, False, False, False, True])
CALLED = np.array([True, False, True, False, False, True])


def test_precision_recall_f1() -> None:
    assert metrics.precision(Y, CALLED) == 2 / 3
    assert metrics.recall(Y, CALLED) == 2 / 3
    assert metrics.f1(Y, CALLED) == 2 / 3


def test_nothing_called_has_no_precision_and_zero_f1() -> None:
    none = np.zeros(len(Y), dtype=bool)
    assert math.isnan(metrics.precision(Y, none))
    assert metrics.recall(Y, none) == 0 and metrics.f1(Y, none) == 0


def test_bootstrap_is_seeded_and_brackets_the_estimate() -> None:
    y = [True, False] * 50
    score = [0.9 if label else 0.1 for label in y]
    score[0], score[1] = 0.1, 0.9
    first = metrics.bootstrap(metrics.roc_auc, y, score)
    assert first == metrics.bootstrap(metrics.roc_auc, y, score)
    value, low, high = first
    assert low <= value <= high <= 1


def test_fmt() -> None:
    assert metrics.fmt((0.634, 0.551, 0.712)) == "0.63 (0.55–0.71)"
    assert metrics.fmt((float("nan"), 0.0, 0.0)) == "n/a"
