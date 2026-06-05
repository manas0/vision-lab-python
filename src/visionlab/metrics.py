from __future__ import annotations

from collections import defaultdict


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def confusion_matrix(y_true: list[str], y_pred: list[str]) -> dict[str, dict[str, int]]:
    m: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for a, b in zip(y_true, y_pred):
        m[a][b] += 1
    return {k: dict(v) for k, v in m.items()}
