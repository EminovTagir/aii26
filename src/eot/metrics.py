from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import fbeta_score, precision_score, recall_score


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    fbeta: float
    precision: float
    recall: float
    positive_rate: float


def evaluate_binary(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> ThresholdResult:
    preds = (probs >= threshold).astype(int)
    return ThresholdResult(
        threshold=threshold,
        fbeta=float(fbeta_score(y_true, preds, beta=0.5, zero_division=0)),
        precision=float(precision_score(y_true, preds, zero_division=0)),
        recall=float(recall_score(y_true, preds, zero_division=0)),
        positive_rate=float(preds.mean()),
    )


def tune_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    num_steps: int = 181,
) -> ThresholdResult:
    thresholds = np.linspace(min_threshold, max_threshold, num_steps)
    best = evaluate_binary(y_true, probs, threshold=0.5)
    for threshold in thresholds:
        result = evaluate_binary(y_true, probs, float(threshold))
        if result.fbeta > best.fbeta:
            best = result
    return best

