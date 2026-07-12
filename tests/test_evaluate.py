import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import evaluate_at_threshold, precision_recall_tradeoff


def test_evaluate_perfect_scores():
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.2, 0.8, 0.9])
    result = evaluate_at_threshold(y_true, y_scores, threshold=0.5)
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1 == 1.0


def test_precision_recall_tradeoff_shapes():
    y_true = np.array([0, 1, 0, 1, 0])
    y_scores = np.array([0.2, 0.9, 0.4, 0.6, 0.1])
    precision, recall, thresholds = precision_recall_tradeoff(y_true, y_scores)
    assert len(precision) == len(recall)
    assert len(thresholds) == len(precision) - 1
