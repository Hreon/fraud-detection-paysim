"""Metricas de evaluacion para deteccion de fraude bajo desbalance extremo.

Decision central del proyecto: con ~99.8% de transacciones legitimas, la
exactitud (accuracy) es enganosa -- un modelo que jamas predice fraude
alcanza >99.8% de accuracy y es completamente inutil. Por eso este modulo
reporta exclusivamente metricas apropiadas para clases desbalanceadas:
precision, recall, F1 y el area bajo la curva Precision-Recall (PR-AUC),
que es mas informativa que ROC-AUC cuando la clase positiva es rara.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


@dataclass
class EvaluationResult:
    threshold: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    confusion: np.ndarray

    def summary(self) -> str:
        tn, fp, fn, tp = self.confusion.ravel()
        return (
            f"Umbral={self.threshold:.2f} | "
            f"Precision={self.precision:.3f} Recall={self.recall:.3f} F1={self.f1:.3f} "
            f"PR-AUC={self.pr_auc:.3f}\n"
            f"Matriz de confusion -> TN={tn} FP={fp} FN={fn} TP={tp}"
        )


def evaluate_at_threshold(y_true, y_scores, threshold: float = 0.5) -> EvaluationResult:
    y_pred = (y_scores >= threshold).astype(int)
    return EvaluationResult(
        threshold=threshold,
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        pr_auc=average_precision_score(y_true, y_scores),
        confusion=confusion_matrix(y_true, y_pred, labels=[0, 1]),
    )


def precision_recall_tradeoff(y_true, y_scores):
    """Devuelve (precision, recall, thresholds) para graficar la curva PR
    completa -- la base del slider de umbral en el dashboard."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    return precision, recall, thresholds


def best_f1_threshold(y_true, y_scores) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1_scores = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=(precision + recall) != 0,
    )
    best_idx = np.argmax(f1_scores[:-1]) if len(thresholds) else 0
    return float(thresholds[best_idx]) if len(thresholds) else 0.5


def naive_rule_baseline(df) -> EvaluationResult:
    """Evalua la regla ingenua original (`isFlaggedFraud`: marcar montos
    > 200,000) como punto de comparacion -- demuestra por que se necesita
    un modelo en vez de un umbral fijo arbitrario."""
    y_true = df["isFraud"].values
    y_pred = df["isFlaggedFraud"].values
    return EvaluationResult(
        threshold=float("nan"),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        pr_auc=float("nan"),
        confusion=confusion_matrix(y_true, y_pred, labels=[0, 1]),
    )
