"""Facade que orquesta el flujo completo: carga -> features -> entrenamiento
-> evaluacion. Mismo rol que MentionPipeline en el proyecto de Reddit:
un unico punto de entrada simple para el resto del codigo (CLI, dashboard).
"""
from pathlib import Path

from sklearn.model_selection import train_test_split

from .data_loader import load_transactions
from .evaluate import EvaluationResult, evaluate_at_threshold, naive_rule_baseline
from .features import FEATURE_COLUMNS, get_X_y
from .models import FraudDetectionFactory, FraudDetectionStrategy


class FraudDetectionPipeline:
    def __init__(self, strategy_name: str = "random_forest"):
        self.strategy_name = strategy_name
        self.strategy: FraudDetectionStrategy = FraudDetectionFactory.create(strategy_name)
        self.feature_names = FEATURE_COLUMNS

    def load_and_split(self, data_path: str | Path, test_size: float = 0.25):
        df = load_transactions(data_path)
        X, y, features_df = get_X_y(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        return X_train, X_test, y_train, y_test, df

    def train(self, X_train, y_train):
        if self.strategy_name == "isolation_forest":
            self.strategy.fit(X_train)  # no usa etiquetas
        else:
            self.strategy.fit(X_train, y_train)
        return self

    def score(self, X):
        return self.strategy.score(X)

    def evaluate(self, X_test, y_test, threshold: float = 0.5) -> EvaluationResult:
        scores = self.score(X_test)
        return evaluate_at_threshold(y_test, scores, threshold)

    @staticmethod
    def naive_baseline(df) -> EvaluationResult:
        return naive_rule_baseline(df)
