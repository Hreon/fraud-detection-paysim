"""Estrategias de deteccion de fraude (patron Strategy + Factory).

Misma arquitectura usada en breast-cancer-classification-mlp-vs-logistic-regression:
una interfaz comun (Strategy) para que el resto del pipeline sea indiferente
a que modelo especifico esta corriendo, y una Factory para instanciarlos por nombre.
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class FraudDetectionStrategy(ABC):
    """Interfaz comun para cualquier estrategia de deteccion de fraude."""

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FraudDetectionStrategy":
        ...

    @abstractmethod
    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Devuelve un puntaje continuo (mientras mas alto, mas sospechoso)."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


class LogisticRegressionStrategy(FraudDetectionStrategy):
    """Baseline interpretable. class_weight='balanced' en vez de oversampling
    ingenuo (SMOTE), para no inflar artificialmente el rendimiento reportado."""

    def __init__(self):
        self.model = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]

    @property
    def name(self) -> str:
        return "logistic_regression"


class RandomForestStrategy(FraudDetectionStrategy):
    """Modelo basado en arboles, captura relaciones no lineales entre las
    variables de error de balance."""

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced",
            random_state=42, n_jobs=-1,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]

    @property
    def name(self) -> str:
        return "random_forest"


class IsolationForestStrategy(FraudDetectionStrategy):
    """Deteccion de anomalias no supervisada -- no usa las etiquetas de
    fraude durante el entrenamiento. Simula el escenario real donde aparecen
    patrones de fraude nunca antes etiquetados."""

    def __init__(self, contamination: float = 0.01):
        self.model = IsolationForest(
            contamination=contamination, random_state=42, n_jobs=-1
        )

    def fit(self, X, y=None):
        self.model.fit(X)
        return self

    def score(self, X):
        # decision_function: mas alto = mas normal. Se invierte para que
        # mas alto = mas sospechoso, consistente con las otras estrategias.
        raw = self.model.decision_function(X)
        return -raw

    @property
    def name(self) -> str:
        return "isolation_forest"


class FraudDetectionFactory:
    _REGISTRY = {
        "logistic_regression": LogisticRegressionStrategy,
        "random_forest": RandomForestStrategy,
        "isolation_forest": IsolationForestStrategy,
    }

    @classmethod
    def create(cls, name: str, **kwargs) -> FraudDetectionStrategy:
        if name not in cls._REGISTRY:
            raise ValueError(
                f"Estrategia '{name}' no reconocida. Opciones: {list(cls._REGISTRY)}"
            )
        return cls._REGISTRY[name](**kwargs)

    @classmethod
    def available(cls):
        return list(cls._REGISTRY)
