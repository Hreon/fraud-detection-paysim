"""Carga de datos de transacciones."""
from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Carga el CSV de transacciones y valida el esquema esperado."""
    df = pd.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas esperadas en el dataset: {missing}")
    return df
