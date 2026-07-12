"""Ingenieria de variables para deteccion de fraude.

Las variables mas predictivas en este problema no son los montos crudos,
sino los *errores de balance*: diferencias entre el saldo que deberia
resultar de una transaccion legitima y el saldo que realmente quedo
registrado. En una transaccion fraudulenta que vacia una cuenta, estos
errores tienden a ser mayores o mas atipicos.
"""
import numpy as np
import pandas as pd

FRAUD_ELIGIBLE_TYPES = {"TRANSFER", "CASH_OUT"}


def add_balance_error_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["errorBalanceOrig"] = (
        df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    )
    df["errorBalanceDest"] = (
        df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    )
    return df


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["amountToBalanceRatio"] = df["amount"] / df["oldbalanceOrg"].replace(0, np.nan)
    df["amountToBalanceRatio"] = df["amountToBalanceRatio"].fillna(0)
    df["origBalanceEmptied"] = (df["newbalanceOrig"] == 0).astype(int)
    return df


def encode_type(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dummies = pd.get_dummies(df["type"], prefix="type")
    return pd.concat([df, dummies], axis=1)


FEATURE_COLUMNS = [
    "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
    "newbalanceDest", "errorBalanceOrig", "errorBalanceDest",
    "amountToBalanceRatio", "origBalanceEmptied",
    "type_CASH_OUT", "type_TRANSFER", "type_PAYMENT", "type_DEBIT", "type_CASH_IN",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pipeline completo de features. Solo considera CASH_OUT/TRANSFER,
    los unicos tipos donde ocurre fraude en este dominio (igual que en el
    dataset PaySim real) -- reduce ruido y falsos positivos en PAYMENT/CASH_IN,
    que nunca son fraudulentos por diseno del sistema.
    """
    df = df[df["type"].isin(FRAUD_ELIGIBLE_TYPES)].copy()
    df = add_balance_error_features(df)
    df = add_ratio_features(df)
    df = encode_type(df)
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    return df


def get_X_y(df: pd.DataFrame):
    features = build_features(df)
    X = features[FEATURE_COLUMNS]
    y = features["isFraud"]
    return X, y, features
