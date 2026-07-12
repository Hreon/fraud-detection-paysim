import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import add_balance_error_features, build_features, get_X_y


def make_sample_df():
    return pd.DataFrame({
        "step": [1, 1, 1],
        "type": ["TRANSFER", "PAYMENT", "CASH_OUT"],
        "amount": [1000.0, 50.0, 200.0],
        "nameOrig": ["C1", "C2", "C3"],
        "oldbalanceOrg": [1000.0, 100.0, 200.0],
        "newbalanceOrig": [0.0, 50.0, 0.0],
        "nameDest": ["C4", "M1", "C5"],
        "oldbalanceDest": [0.0, 0.0, 0.0],
        "newbalanceDest": [1000.0, 0.0, 200.0],
        "isFraud": [1, 0, 0],
        "isFlaggedFraud": [0, 0, 0],
    })


def test_balance_error_zero_for_consistent_ledger():
    df = make_sample_df()
    result = add_balance_error_features(df)
    assert (result["errorBalanceOrig"] == 0).all()


def test_build_features_excludes_payment_and_cash_in():
    df = make_sample_df()
    features = build_features(df)
    assert set(features["type"].unique()) <= {"TRANSFER", "CASH_OUT"}
    assert len(features) == 2


def test_get_X_y_shapes_match():
    df = make_sample_df()
    X, y, _ = get_X_y(df)
    assert len(X) == len(y)
    assert "amount" in X.columns
