import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import FraudDetectionFactory, LogisticRegressionStrategy


def make_toy_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
    })
    y = pd.Series((X["f1"] + X["f2"] > 1.5).astype(int))
    return X, y


def test_factory_creates_known_strategies():
    for name in FraudDetectionFactory.available():
        strategy = FraudDetectionFactory.create(name)
        assert strategy.name == name


def test_factory_invalid_strategy_raises():
    import pytest
    with pytest.raises(ValueError):
        FraudDetectionFactory.create("no_existe")


def test_logistic_regression_fit_and_score():
    X, y = make_toy_data()
    strategy = LogisticRegressionStrategy()
    strategy.fit(X, y)
    scores = strategy.score(X)
    assert len(scores) == len(X)
    assert ((scores >= 0) & (scores <= 1)).all()
