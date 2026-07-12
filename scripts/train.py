"""CLI para entrenar un modelo y guardarlo en disco."""
import argparse
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline import FraudDetectionPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/transactions_sample.csv")
    parser.add_argument("--strategy", default="random_forest",
                         choices=["logistic_regression", "random_forest", "isolation_forest"])
    parser.add_argument("--out", default="models/model.joblib")
    args = parser.parse_args()

    pipeline = FraudDetectionPipeline(strategy_name=args.strategy)
    X_train, X_test, y_train, y_test, df = pipeline.load_and_split(args.data)
    pipeline.train(X_train, y_train)

    result = pipeline.evaluate(X_test, y_test, threshold=0.5)
    print(f"Estrategia: {args.strategy}")
    print(result.summary())

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.out)
    print(f"Modelo guardado en {args.out}")


if __name__ == "__main__":
    main()
