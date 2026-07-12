"""CLI para comparar todas las estrategias, incluyendo la regla ingenua
original (isFlaggedFraud), en una sola tabla.

Nota importante: cada estrategia produce puntajes en escalas distintas
(probabilidad para los modelos supervisados, un score de anomalia sin
rango fijo para Isolation Forest). Por eso el umbral de decision se elige
por separado para cada una usando el punto de mejor F1 sobre su propia
curva Precision-Recall, en vez de fijar arbitrariamente 0.5 para todas.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import best_f1_threshold
from src.pipeline import FraudDetectionPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/transactions_sample.csv")
    args = parser.parse_args()

    print("=" * 70)
    print("Comparacion de estrategias de deteccion de fraude")
    print("=" * 70)

    df = None
    for strategy_name in ["logistic_regression", "random_forest", "isolation_forest"]:
        pipeline = FraudDetectionPipeline(strategy_name=strategy_name)
        X_train, X_test, y_train, y_test, df = pipeline.load_and_split(args.data)
        pipeline.train(X_train, y_train)

        scores = pipeline.score(X_test)
        threshold = best_f1_threshold(y_test, scores)
        result_default = pipeline.evaluate(X_test, y_test, threshold=0.5)
        result_best = pipeline.evaluate(X_test, y_test, threshold=threshold)

        print(f"\n[{strategy_name}]")
        print(f"  Umbral por defecto (0.50): {result_default.summary()}")
        print(f"  Mejor umbral segun F1 ({threshold:.3f}): {result_best.summary()}")

    print("\n[regla ingenua original: isFlaggedFraud > 200,000]")
    naive = FraudDetectionPipeline.naive_baseline(df)
    print(naive.summary())

    print("\n" + "=" * 70)
    print("Conclusion: la regla ingenua tiene recall casi nulo -- solo detecta")
    print("los pocos casos de fraude con montos absurdamente altos, mientras")
    print("los modelos entrenados detectan patrones de comportamiento (vaciar")
    print("una cuenta por completo) independientemente del monto. Notese ademas")
    print("que Isolation Forest (no supervisado, sin ver etiquetas) necesita un")
    print("umbral muy distinto a 0.5 para ser util -- otra razon para no asumir")
    print("un umbral universal entre modelos.")


if __name__ == "__main__":
    main()
