"""Generador de datos sinteticos de transacciones de dinero movil.

Este script NO descarga el dataset PaySim real de Kaggle (requiere
credenciales de API y pesa ~470MB para 6.3M filas). En su lugar, implementa
un simulador propio que sigue la misma logica documentada por los autores
originales de PaySim (Lopez-Rojas, Elmir & Axelsson, 2016):

  - Tipos de transaccion: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER.
  - El fraude ocurre unicamente sobre TRANSFER y CASH_OUT (igual que en el
    dataset real): un agente fraudulento vacia la cuenta de la victima con
    un TRANSFER hacia una cuenta "mula" y luego retira ese dinero con un
    CASH_OUT desde la cuenta mula.
  - Se incluye la columna `isFlaggedFraud`, que replica la regla ingenua
    original del banco (marcar transferencias > 200,000) para mostrar que
    una regla simple de umbral fijo casi no detecta fraude real -- de ahi
    la necesidad de un modelo.

Se documenta esta decision explicitamente en el README: es mas transparente
simular datos con reglas conocidas y auditables que depender de una
descarga externa que puede fallar (leccion aprendida del proyecto anterior
con la API de Reddit).
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
TYPE_PROBS = [0.20, 0.35, 0.05, 0.30, 0.10]

FLAG_THRESHOLD = 200_000
FRAUD_RATE = 0.0013  # ~0.13%, similar al dataset PaySim real


def _new_account_id(prefix: str, idx: int) -> str:
    return f"{prefix}{idx:010d}"


def generate_dataset(n_transactions: int = 200_000, n_customers: int = 8_000,
                      seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    customer_ids = [_new_account_id("C", i) for i in range(n_customers)]
    merchant_ids = [_new_account_id("M", i) for i in range(n_customers // 4)]

    balances = {cid: rng.lognormal(mean=9.5, sigma=1.2) for cid in customer_ids}

    n_fraud_target = int(n_transactions * FRAUD_RATE)
    fraud_steps = set(rng.choice(range(n_transactions), size=n_fraud_target, replace=False))

    rows = []
    step = 1
    txns_per_step = max(1, n_transactions // 30)

    for i in range(n_transactions):
        if i > 0 and i % txns_per_step == 0:
            step += 1

        is_fraud_txn = i in fraud_steps
        orig = customer_ids[rng.integers(0, n_customers)]
        old_orig_balance = balances.get(orig, 0.0)

        if is_fraud_txn and old_orig_balance > 1000:
            dest = _new_account_id("C", rng.integers(n_customers, n_customers + 50_000))
            amount = old_orig_balance
            new_orig_balance = 0.0
            new_dest_balance = amount

            balances[orig] = new_orig_balance

            rows.append({
                "step": step, "type": "TRANSFER", "amount": round(amount, 2),
                "nameOrig": orig, "oldbalanceOrg": round(old_orig_balance, 2),
                "newbalanceOrig": round(new_orig_balance, 2),
                "nameDest": dest, "oldbalanceDest": 0.0,
                "newbalanceDest": round(new_dest_balance, 2),
                "isFraud": 1,
                "isFlaggedFraud": 1 if amount > FLAG_THRESHOLD else 0,
            })
            rows.append({
                "step": step, "type": "CASH_OUT", "amount": round(amount, 2),
                "nameOrig": dest, "oldbalanceOrg": round(new_dest_balance, 2),
                "newbalanceOrig": 0.0,
                "nameDest": _new_account_id("C", rng.integers(0, n_customers)),
                "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
                "isFraud": 1,
                "isFlaggedFraud": 0,
            })
            continue

        ttype = rng.choice(TRANSACTION_TYPES, p=TYPE_PROBS)
        if ttype == "CASH_IN":
            amount = rng.lognormal(mean=8.5, sigma=1.0)
            new_orig_balance = old_orig_balance + amount
            dest = "SYSTEM"
            old_dest_balance = new_dest_balance = 0.0
        elif ttype in ("CASH_OUT", "DEBIT", "PAYMENT"):
            amount = min(old_orig_balance, rng.lognormal(mean=7.5, sigma=1.1))
            new_orig_balance = max(0.0, old_orig_balance - amount)
            dest = merchant_ids[rng.integers(0, len(merchant_ids))] if ttype != "CASH_OUT" else _new_account_id("C", rng.integers(0, n_customers))
            old_dest_balance = balances.get(dest, 0.0)
            new_dest_balance = old_dest_balance + amount if ttype == "CASH_OUT" else old_dest_balance
        else:
            amount = min(old_orig_balance, rng.lognormal(mean=7.8, sigma=1.3))
            new_orig_balance = max(0.0, old_orig_balance - amount)
            dest = customer_ids[rng.integers(0, n_customers)]
            old_dest_balance = balances.get(dest, 0.0)
            new_dest_balance = old_dest_balance + amount

        balances[orig] = new_orig_balance
        if dest in balances:
            balances[dest] = new_dest_balance

        rows.append({
            "step": step, "type": ttype, "amount": round(amount, 2),
            "nameOrig": orig, "oldbalanceOrg": round(old_orig_balance, 2),
            "newbalanceOrig": round(new_orig_balance, 2),
            "nameDest": dest, "oldbalanceDest": round(old_dest_balance, 2),
            "newbalanceDest": round(new_dest_balance, 2),
            "isFraud": 0,
            "isFlaggedFraud": 1 if (ttype == "TRANSFER" and amount > FLAG_THRESHOLD) else 0,
        })

    df = pd.DataFrame(rows)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-transactions", type=int, default=200_000)
    parser.add_argument("--n-customers", type=int, default=8_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/transactions_sample.csv")
    args = parser.parse_args()

    df = generate_dataset(args.n_transactions, args.n_customers, args.seed)
    df.to_csv(args.out, index=False)
    fraud_rate = df["isFraud"].mean() * 100
    print(f"Generadas {len(df):,} transacciones -> {args.out}")
    print(f"Tasa de fraude: {fraud_rate:.3f}% ({df['isFraud'].sum()} casos)")
    print(f"isFlaggedFraud activado en {df['isFlaggedFraud'].sum()} casos "
          f"(de los cuales son fraude real: {df[df['isFlaggedFraud']==1]['isFraud'].sum()})")


if __name__ == "__main__":
    main()
