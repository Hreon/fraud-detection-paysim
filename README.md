# Detección de fraude en transacciones de dinero móvil

Sistema de detección de fraude para transacciones de dinero móvil (tipo Yape/Plin), que compara tres enfoques de modelado bajo un desbalance de clases extremo (~0.2% de transacciones son fraude) y documenta explícitamente por qué la métrica más común — exactitud (accuracy) — es inútil en este contexto.

## Objetivo

Construir un pipeline completo (datos → features → modelo → evaluación → dashboard) para clasificar transacciones como fraudulentas o legítimas, priorizando decisiones de diseño defendibles frente a un caso de negocio real: un banco no puede permitirse ni pasar por alto el fraude (pérdida directa) ni bloquear transacciones legítimas en exceso (fricción al cliente).

## Fuente de datos

Este proyecto **no usa el CSV real de PaySim de Kaggle** (6.3M filas, ~470MB, descarga vía API con credenciales). En su lugar, `scripts/generate_data.py` implementa un simulador propio que sigue la misma lógica documentada por los autores originales de PaySim (López-Rojas, Elmir & Axelsson, 2016):

- Tipos de transacción: `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`.
- El fraude ocurre únicamente sobre `TRANSFER` y `CASH_OUT` (igual que en el dataset real): un patrón de "vaciar cuenta" — `TRANSFER` del saldo completo a una cuenta mula, seguido de un `CASH_OUT` desde esa cuenta mula.
- Se incluye `isFlaggedFraud`, replicando la regla ingenua original del banco (marcar montos > 200,000) para demostrar cuantitativamente por qué un umbral fijo no es suficiente.

**Por qué esta decisión:** después de perder tiempo con el bloqueo de la API de Reddit en un proyecto anterior, preferí un generador propio, auditable y sin dependencias externas frágiles, en vez de apostar a que una descarga de Kaggle funcione sin fricciones. El dataset generado (`data/transactions_sample.csv`, ~150k transacciones) queda versionado en el repo para que el proyecto corra de inmediato sin pasos adicionales.

## Decisión de métricas (por qué no se usa accuracy)

Con ~99.8% de transacciones legítimas, un modelo que **nunca** predice fraude ya tiene >99.8% de exactitud y es completamente inútil. Este proyecto reporta exclusivamente métricas apropiadas para clases desbalanceadas:

- **Precision**: de las transacciones marcadas como fraude, cuántas lo son en realidad (evita saturar al equipo de fraude con falsas alarmas).
- **Recall**: de todo el fraude real, cuánto se logra detectar (evita pérdidas no detectadas).
- **F1** y **PR-AUC** (no ROC-AUC, que también es engañoso bajo desbalance extremo).
- Un **umbral de decisión explícito y ajustable** por estrategia — no el 0.5 por defecto — porque cada modelo produce puntajes en escalas distintas y el punto óptimo depende del apetito de riesgo del negocio.

## Resultados

Comparación en el set de prueba (25% held-out, `python scripts/evaluate_cli.py`):

| Estrategia | Umbral | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Regresión logística | 0.99 (mejor F1) | 0.949 | 0.893 | 0.920 | 0.976 |
| **Random Forest** | 0.63 (mejor F1) | 0.857 | 0.929 | **0.891** | 0.963 |
| Isolation Forest (no supervisado) | 0.02 (mejor F1) | 0.284 | 0.345 | 0.312 | 0.211 |
| Regla ingenua original (`isFlaggedFraud`) | — | 0.750 | **0.009** | 0.018 | — |

**Lectura clave:** la regla ingenua del banco (marcar montos altos) tiene un recall de apenas 0.9% — detecta 3 de 334 casos de fraude reales en el set completo. El fraude no depende del monto sino del patrón de comportamiento (vaciar la cuenta por completo), algo que la regla de umbral fijo no puede capturar pero que los modelos entrenados sí. Random Forest ofrece el mejor balance precision/recall; Isolation Forest, al no ver las etiquetas durante el entrenamiento, funciona notablemente peor — cuantifica el costo real de no tener datos etiquetados.

## Explicabilidad (SHAP)

Sobre el modelo de Random Forest, los valores SHAP muestran que las variables más influyentes no son los montos crudos sino los **errores de balance** (`errorBalanceDest`, `amountToBalanceRatio`, `oldbalanceDest`) — diferencias entre lo que debería resultar de una transacción legítima y lo que realmente quedó registrado. Esto es más accionable para un analista de fraude que un simple "monto alto".

## Arquitectura

- **Strategy + Factory** (`src/models.py`): tres estrategias intercambiables (`LogisticRegressionStrategy`, `RandomForestStrategy`, `IsolationForestStrategy`) bajo una interfaz común, sin acoplar el resto del pipeline a un modelo específico — mismo patrón usado en [breast-cancer-classification-mlp-vs-logistic-regression](https://github.com/Hreon/breast-cancer-classification-mlp-vs-logistic-regression).
- **Facade** (`src/pipeline.py`): orquesta carga → features → entrenamiento → evaluación en una sola interfaz simple.
- Pipeline de **scoring por lotes** (no near-real-time): a diferencia del proyecto de sentimiento en Reddit, este es un dataset histórico estático, así que no se justifica la complejidad de automatización con GitHub Actions.

## Estructura del proyecto

```
fraud-detection-paysim/
├── app.py                    # Dashboard Streamlit interactivo
├── data/
│   └── transactions_sample.csv
├── scripts/
│   ├── generate_data.py      # Simulador de datos sintéticos
│   ├── train.py              # CLI: entrena y guarda un modelo
│   └── evaluate_cli.py       # CLI: compara las 3 estrategias + regla ingenua
├── src/
│   ├── data_loader.py
│   ├── features.py           # Ingeniería de variables (errores de balance)
│   ├── models.py             # Strategy + Factory
│   ├── evaluate.py           # Métricas para clases desbalanceadas
│   ├── explain.py            # Explicabilidad SHAP
│   └── pipeline.py           # Facade
├── tests/                    # pytest
└── requirements.txt
```

## Instalación y uso

```bash
pip install -r requirements.txt

# (Opcional) regenerar el dataset sintético
python scripts/generate_data.py --n-transactions 150000 --out data/transactions_sample.csv

# Comparar las 3 estrategias + regla ingenua por consola
python scripts/evaluate_cli.py

# Entrenar y guardar un modelo
python scripts/train.py --strategy random_forest

# Correr el dashboard interactivo
streamlit run app.py

# Correr los tests
pytest tests/ -v
```

## Limitaciones

- Los datos son sintéticos (generados con reglas conocidas, no transacciones reales), por lo que los resultados son ilustrativos del enfoque metodológico, no una medición de desempeño en producción.
- El generador simplifica algunos aspectos del comportamiento real (por ejemplo, no modela colusión entre múltiples cuentas mula ni fraude distribuido en el tiempo).
- Isolation Forest se evaluó con parámetros por defecto razonables, no con una búsqueda exhaustiva de hiperparámetros — su bajo desempeño relativo es esperable dado que no usa las etiquetas, no necesariamente el techo del método.
