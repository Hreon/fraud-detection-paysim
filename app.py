"""Dashboard de deteccion de fraude en transacciones de dinero movil."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.evaluate import evaluate_at_threshold, precision_recall_tradeoff
from src.pipeline import FraudDetectionPipeline

st.set_page_config(page_title="Detección de fraude — dinero móvil", layout="wide")

DATA_PATH = Path("data/transactions_sample.csv")

STRATEGY_LABELS = {
    "logistic_regression": "Regresión logística (baseline interpretable)",
    "random_forest": "Random Forest (mejor rendimiento)",
    "isolation_forest": "Isolation Forest (no supervisado / anomalías)",
}


@st.cache_resource(show_spinner="Entrenando modelo...")
def train_pipeline(strategy_name: str, data_path: str):
    pipeline = FraudDetectionPipeline(strategy_name=strategy_name)
    X_train, X_test, y_train, y_test, df = pipeline.load_and_split(data_path)
    pipeline.train(X_train, y_train)
    raw_scores = pipeline.score(X_test)
    # Normalizar a [0, 1] para que el slider de umbral sea consistente entre
    # estrategias con escalas de puntaje distintas (probabilidad vs. score
    # de anomalía sin rango fijo).
    smin, smax = raw_scores.min(), raw_scores.max()
    norm_scores = (raw_scores - smin) / (smax - smin) if smax > smin else raw_scores
    return pipeline, X_test, y_test.reset_index(drop=True), norm_scores, df


st.title("Detección de fraude en transacciones de dinero móvil")
st.caption(
    "Datos sintéticos generados con reglas basadas en la metodología PaySim "
    "(ver README para el detalle de por qué no se usó el CSV real de Kaggle)."
)

if not DATA_PATH.exists():
    st.error(
        f"No se encontró `{DATA_PATH}`. Genera el dataset primero con "
        "`python scripts/generate_data.py`."
    )
    st.stop()

st.sidebar.header("Configuración")
strategy_name = st.sidebar.selectbox(
    "Estrategia de detección", options=list(STRATEGY_LABELS),
    format_func=lambda k: STRATEGY_LABELS[k],
)
threshold = st.sidebar.slider(
    "Umbral de decisión (normalizado 0-1)", min_value=0.0, max_value=1.0,
    value=0.5, step=0.01,
    help="Mover a la izquierda = detecta más fraude pero genera más falsas alarmas.",
)

pipeline, X_test, y_test, scores, df_full = train_pipeline(strategy_name, str(DATA_PATH))
result = evaluate_at_threshold(y_test, scores, threshold)

st.info(
    "**Por qué no se usa exactitud (accuracy):** con ~99.8% de transacciones "
    "legítimas, un modelo que nunca predice fraude ya tendría accuracy alto y "
    "sería inútil. Aquí se reportan Precision, Recall, F1 y PR-AUC.",
    icon="ℹ️",
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Precision", f"{result.precision:.1%}")
col2.metric("Recall", f"{result.recall:.1%}")
col3.metric("F1", f"{result.f1:.3f}")
col4.metric("PR-AUC", f"{result.pr_auc:.3f}")

tn, fp, fn, tp = result.confusion.ravel()
st.subheader("Matriz de confusión")
conf_df = pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Real: legítima", "Real: fraude"],
    columns=["Predicha: legítima", "Predicha: fraude"],
)
st.dataframe(conf_df, width="stretch")

st.subheader("Curva Precision-Recall")
precision_curve, recall_curve, _ = precision_recall_tradeoff(y_test, scores)
pr_df = pd.DataFrame({"recall": recall_curve, "precision": precision_curve})
st.line_chart(pr_df.set_index("recall"))

st.subheader("Comparación contra la regla ingenua original")
naive = FraudDetectionPipeline.naive_baseline(df_full)
comparison = pd.DataFrame({
    "Regla ingenua (monto > 200,000)": [naive.precision, naive.recall, naive.f1],
    STRATEGY_LABELS[strategy_name]: [result.precision, result.recall, result.f1],
}, index=["Precision", "Recall", "F1"])
st.bar_chart(comparison.T)
st.caption(
    "La regla ingenua original del banco (marcar montos altos) casi no detecta "
    "fraude real porque el fraude no depende solo del monto, sino del patrón de "
    "comportamiento (vaciar una cuenta por completo)."
)

if strategy_name == "random_forest":
    st.subheader("Explicabilidad (SHAP) — qué variables pesan más")
    try:
        from src.explain import get_shap_values, global_feature_importance

        shap_values, sample = get_shap_values(pipeline.strategy.model, X_test, max_samples=300)
        importance = global_feature_importance(shap_values, list(X_test.columns))
        st.bar_chart(importance.set_index("feature").head(10))
    except ImportError:
        st.warning("Instala `shap` (`pip install shap`) para ver esta sección.")

st.subheader("Transacciones marcadas como sospechosas")
flagged_mask = scores >= threshold
flagged = X_test[flagged_mask].copy()
flagged["score_sospecha"] = scores[flagged_mask]
flagged["fraude_real"] = y_test[flagged_mask].values
st.dataframe(
    flagged.sort_values("score_sospecha", ascending=False).head(50),
    width="stretch",
)
