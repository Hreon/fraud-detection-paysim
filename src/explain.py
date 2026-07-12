"""Explicabilidad del modelo con SHAP.

Para un analista de fraude, un modelo que solo dice "sospechoso" sin
explicar por que no es accionable. SHAP asigna a cada transaccion marcada
la contribucion de cada variable a esa decision -- por ejemplo, mostrar que
"origBalanceEmptied=1" y un "errorBalanceDest" alto fueron las senales
principales.

Import perezoso de shap (igual que con pysentimiento en el proyecto de
Reddit): si la libreria no esta disponible, el resto del proyecto sigue
funcionando y solo se deshabilita esta seccion del dashboard.
"""
import numpy as np
import pandas as pd


def get_shap_values(model, X: pd.DataFrame, max_samples: int = 500):
    """Calcula valores SHAP para el modelo de arboles (Random Forest).
    Se limita la muestra por costo computacional -- suficiente para el
    grafico de importancia global en el dashboard.
    """
    import shap  # import perezoso

    sample = X.sample(min(max_samples, len(X)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    # Para clasificadores binarios, shap puede devolver una lista [clase0, clase1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    return shap_values, sample


def global_feature_importance(shap_values: np.ndarray, feature_names: list) -> pd.DataFrame:
    mean_abs = np.abs(shap_values).mean(axis=0)
    return (
        pd.DataFrame({"feature": feature_names, "importancia_media": mean_abs})
        .sort_values("importancia_media", ascending=False)
        .reset_index(drop=True)
    )
