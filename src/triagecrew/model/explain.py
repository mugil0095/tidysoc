"""SHAP top features per incident, for the predicted class (evidence for the agents)."""

import numpy as np
import shap


def top_shap_features(
    model, X: np.ndarray, feature_names: list[str], k: int = 5
) -> list[list[tuple[str, float]]]:
    values = np.asarray(shap.TreeExplainer(model).shap_values(X))  # (n, features, classes)
    if values.shape[0] != X.shape[0]:  # older shap: (classes, n, features)
        values = np.transpose(values, (1, 2, 0))
    pred = model.predict_proba(X).argmax(axis=1)
    out = []
    for i, c in enumerate(pred):
        row = values[i, :, c]
        top = np.argsort(-np.abs(row))[:k]
        out.append([(feature_names[j], float(row[j])) for j in top])
    return out
