#!/usr/bin/env python
"""Compara umbrales de clasificación para detectar transacciones fraudulentas."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from mllab.logistic_model import LogisticRegressionGD
from mllab.preprocessing import standardize
from mllab.reproducibility import set_seed


def evaluar_umbral(
    y_real: np.ndarray,
    probabilidades: np.ndarray,
    threshold: float,
    nombre: str,
) -> tuple[float, float]:
    """Imprime las métricas de clasificación para un umbral determinado."""
    # Una transacción se marca como fraude si supera el umbral de probabilidad.
    y_predicho: np.ndarray = (probabilidades >= threshold).astype(int)
    precision: float = precision_score(y_real, y_predicho, zero_division=0)
    recall: float = recall_score(y_real, y_predicho, zero_division=0)
    f1: float = f1_score(y_real, y_predicho, zero_division=0)

    print(f"\n{'=' * 60}")
    print(f"{nombre} (threshold={threshold:.2f})")
    print("=" * 60)
    print("Matriz de confusión (filas: valor real, columnas: predicción):")
    print(confusion_matrix(y_real, y_predicho, labels=[0, 1]))
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("\nInforme por clase:")
    print(
        classification_report(
            y_real,
            y_predicho,
            labels=[0, 1],
            target_names=["Normal", "Fraude"],
            zero_division=0,
        )
    )
    return precision, recall


def main() -> None:
    """Genera los datos, entrena el modelo y compara dos umbrales."""
    # Fijar la semilla global hace reproducibles las operaciones aleatorias.
    set_seed(42)

    # La clase 0 representa transacciones normales y la clase 1, fraudes.
    X, y = make_classification(
        n_samples=1000,
        n_features=6,
        weights=[0.92, 0.08],
        random_state=42,
    )
    X_estandarizado, _, _ = standardize(X)

    # Entrenar una única vez permite comparar los umbrales sobre las mismas
    # probabilidades, sin cambiar el modelo entre escenarios.
    modelo = LogisticRegressionGD(learning_rate=0.1, n_iters=1500)
    modelo.fit(X_estandarizado, y)
    probabilidades: np.ndarray = modelo.predict_proba(X_estandarizado)

    print("Evaluación de detección de fraude")
    print(
        f"Muestras: {len(y)} | Fraudes: {int(np.sum(y == 1))} "
        f"| Normales: {int(np.sum(y == 0))}"
    )
    precision_estandar, recall_estandar = evaluar_umbral(
        y, probabilidades, threshold=0.5, nombre="Umbral estándar"
    )
    precision_sensible, recall_sensible = evaluar_umbral(
        y,
        probabilidades,
        threshold=0.25,
        nombre="Umbral sensible (prioriza detectar fraudes)",
    )
    print("\nCambio con threshold=0.25 respecto a threshold=0.50:")
    print(f"Precision: {precision_sensible - precision_estandar:+.4f}")
    print(f"Recall:    {recall_sensible - recall_estandar:+.4f}")


if __name__ == "__main__":
    main()
