#!/usr/bin/env python
"""Compara regresión logística, árboles y ensambles en un problema no lineal."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from mllab.logistic_model import LogisticRegressionGD
from mllab.reproducibility import set_seed
from mllab.validation import standardize_split, train_test_split


def imprimir_metricas(
    nombre: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Imprime accuracy y F1 para las predicciones del conjunto de prueba."""
    accuracy: float = float(accuracy_score(y_test, y_pred))
    f1: float = float(f1_score(y_test, y_pred))

    print(f"\n{nombre} (Test)")
    print(f"accuracy:  {accuracy:.4f}")
    print(f"f1_score:  {f1:.4f}")


def main() -> None:
    """Genera los datos, compara los modelos e informa las variables importantes."""
    # Fijar la semilla global y la del generador hace reproducible el ejemplo.
    set_seed(42)
    X, y = make_classification(
        n_samples=1200,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_clusters_per_class=2,
        flip_y=0.08,
        random_state=42,
    )

    # Separar los datos antes de escalar para evitar filtrar información de Test.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        seed=42,
    )
    X_train_sc, X_test_sc = standardize_split(X_train, X_test)

    # La regresión logística usa datos escalados para facilitar el descenso.
    modelo_logistico: LogisticRegressionGD = LogisticRegressionGD(
        learning_rate=0.1,
        n_iters=1500,
    )
    modelo_logistico.fit(X_train_sc, y_train)
    predicciones_logisticas: np.ndarray = modelo_logistico.predict(X_test_sc)
    imprimir_metricas("LogisticRegressionGD", y_test, predicciones_logisticas)

    # Los árboles y ensambles usan los valores originales, sin estandarizar.
    modelo_arbol: DecisionTreeClassifier = DecisionTreeClassifier(
        max_depth=None,
        random_state=42,
    )
    modelo_arbol.fit(X_train, y_train)
    predicciones_arbol: np.ndarray = modelo_arbol.predict(X_test)
    imprimir_metricas("DecisionTreeClassifier", y_test, predicciones_arbol)

    modelo_bosque: RandomForestClassifier = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )
    modelo_bosque.fit(X_train, y_train)
    predicciones_bosque: np.ndarray = modelo_bosque.predict(X_test)
    imprimir_metricas("RandomForestClassifier", y_test, predicciones_bosque)

    modelo_hist_gradient: HistGradientBoostingClassifier = (
        HistGradientBoostingClassifier(random_state=42)
    )
    modelo_hist_gradient.fit(X_train, y_train)
    predicciones_hist_gradient: np.ndarray = modelo_hist_gradient.predict(X_test)
    imprimir_metricas(
        "HistGradientBoostingClassifier",
        y_test,
        predicciones_hist_gradient,
    )

    # Ordenar las importancias para mostrar primero las variables más influyentes.
    indices_importancia: np.ndarray = np.argsort(
        modelo_bosque.feature_importances_
    )[::-1]
    print("\nVariables más importantes según RandomForestClassifier:")
    for indice in indices_importancia[:5]:
        print(
            f"Variable {indice}: "
            f"{modelo_bosque.feature_importances_[indice]:.4f}"
        )


if __name__ == "__main__":
    main()
