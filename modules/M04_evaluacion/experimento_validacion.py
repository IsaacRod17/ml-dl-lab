#!/usr/bin/env python
"""Compara el sobreajuste de árboles de decisión con un conjunto de prueba."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from mllab.reproducibility import set_seed
from mllab.validation import standardize_split, train_test_split


def main() -> None:
    """Genera datos, entrena dos árboles y muestra sus métricas de evaluación."""
    # Fijar las semillas permite reproducir tanto los datos como la partición.
    set_seed(42)
    X, y = make_classification(
        n_samples=600,
        n_features=10,
        n_informative=5,
        random_state=42,
    )

    # Reservar el conjunto de prueba antes de calcular las estadísticas de escala.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        seed=42,
    )
    X_train_scaled, X_test_scaled = standardize_split(X_train, X_test)

    # El árbol sin límite de profundidad puede ajustarse demasiado a train.
    modelo_memorizador: DecisionTreeClassifier = DecisionTreeClassifier(
        max_depth=None,
        random_state=42,
    )
    modelo_memorizador.fit(X_train_scaled, y_train)

    # Limitar la profundidad reduce la complejidad del árbol.
    modelo_equilibrado: DecisionTreeClassifier = DecisionTreeClassifier(
        max_depth=4,
        random_state=42,
    )
    modelo_equilibrado.fit(X_train_scaled, y_train)

    # La validación cruzada usa solo el conjunto de entrenamiento.
    modelos: list[tuple[str, DecisionTreeClassifier]] = [
        ("Modelo memorizador", modelo_memorizador),
        ("Modelo equilibrado", modelo_equilibrado),
    ]
    print("Evaluación de árboles de decisión")
    print(
        f"Muestras de entrenamiento: {len(y_train)} "
        f"| Muestras de prueba: {len(y_test)}"
    )

    for nombre, modelo in modelos:
        exactitud_train: float = float(modelo.score(X_train_scaled, y_train))
        exactitud_test: float = float(modelo.score(X_test_scaled, y_test))
        puntuaciones_cv: np.ndarray = cross_val_score(
            modelo,
            X_train_scaled,
            y_train,
            cv=5,
        )

        print(f"\n{nombre}")
        print(f"Exactitud en Train: {exactitud_train:.4f}")
        print(f"Exactitud en Test:  {exactitud_test:.4f}")
        print(
            "Validación cruzada (5 folds) - promedio: "
            f"{np.mean(puntuaciones_cv):.4f}"
        )
        print(
            "Validación cruzada (5 folds) - desviación estándar: "
            f"{np.std(puntuaciones_cv):.4f}"
        )


if __name__ == "__main__":
    main()
