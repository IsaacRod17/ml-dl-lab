import numpy as np
import pytest

from mllab.linear_model import LinearRegressionGD


@pytest.mark.parametrize(
    ("learning_rate", "n_iters"),
    [
        (0.0, 1000),
        (-0.1, 1000),
        (float("nan"), 1000),
        (0.01, 0),
        (0.01, -1),
    ],
)
def test_linear_regression_rejects_non_positive_hyperparameters(
    learning_rate: float, n_iters: int
) -> None:
    """Rechaza tasas de aprendizaje e iteraciones no positivas."""
    with pytest.raises(ValueError):
        LinearRegressionGD(learning_rate=learning_rate, n_iters=n_iters)


@pytest.mark.parametrize("alpha", [-0.1, float("nan")])
def test_linear_regression_rejects_invalid_alpha(alpha: float) -> None:
    """Rechaza valores negativos o no numéricos para la regularización."""
    with pytest.raises(ValueError):
        LinearRegressionGD(alpha=alpha)


def test_linear_regression_fit_trains_and_resets_loss_history() -> None:
    """Entrena el modelo, predice la relación lineal y reinicia el historial."""
    X: np.ndarray = np.array([[0.0], [1.0], [2.0], [3.0]])
    y: np.ndarray = np.array([1.0, 3.0, 5.0, 7.0])
    model: LinearRegressionGD = LinearRegressionGD(learning_rate=0.1, n_iters=500)

    assert model.fit(X, y) is model
    assert len(model.loss_history) == 500
    assert model.predict(X) == pytest.approx(y, abs=1e-5)

    model.fit(X, y)
    assert len(model.loss_history) == 500


def test_linear_regression_ridge_reduces_weight_magnitude_on_noisy_data() -> None:
    """La regularización Ridge reduce la norma de los pesos con datos ruidosos."""
    rng: np.random.Generator = np.random.default_rng(42)
    X: np.ndarray = rng.normal(size=(200, 4))
    y: np.ndarray = X @ np.array([3.0, -2.0, 1.5, 0.5]) + rng.normal(
        scale=0.5, size=200
    )

    unregularized: LinearRegressionGD = LinearRegressionGD(
        learning_rate=0.01, n_iters=1000, alpha=0.0
    ).fit(X, y)
    regularized: LinearRegressionGD = LinearRegressionGD(
        learning_rate=0.01, n_iters=1000, alpha=1.0
    ).fit(X, y)

    assert unregularized.weights is not None
    assert regularized.weights is not None
    assert np.linalg.norm(regularized.weights) < np.linalg.norm(unregularized.weights)


@pytest.mark.parametrize(
    ("X", "y"),
    [
        (np.array([1.0, 2.0]), np.array([1.0, 2.0])),
        (np.array([[1.0], [2.0]]), np.array([[1.0], [2.0]])),
        (np.array([[1.0], [2.0]]), np.array([1.0])),
    ],
)
def test_linear_regression_fit_rejects_invalid_shapes(
    X: np.ndarray, y: np.ndarray
) -> None:
    """Rechaza entradas que no tengan las dimensiones y filas requeridas."""
    with pytest.raises(ValueError):
        LinearRegressionGD().fit(X, y)


def test_linear_regression_predict_requires_fit_and_matching_features() -> None:
    """Exige entrenamiento previo y el mismo número de características."""
    model: LinearRegressionGD = LinearRegressionGD()

    with pytest.raises(
        RuntimeError,
        match="El modelo debe entrenarse con fit\\(\\) antes de predecir\\.",
    ):
        model.predict(np.array([[1.0]]))

    model.fit(np.array([[1.0], [2.0]]), np.array([2.0, 4.0]))
    with pytest.raises(ValueError):
        model.predict(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        model.predict(np.array([1.0]))
