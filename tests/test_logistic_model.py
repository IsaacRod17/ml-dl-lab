import numpy as np
import pytest

from mllab.logistic_model import LogisticRegressionGD


@pytest.mark.parametrize(
    ("learning_rate", "n_iters"),
    [
        (0.0, 1000),
        (-0.1, 1000),
        (float("nan"), 1000),
        (0.1, 0),
        (0.1, -1),
    ],
)
def test_logistic_regression_rejects_non_positive_hyperparameters(
    learning_rate: float, n_iters: int
) -> None:
    """Rechaza tasas de aprendizaje e iteraciones no positivas."""
    with pytest.raises(ValueError):
        LogisticRegressionGD(learning_rate=learning_rate, n_iters=n_iters)


def test_logistic_regression_fit_trains_and_resets_loss_history() -> None:
    """Entrena el clasificador y reinicia el historial de pérdidas."""
    X: np.ndarray = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y: np.ndarray = np.array([0, 0, 1, 1])
    model: LogisticRegressionGD = LogisticRegressionGD(
        learning_rate=0.1, n_iters=500
    )

    assert model.fit(X, y) is model
    assert len(model.loss_history) == 500
    assert model.loss_history[-1] < model.loss_history[0]
    np.testing.assert_array_equal(model.predict(X), y)
    assert np.all((model.predict_proba(X) >= 0.0) & (model.predict_proba(X) <= 1.0))

    model.fit(X, y)
    assert len(model.loss_history) == 500


@pytest.mark.parametrize(
    ("X", "y"),
    [
        (np.array([1.0, 2.0]), np.array([0, 1])),
        (np.array([[1.0], [2.0]]), np.array([[0], [1]])),
        (np.array([[1.0], [2.0]]), np.array([0])),
        (np.array([[1.0], [2.0]]), np.array([0, 2])),
        (np.empty((0, 1)), np.array([], dtype=int)),
    ],
)
def test_logistic_regression_fit_rejects_invalid_inputs(
    X: np.ndarray, y: np.ndarray
) -> None:
    """Rechaza formas incompatibles, datos vacíos y etiquetas no binarias."""
    with pytest.raises(ValueError):
        LogisticRegressionGD().fit(X, y)


def test_logistic_regression_predict_validates_training_features_and_threshold() -> None:
    """Exige entrenamiento previo y valida características y umbral."""
    model: LogisticRegressionGD = LogisticRegressionGD()

    with pytest.raises(RuntimeError):
        model.predict_proba(np.array([[1.0]]))

    model.fit(np.array([[-1.0], [1.0]]), np.array([0, 1]))
    with pytest.raises(ValueError):
        model.predict_proba(np.array([1.0]))
    with pytest.raises(ValueError):
        model.predict_proba(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        model.predict(np.array([[1.0]]), threshold=1.1)
