import numpy as np
import pytest

from mllab.validation import standardize_split, train_test_split


def test_train_test_split_returns_expected_sizes_and_is_reproducible() -> None:
    """El tamaño de la partición es correcto y la semilla produce el mismo resultado."""
    X: np.ndarray = np.arange(200).reshape(100, 2)
    y: np.ndarray = np.arange(100)

    first_split = train_test_split(X, y, test_size=0.2, seed=7)
    second_split = train_test_split(X, y, test_size=0.2, seed=7)

    X_train, X_test, y_train, y_test = first_split
    assert X_train.shape[0] == 80
    assert X_test.shape[0] == 20
    assert y_train.shape[0] == 80
    assert y_test.shape[0] == 20
    for first, second in zip(first_split, second_split):
        np.testing.assert_array_equal(first, second)


def test_train_test_split_rejects_different_sample_counts() -> None:
    """Las entradas con distinto número de muestras producen ValueError."""
    X: np.ndarray = np.zeros((3, 2))
    y: np.ndarray = np.zeros(2)

    with pytest.raises(ValueError, match="misma cantidad de filas"):
        train_test_split(X, y)


@pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1, 1.1])
def test_train_test_split_rejects_invalid_test_size(test_size: float) -> None:
    """test_size debe ser una fracción estrictamente entre cero y uno."""
    X: np.ndarray = np.zeros((3, 2))
    y: np.ndarray = np.zeros(3)

    with pytest.raises(ValueError, match="test_size"):
        train_test_split(X, y, test_size=test_size)


def test_standardize_split_uses_training_statistics_for_test_data() -> None:
    """Los valores de prueba se transforman con las estadísticas de entrenamiento."""
    X_train: np.ndarray = np.array([[0.0, 2.0], [2.0, 4.0]])
    X_test: np.ndarray = np.array([[102.0, 104.0]])

    X_train_scaled, X_test_scaled = standardize_split(X_train, X_test)

    np.testing.assert_allclose(np.mean(X_train_scaled, axis=0), np.zeros(2))
    np.testing.assert_array_equal(X_test_scaled, np.array([[101.0, 101.0]]))
    assert not np.allclose(np.mean(X_test_scaled, axis=0), np.zeros(2))
