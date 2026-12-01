import numpy as np
import pytest

from mllab.preprocessing import standardize


def test_standardize_centers_and_scales_each_column() -> None:
    """Cada columna queda centrada y escalada con su media y desviación."""
    X: np.ndarray = np.array([[1.0, 10.0], [3.0, 14.0], [5.0, 18.0]])

    X_scaled, mean, std = standardize(X)

    np.testing.assert_allclose(mean, np.array([3.0, 14.0]))
    np.testing.assert_allclose(std, np.array([np.sqrt(8 / 3), np.sqrt(32 / 3)]))
    np.testing.assert_allclose(np.mean(X_scaled, axis=0), np.zeros(2), atol=1e-12)
    np.testing.assert_allclose(np.std(X_scaled, axis=0), np.ones(2))


def test_standardize_uses_one_for_constant_column_std() -> None:
    """Una columna constante se estandariza sin dividir por cero."""
    X: np.ndarray = np.array([[2.0, 1.0], [2.0, 3.0]])

    X_scaled, mean, std = standardize(X)

    np.testing.assert_array_equal(mean, np.array([2.0, 2.0]))
    np.testing.assert_array_equal(std, np.array([1.0, 1.0]))
    np.testing.assert_array_equal(X_scaled, np.array([[0.0, -1.0], [0.0, 1.0]]))


@pytest.mark.parametrize(
    "X",
    [np.array([1.0, 2.0]), np.array(1.0), [[1.0, 2.0]]],
)
def test_standardize_rejects_non_2d_numpy_arrays(X: object) -> None:
    """La entrada debe ser un arreglo de NumPy bidimensional."""
    with pytest.raises(ValueError, match="bidimensional"):
        standardize(X)  # type: ignore[arg-type]
