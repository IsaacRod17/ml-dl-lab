import numpy as np
import pytest

from mllab.metrics import cosine_similarity


def test_cosine_similarity_returns_native_float() -> None:
    """Vectores alineados tienen similitud uno y el resultado es float nativo."""
    result: float = cosine_similarity(np.array([1, 2]), np.array([2, 4]))

    assert result == pytest.approx(1.0)
    assert type(result) is float


def test_cosine_similarity_returns_zero_for_orthogonal_vectors() -> None:
    """Vectores perpendiculares tienen similitud cero."""
    result: float = cosine_similarity(np.array([1, 0]), np.array([0, 1]))

    assert result == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.array([[1.0, 2.0]]), np.array([1.0, 2.0])),
        (np.array([]), np.array([])),
        (np.array([1.0, 2.0]), np.array([1.0])),
    ],
)
def test_cosine_similarity_rejects_invalid_shapes(
    a: np.ndarray, b: np.ndarray
) -> None:
    """Rechaza vectores multidimensionales, vacíos o de distinta forma."""
    with pytest.raises(ValueError):
        cosine_similarity(a, b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.array([0.0, 0.0]), np.array([1.0, 2.0])),
        (np.array([1.0, 2.0]), np.array([0.0, 0.0])),
    ],
)
def test_cosine_similarity_rejects_zero_vectors(
    a: np.ndarray, b: np.ndarray
) -> None:
    """Rechaza vectores cero para evitar dividir por cero."""
    with pytest.raises(ValueError, match="vector cero"):
        cosine_similarity(a, b)
