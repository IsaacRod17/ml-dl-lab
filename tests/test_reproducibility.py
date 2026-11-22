import random

import numpy as np
import pytest

from mllab.reproducibility import set_seed


def test_set_seed_returns_reproducible_generator() -> None:
    """El generador devuelve la misma secuencia con la misma semilla."""
    first: np.random.Generator = set_seed(42)
    second: np.random.Generator = set_seed(42)

    np.testing.assert_array_equal(first.random(5), second.random(5))


def test_set_seed_reseeds_python_and_numpy_globals() -> None:
    """Las APIs globales de Python y NumPy quedan reiniciadas."""
    set_seed(123)
    python_value: float = random.random()
    numpy_value: float = float(np.random.random())

    set_seed(123)
    assert random.random() == python_value
    assert float(np.random.random()) == numpy_value


@pytest.mark.parametrize("seed", [True, False, -1, 1.5, "42", None])
def test_set_seed_rejects_invalid_values(seed: object) -> None:
    """Los valores inválidos producen ValueError."""
    with pytest.raises(ValueError, match="seed debe ser"):
        set_seed(seed)  # type: ignore[arg-type]
