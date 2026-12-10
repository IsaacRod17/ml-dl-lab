import numpy as np

from mllab.preprocessing import standardize
from mllab.reproducibility import set_seed


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Divide X e y en conjuntos de entrenamiento y prueba reproducibles."""
    if X.shape[0] != y.shape[0]:
        raise ValueError("X e y deben tener la misma cantidad de filas")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size debe estar entre 0.0 y 1.0")

    n_samples: int = X.shape[0]
    rng: np.random.Generator = set_seed(seed)
    indices: np.ndarray = rng.permutation(n_samples)
    n_test: int = int(np.ceil(n_samples * test_size))
    test_indices: np.ndarray = indices[:n_test]
    train_indices: np.ndarray = indices[n_test:]

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def standardize_split(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estandariza ambos conjuntos usando solo las estadísticas de entrenamiento."""
    X_train_scaled, mean, std = standardize(X_train)
    X_test_scaled: np.ndarray = (X_test - mean) / std

    return X_train_scaled, X_test_scaled
