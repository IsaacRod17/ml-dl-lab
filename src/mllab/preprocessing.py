import numpy as np


def standardize(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estandariza cada característica y devuelve los datos y sus estadísticas."""
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise ValueError("X debe ser un arreglo de NumPy bidimensional")

    mean: np.ndarray = np.mean(X, axis=0)
    std: np.ndarray = np.std(X, axis=0)
    std[std == 0] = 1.0
    X_scaled: np.ndarray = (X - mean) / std

    return X_scaled, mean, std