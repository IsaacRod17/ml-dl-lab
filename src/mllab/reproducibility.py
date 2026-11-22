import random
import numpy as np


def set_seed(seed: int = 42) -> np.random.Generator:
    """Fija las semillas globales y devuelve un generador reproducible."""
    # Rechazar valores que no sean enteros, incluyendo los booleanos.
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed debe ser un entero mayor o igual a 0")

    # Normalizar tipos compatibles de NumPy y validar el rango.
    seed_int: int = int(seed)
    if seed_int < 0:
        raise ValueError("seed debe ser un entero mayor o igual a 0")

    # Aplicar la misma semilla a las APIs aleatorias globales.
    random.seed(seed_int)
    np.random.seed(seed_int)

    # Crear un generador moderno independiente para uso local.
    return np.random.default_rng(seed_int)
