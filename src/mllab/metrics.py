import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calcula la similitud coseno entre dos vectores no vacíos."""
    vector_a: np.ndarray = np.asarray(a, dtype=float)
    vector_b: np.ndarray = np.asarray(b, dtype=float)

    if vector_a.ndim != 1 or vector_b.ndim != 1:
        raise ValueError("a y b deben ser vectores unidimensionales")
    if vector_a.size == 0 or vector_b.size == 0:
        raise ValueError("a y b no pueden estar vacíos")
    if vector_a.shape != vector_b.shape:
        raise ValueError("a y b deben tener la misma forma")

    norm_a: np.float64 = np.linalg.norm(vector_a)
    norm_b: np.float64 = np.linalg.norm(vector_b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("No se puede calcular la similitud coseno de un vector cero")

    similarity: np.float64 = np.dot(vector_a, vector_b) / (norm_a * norm_b)
    return float(similarity)