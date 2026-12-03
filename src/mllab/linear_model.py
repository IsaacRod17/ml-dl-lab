import numpy as np


class LinearRegressionGD:
    """Regresión lineal entrenada mediante descenso de gradiente."""

    def __init__(
        self, learning_rate: float = 0.01, n_iters: int = 1000, alpha: float = 0.0
    ) -> None:
        if not learning_rate > 0:
            raise ValueError("learning_rate debe ser mayor que cero")
        if not n_iters > 0:
            raise ValueError("n_iters debe ser mayor que cero")
        if not alpha >= 0:
            raise ValueError("alpha debe ser mayor o igual que cero")

        self.learning_rate: float = learning_rate
        self.n_iters: int = n_iters
        self.alpha: float = alpha
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionGD":
        """Ajusta los parámetros del modelo con descenso de gradiente."""
        if X.ndim != 2:
            raise ValueError("X debe ser una matriz bidimensional")
        if y.ndim != 1:
            raise ValueError("y debe ser un vector unidimensional")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X e y deben tener la misma cantidad de filas")
        if X.shape[0] == 0:
            raise ValueError("X e y deben contener al menos una muestra")

        n_samples: int = X.shape[0]
        n_features: int = X.shape[1]
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        self.loss_history.clear()

        for _ in range(self.n_iters):
            y_pred: np.ndarray = X @ self.weights + self.bias
            error: np.ndarray = y_pred - y
            self.loss_history.append(float(np.mean(error**2)))
            dw: np.ndarray = (
                (2 / n_samples) * (X.T @ error) + 2 * self.alpha * self.weights
            )
            db: float = (2 / n_samples) * float(np.sum(error))
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice valores para las muestras de entrada."""
        if self.weights is None:
            raise RuntimeError("El modelo debe entrenarse con fit() antes de predecir.")
        if X.ndim != 2:
            raise ValueError("X debe ser una matriz bidimensional")
        if X.shape[1] != self.weights.shape[0]:
            raise ValueError(
                "X debe tener el mismo número de columnas que los datos de entrenamiento"
            )

        return X @ self.weights + self.bias
