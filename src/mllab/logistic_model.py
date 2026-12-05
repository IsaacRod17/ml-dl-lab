import numpy as np


class LogisticRegressionGD:
    """Regresión logística binaria entrenada mediante descenso de gradiente."""

    def __init__(self, learning_rate: float = 0.1, n_iters: int = 1000) -> None:
        if not learning_rate > 0:
            raise ValueError("learning_rate debe ser mayor que cero")
        if not n_iters > 0:
            raise ValueError("n_iters debe ser mayor que cero")

        self.learning_rate: float = learning_rate
        self.n_iters: int = n_iters
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.loss_history: list[float] = []

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """Calcula la función sigmoide con valores acotados numéricamente."""
        z_clipped: np.ndarray = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionGD":
        """Ajusta los parámetros del modelo con descenso de gradiente."""
        if X.ndim != 2:
            raise ValueError("X debe ser una matriz bidimensional")
        if y.ndim != 1:
            raise ValueError("y debe ser un vector unidimensional")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X e y deben tener la misma cantidad de filas")
        if X.shape[0] == 0:
            raise ValueError("X e y deben contener al menos una muestra")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("y debe contener únicamente valores binarios 0 y 1")

        n_samples: int = X.shape[0]
        n_features: int = X.shape[1]
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        self.loss_history.clear()

        for _ in range(self.n_iters):
            z: np.ndarray = X @ self.weights + self.bias
            y_prob: np.ndarray = self._sigmoid(z)
            y_prob_clipped: np.ndarray = np.clip(y_prob, 1e-15, 1 - 1e-15)
            loss: float = float(
                -np.mean(
                    y * np.log(y_prob_clipped)
                    + (1 - y) * np.log(1 - y_prob_clipped)
                )
            )
            self.loss_history.append(loss)

            error: np.ndarray = y_prob - y
            dw: np.ndarray = (1 / n_samples) * (X.T @ error)
            db: float = (1 / n_samples) * float(np.sum(error))
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Devuelve las probabilidades de pertenecer a la clase positiva."""
        if self.weights is None:
            raise RuntimeError("El modelo debe entrenarse con fit() antes de predecir.")
        if X.ndim != 2:
            raise ValueError("X debe ser una matriz bidimensional")
        if X.shape[1] != self.weights.shape[0]:
            raise ValueError(
                "X debe tener el mismo número de columnas que los datos de entrenamiento"
            )

        return self._sigmoid(X @ self.weights + self.bias)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predice etiquetas binarias usando el umbral indicado."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold debe estar entre 0.0 y 1.0")

        return (self.predict_proba(X) >= threshold).astype(int)