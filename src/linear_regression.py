import numpy as np

class LinearRegression:

    def __init__(self, learning_rate=0.1, iterations=10000):

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if iterations <= 0:
            raise ValueError("Iterations must be positive.")

        self.learning_rate = learning_rate
        self.iterations = iterations

        # Model parameters
        self.b0_ = 0.0
        self.b1_ = 0.0

        # Training history
        self.cost_history_ = []

        # Track whether the model has been trained
        self.is_fitted_ = False

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 1 or y.ndim != 1:
            raise ValueError("X and y must be one-dimesional.")

        if len(X) == 0 or len(X) != len(y):
            raise ValueError("X and y must have equal, nonzero lengths.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain finite values.")

        n = len(X)

        # Reset model parameters
        self.b0_ = 0.0
        self.b1_ = 0.0
        self.cost_history_ = []

        # Gradient descent
        for i in range(self.iterations):

            # Calculate predictions
            y_predicted = self.b0_ + self.b1_ * X

            # Calculate errors
            errors = y - y_predicted

            # Calculate gradients
            db0 = (-2 / n) * np.sum(errors)
            db1 = (-2 / n) * np.sum(X * errors)

            # Update parameters
            self.b0_ -= self.learning_rate * db0
            self.b1_ -= self.learning_rate * db1

            # Calculate cost after update
            predictions = self.b0_ + self.b1_ * X

            mse = np.mean((y - predictions) ** 2)

            self.cost_history_.append(mse)

        self.is_fitted_ = True

        return self

    def predict(self, X):

        if not self.is_fitted_:
            raise RuntimeError("Model must be trained before prediction.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 1:
            raise ValueError("X must be one-dimensional.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        # Generate predictions
        predictions = self.b0_ + self.b1_ * X

        return predictions
