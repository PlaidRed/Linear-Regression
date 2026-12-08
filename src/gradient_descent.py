import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes

def predict(X, b0, b1):
    return b0 + b1 * X

def mean_squared_error(y_actual, y_predicted):
    errors = y_actual - y_predicted
    return np.mean(errors ** 2)

def gradient_descent(X, y, learning_rate, iterations):

    # Initialize parameters
    b0 = 0.0
    b1 = 0.0

    n = len(X)

    cost_history = []

    for i in range(iterations):

        # Calculate predictions
        y_predicted = predict(X, b0, b1)

        # Calculate residuals
        errors = y - y_predicted

        # Calculate gradients
        db0 = (-2 / n) * np.sum(errors)
        db1 = (-2 / n) * np.sum(X * errors)

        # Update parameters
        b0 = b0 - learning_rate * db0
        b1 = b1 - learning_rate * db1

        # Calculate and store new cost
        predictions = predict(X, b0, b1)

        cost = mean_squared_error(y, predictions)

        cost_history.append(cost)

    return b0, b1, cost_history

# Load the diabetes dataset
diabetes = load_diabetes(as_frame=True)

df = diabetes.frame

# Extract BMI and target
X = df["bmi"].to_numpy()
y = df["target"].to_numpy()

# Gradient descent configuration
learning_rate = 1.0
iterations = 10000

# Train model
b0, b1, cost_history = gradient_descent(
        X,
        y,
        learning_rate,
        iterations
        )

# Display results
print("Training results")
print("Intercept:", b0)
print("Slope:", b1)
print("Initial MSE:", 5929.8849)
print("Final MSE:", cost_history[-1])

# Visualize cost history
plt.figure(figsize=(10, 6))

plt.plot(cost_history)

plt.xlabel("Iterations")
plt.ylabel("Mean Squared Error")
plt.title("Gradient Descent Cost History")

plt.grid(True)
plt.show()
