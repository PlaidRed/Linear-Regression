import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from linear_regression import LinearRegression

# Load dataset
diabetes = load_diabetes(as_frame=True)

df = diabetes.frame

# Extract BMI and target
X = df["bmi"].to_numpy()
y = df["target"].to_numpy()

# Split dataset
X_train, X_test, y_train, y_test, = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
        )

# Initialize model
model = LinearRegression(
        learning_rate=0.1,
        iterations=10000
        )

# Train model
model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Display results
print("Training completed!")

print("\nModel parameters:")
print("Intercept:", model.b0_)
print("Slope:", model.b1_)

print("\nDataset information:")
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

print("\nFirst 10 predictions:")
for actual, predicted in zip(y_test[:10], predictions[:10]):
    print(f"Actual: {actual:.2f} | Predicted: {predicted:.2f}")

# Visualize training cost
plt.figure(figsize=(10, 6))

plt.plot(model.cost_history_)

plt.xlabel("Iterations")
plt.ylabel("Mean Squared Error")
plt.title("Linear Regression Training History")

plt.grid(True)
plt.show()

# Visualize predictions
plt.figure(figsize=(10, 6))

plt.scatter(X_test, y_test, alpha=0.6, label="Actual values")

# Sort X for a properly connected regression line
sorted_indices = np.argsort(X_test)

plt.plot(
        X_test[sorted_indices],
        predictions[sorted_indices],
        label="Regression line"
        )

plt.xlabel("BMI (Standardized)")
plt.ylabel("Disease Progression")
plt.title("Linear Regression Predictions")

plt.legend()
plt.grid(True)
plt.show()
