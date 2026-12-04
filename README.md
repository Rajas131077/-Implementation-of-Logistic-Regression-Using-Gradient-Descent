# Implementation-of-Logistic-Regression-Using-Gradient-Descent

## AIM:

To write a Python program to implement Logistic Regression using the Gradient Descent algorithm for predicting the placement status of a student.

## EQUIPMENTS REQUIRED:

1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter Notebook
3. Placement_Data.csv

## ALGORITHM

1. Import the required Python libraries such as NumPy, Pandas, and Scikit-learn.
2. Load the `Placement_Data.csv` dataset.
3. Select `ssc_p`, `hsc_p`, `degree_p`, `etest_p`, and `mba_p` as the input features.
4. Select `status` as the target variable and convert `Placed` to 1 and `Not Placed` to 0.
5. Split the dataset into training and testing data.
6. Standardize the input features to improve the performance of Gradient Descent.
7. Initialize the weights, bias, learning rate, and number of iterations.
8. Calculate the predicted probability using the Sigmoid function.
9. Calculate the Binary Cross-Entropy loss and the gradients.
10. Update the weights and bias using the Gradient Descent algorithm.
11. Repeat the process for the specified number of iterations.
12. Predict the placement status using a probability threshold of 0.5 and calculate the accuracy.

## PROGRAM:

```python
# Program to implement Logistic Regression
# using Gradient Descent for predicting
# the placement status of a student.


import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# Load the dataset
data = pd.read_csv("Placement_Data (1).csv")

# Select input features
X = data[
    [
        "ssc_p",
        "hsc_p",
        "degree_p",
        "etest_p",
        "mba_p"
    ]
].values

# Select target variable
y = data["status"].map({
    "Placed": 1,
    "Not Placed": 0
}).values

# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Standardize the input features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize weights and bias
weights = np.zeros(X_train.shape[1])
bias = 0.0

# Learning rate
learning_rate = 0.01

# Number of iterations
iterations = 5000

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


# Number of training samples
n = len(y_train)

# Store loss values
loss_history = []

# Gradient Descent
for i in range(iterations):

    # Calculate linear combination
    z = np.dot(X_train, weights) + bias

    # Calculate predicted probabilities
    y_prob = sigmoid(z)

    # Calculate Binary Cross-Entropy loss
    loss = -(1 / n) * np.sum(
        y_train * np.log(y_prob + 1e-10)
        + (1 - y_train) * np.log(1 - y_prob + 1e-10)
    )

    loss_history.append(loss)

    # Calculate gradients
    dw = (1 / n) * np.dot(
        X_train.T,
        (y_prob - y_train)
    )

    db = (1 / n) * np.sum(
        y_prob - y_train
    )

    # Update weights and bias
    weights = weights - learning_rate * dw
    bias = bias - learning_rate * db


# Prediction on test data
z_test = np.dot(X_test, weights) + bias

probabilities = sigmoid(z_test)

# Convert probabilities to class labels
y_pred = (probabilities >= 0.5).astype(int)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Display results
print("Final Weights:")
print(weights)

print("\nFinal Bias:")
print(bias)

print("\nActual Placement Status:")
print(y_test)

print("\nPredicted Placement Status:")
print(y_pred)

print("\nAccuracy:")
print(accuracy)

print("\nAccuracy Percentage:")
print(accuracy * 100, "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Predict placement for a new student
new_student = np.array([
    [80, 75, 78, 80, 72]
])

# Standardize new student data
new_student_scaled = scaler.transform(new_student)

# Calculate probability
new_z = np.dot(
    new_student_scaled,
    weights
) + bias

new_probability = sigmoid(new_z)

# Convert probability to class
new_prediction = (
    1 if new_probability[0] >= 0.5 else 0
)

print("\nNew Student Details:")
print("SSC Percentage: 80")
print("HSC Percentage: 75")
print("Degree Percentage: 78")
print("E-Test Percentage: 80")
print("MBA Percentage: 72")

print(
    "\nPlacement Probability:",
    new_probability[0]
)

if new_prediction == 1:
    print("Predicted Placement Status: Placed")
else:
    print("Predicted Placement Status: Not Placed")
```

## Output:

<img width="548" height="540" alt="image" src="https://github.com/user-attachments/assets/b89a0019-55ac-4436-af57-cb64a724dbc1" />

## Result:
Thus the program to implement the the Logistic Regression Using Gradient Descent is written and verified using python programming.

