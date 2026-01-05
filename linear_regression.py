import numpy as np
import pandas as pd
train_df = pd.read_csv("Linear Regression Train.csv")
test_df = pd.read_csv("Linear Regression Test.csv")
X_train = train_df.drop(columns=["target"]).values
y_train = train_df["target"].values
X_test = test_df.values
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
def gradient_descent(X, y, alpha, iterations):
    m, n = X.shape
    w = np.zeros(n)
    b = 0
    for i in range(iterations):
        y_pred = np.dot(X, w) + b
        dw = (1/m) * np.dot(X.T, (y_pred - y))
        db = (1/m) * np.sum(y_pred - y)
        w -= alpha * dw
        b -= alpha * db
        if i % 100 == 0:
            cost = (1/(2*m)) * np.sum((y_pred - y)**2)
            print(f"iteration:{i}, cost:{cost}")
    return w, b

alpha = 0.01
iterations = 500
w, b = gradient_descent(X_train, y_train, alpha,iterations)
predictions = np.dot(X_test, w) + b
output_df = test_df.copy()
output_df["predicted_target"] = predictions
output_df.to_csv("Linear_Regression_Predictions.csv", index=False)
y_train_pred = np.dot(X_train, w) + b
ss_res = np.sum((y_train - y_train_pred) ** 2)
ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
r2_train = 1 - (ss_res / ss_tot)
print("training r2 score:", r2_train)


