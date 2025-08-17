import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
import numpy as np

# Function to train Linear Regression with all attributes
def train_linear_regression_all_features(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

# Function to evaluate regression model
def evaluate_regression_model(y_true_train, y_pred_train, y_true_test, y_pred_test):
    metrics = {
        "Train_MSE": mean_squared_error(y_true_train, y_pred_train),
        "Train_RMSE": np.sqrt(mean_squared_error(y_true_train, y_pred_train)),
        "Train_MAPE": mean_absolute_percentage_error(y_true_train, y_pred_train),
        "Train_R2": r2_score(y_true_train, y_pred_train),
        "Test_MSE": mean_squared_error(y_true_test, y_pred_test),
        "Test_RMSE": np.sqrt(mean_squared_error(y_true_test, y_pred_test)),
        "Test_MAPE": mean_absolute_percentage_error(y_true_test, y_pred_test),
        "Test_R2": r2_score(y_true_test, y_pred_test)
    }
    return metrics

if __name__ == "__main__":
    # Load dataset
    df = pd.read_csv("Cardiovascular_Disease_Dataset.csv")

    # Ensure 'age' is present
    if 'age' not in df.columns:
        raise ValueError("The dataset must contain an 'age' column for this task.")

    # Columns to drop if present
    drop_cols = ['age', 'cardio']
    drop_cols = [col for col in drop_cols if col in df.columns]

    # Prepare X and y
    X_multi = df.drop(columns=drop_cols)
    y_multi = df['age']

    # Check if we still have features left
    if X_multi.shape[1] == 0:
        raise ValueError("No features left for training after dropping target columns.")

    # Train-test split
    X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y_multi, test_size=0.2, random_state=42)

    # Train model
    model_multi = train_linear_regression_all_features(X_train_m, y_train_m)

    # Predictions
    y_train_pred_m = model_multi.predict(X_train_m)
    y_test_pred_m = model_multi.predict(X_test_m)

    # Evaluate
    metrics_a3 = evaluate_regression_model(y_train_m, y_train_pred_m, y_test_m, y_test_pred_m)
    print("A3 Evaluation Metrics:", metrics_a3)
