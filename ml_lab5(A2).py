# ============================================
# Lab 05 - A1 & A2 Combined
# Cardiovascular Disease Dataset
# ============================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
import numpy as np

# -------------------------
# A1: Train Linear Regression with One Feature
# -------------------------

# Load dataset
df = pd.read_csv("Cardiovascular_Disease_Dataset.csv")

# Separate features and target
if 'target' in df.columns:
    X = df.drop('target', axis=1)
    y = df['target']
else:
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

# Keep only numeric columns
X = X.select_dtypes(include=['int64', 'float64'])

# Remove ID-like columns if they exist
X = X.drop(columns=[col for col in ['patientid', 'id', 'ID'] if col in X.columns], errors='ignore')

# Pick first meaningful feature
first_feature = X.columns[0]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X[[first_feature]], y, test_size=0.2, random_state=42
)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

print("A1: Model trained with one meaningful feature:", first_feature)

# -------------------------
# A2: Calculate MSE, RMSE, MAPE, R²
# -------------------------

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Metrics for Train set
train_MSE = mean_squared_error(y_train, y_train_pred)
train_RMSE = np.sqrt(train_MSE)
train_MAPE = mean_absolute_percentage_error(y_train, y_train_pred)
train_R2 = r2_score(y_train, y_train_pred)

# Metrics for Test set
test_MSE = mean_squared_error(y_test, y_test_pred)
test_RMSE = np.sqrt(test_MSE)
test_MAPE = mean_absolute_percentage_error(y_test, y_test_pred)
test_R2 = r2_score(y_test, y_test_pred)

# Print results
print("\nA2: Metrics for One Feature Linear Regression")
print("Train Data -> MSE:", train_MSE, "RMSE:", train_RMSE, "MAPE:", train_MAPE, "R²:", train_R2)
print("Test Data  -> MSE:", test_MSE, "RMSE:", test_RMSE, "MAPE:", test_MAPE, "R²:", test_R2)
