import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("Cardiovascular_Disease_Dataset.csv")

# Separate features (X) and target (y)
if 'target' in df.columns:
    X = df.drop('target', axis=1)
    y = df['target']
else:
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

# Keep only numeric features
X = X.select_dtypes(include=['int64', 'float64'])

# Drop ID-like columns
id_like_columns = ['patientid', 'id', 'ID']
X = X.drop(columns=[col for col in id_like_columns if col in X.columns], errors='ignore')

# Choose the first meaningful feature (example: age)
first_feature = X.columns[0]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X[[first_feature]], y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

print("A1: Model trained with one meaningful feature:", first_feature)

# 🔎 Example: check prediction for first 5 test samples
sample_values = X_test.head(5)
predictions = model.predict(sample_values)

print("\n--- Example Check ---")
print("Feature used:", first_feature)
print("Sample input values:\n", sample_values.values.flatten())
print("Predicted outputs:\n", predictions)
