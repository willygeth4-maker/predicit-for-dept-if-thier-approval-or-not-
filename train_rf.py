import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Create synthetic data in memory (no CSV file needed)
rng = np.random.default_rng(42)
n_samples = 500

df = pd.DataFrame({
    "Industry": rng.choice(["Financials", "Tech", "Healthcare", "Retail"], size=n_samples),
    "Citizen": rng.choice(["ByBirth", "ByOtherMeans"], size=n_samples),
    "Age": rng.integers(18, 70, size=n_samples),
    "Income": rng.normal(55000, 20000, size=n_samples).clip(10000, 200000),
    "Debt": rng.normal(12000, 8000, size=n_samples).clip(0, 100000),
    "CreditScore": rng.integers(300, 850, size=n_samples),
    "YearsEmployed": rng.integers(0, 35, size=n_samples),
})

# Synthetic target rule for testing
score_signal = (
    (df["CreditScore"] > 650).astype(int)
    + (df["Income"] > 50000).astype(int)
    - (df["Debt"] > 25000).astype(int)
)
df["Approved"] = (score_signal >= 1).astype(int)

# 2. Separate features and target
X = df.drop(columns=["Approved"])
y = df["Approved"]

categorical_cols = ["Industry", "Citizen"]
numerical_cols = [col for col in X.columns if col not in categorical_cols]

# 3. Preprocessing + Random Forest pipeline
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), numerical_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), categorical_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
])

rf_pipeline.fit(X_train, y_train)
preds = rf_pipeline.predict(X_test)
print(f"Test Accuracy (on synthetic data): {accuracy_score(y_test, preds):.4f}")

# 4. Save trained pipeline
joblib.dump(rf_pipeline, "model_pipeline.joblib")
print("Saved 'model_pipeline.joblib'.")
