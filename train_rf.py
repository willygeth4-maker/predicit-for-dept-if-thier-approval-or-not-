import joblib
import pandas as pd
from google.colab import files
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load dataset
try:
    df = pd.read_csv("dataset.csv")
except FileNotFoundError:
    print("Error: 'dataset.csv' not found. Please upload it to Colab first.")
    df = None

if df is not None:
    # 2. Clean duplicates and select features
    df = df.drop_duplicates()

    cols_to_drop = [c for c in ["ZipCode", "Gender", "Ethnicity"] if c in df.columns]
    X = df.drop(columns=["Approved"] + cols_to_drop)
    y = df["Approved"]

    if y.dtype == "object":
        y = y.map({"Yes": 1, "No": 0, "Approved": 1, "Denied": 0, True: 1, False: 0}).fillna(y)

    categorical_cols = [c for c in ["Industry", "Citizen"] if c in X.columns]
    numerical_cols = [c for c in X.columns if c not in categorical_cols]

    # 3. Preprocessing pipelines
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols)
        ],
        remainder="drop"
    )

    # 4. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 5. Build and train Random Forest pipeline
    rf_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    rf_pipeline.fit(X_train, y_train)

    # 6. Evaluate
    y_pred = rf_pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Random Forest Accuracy: {acc:.4f}\n")
    print(classification_report(y_test, y_pred))

    # 7. Export fitted preprocessor and full Random Forest pipeline
    joblib.dump(rf_pipeline.named_steps["preprocessor"], "preprocessor.joblib")
    joblib.dump(rf_pipeline, "model_pipeline.joblib")
    print("Saved 'preprocessor.joblib' and 'model_pipeline.joblib'.")

    files.download("preprocessor.joblib")
    files.download("model_pipeline.joblib")
