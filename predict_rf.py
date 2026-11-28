import joblib
import pandas as pd

# Load saved Random Forest pipeline and preprocessor
rf_pipeline = joblib.load("model_pipeline.joblib")
preprocessor = joblib.load("preprocessor.joblib")

# Load new records
new_df = pd.read_csv("new_data.csv")

# Drop non-feature columns if present
for col in ["ZipCode", "Gender", "Ethnicity", "Approved"]:
    if col in new_df.columns:
        new_df = new_df.drop(columns=[col])

# Re-preprocess features only (if needed separately)
X_new_processed = preprocessor.transform(new_df)
print("Preprocessed feature matrix shape:", X_new_processed.shape)

# Predict class and approval probability with Random Forest
new_df["Predicted_Approved"] = rf_pipeline.predict(new_df)
new_df["Approval_Probability"] = rf_pipeline.predict_proba(new_df)[:, 1]

new_df.to_csv("rf_predictions.csv", index=False)
print("Saved predictions to 'rf_predictions.csv'.")
