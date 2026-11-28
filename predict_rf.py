import joblib
import pandas as pd

MODEL_PATH = "model_pipeline.joblib"
_pipeline = None


def load_model():
    global _pipeline
    if _pipeline is None:
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def predict_record(record: dict) -> dict:
    pipe = load_model()
    df_in = pd.DataFrame([record])

    for col in ["ZipCode", "Gender", "Ethnicity", "Approved"]:
        if col in df_in.columns:
            df_in = df_in.drop(columns=[col])

    pred = int(pipe.predict(df_in)[0])
    prob = float(pipe.predict_proba(df_in)[0][1])
    return {"approved": pred, "probability": prob}
