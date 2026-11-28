import streamlit as st
from predict_rf import load_model, predict_record

st.set_page_config(page_title="Approval Predictor", page_icon="✅", layout="centered")

# Custom CSS styles for Streamlit
st.markdown(
    """
    <style>
      .stApp {
        background-color: #f3f4f6;
      }
      .title-card {
        background: #ffffff;
        padding: 20px 24px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        margin-bottom: 18px;
      }
      .title-card h1 {
        margin: 0 0 6px 0;
        font-size: 1.6rem;
        color: #111827;
      }
      .title-card p {
        margin: 0;
        color: #6b7280;
        font-size: 0.95rem;
      }
      .result-approved {
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
        padding: 16px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.05rem;
        text-align: center;
        margin-top: 14px;
      }
      .result-denied {
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
        padding: 16px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.05rem;
        text-align: center;
        margin-top: 14px;
      }
      div.stButton > button {
        width: 100%;
        background-color: #2563eb;
        color: #ffffff;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        border: none;
      }
      div.stButton > button:hover {
        background-color: #1d4ed8;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="title-card">
      <h1>Approval Prediction</h1>
      <p>Random Forest Pipeline • Powered by Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True,
)

pipe = load_model()
preprocessor = pipe.named_steps["preprocessor"]
num_cols = list(preprocessor.transformers_[0][2])
cat_cols = list(preprocessor.transformers_[1][2])
cat_options = {
    col: list(cats)
    for col, cats in zip(
        cat_cols,
        preprocessor.named_transformers_["cat"].named_steps["onehot"].categories_,
    )
}

user_input = {}

with st.form("approval_form"):
    for col in cat_cols:
        user_input[col] = st.selectbox(col, options=cat_options[col])

    for col in num_cols:
        user_input[col] = st.number_input(col, value=0.0, step=1.0)

    submitted = st.form_submit_button("Predict Approval")

if submitted:
    outcome = predict_record(user_input)
    pct = outcome["probability"] * 100

    if outcome["approved"] == 1:
        st.markdown(
            f'<div class="result-approved">Approved ({pct:.1f}% approval probability)</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="result-denied">Denied ({pct:.1f}% approval probability)</div>',
            unsafe_allow_html=True,
        )
