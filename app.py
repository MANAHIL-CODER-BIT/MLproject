import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.set_page_config(page_title="AQI Classifier", layout="wide")
st.title("India & Nepal AQI Classification")
st.caption("Quick preset ya custom values se AQI class check karo.")

# Dataset load aur model train (cached)
@st.cache_data
def load_data():
    return pd.read_csv("train_data.csv")

@st.cache_resource
def train_model(df):
    target_col = df.columns[-1]
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
    X = df[feature_cols].fillna(df[feature_cols].median())
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = xgb.XGBClassifier(eval_metric="mlogloss", random_state=42)
    model.fit(X_scaled, y)
    return model, scaler, le, feature_cols, X

df = load_data()
model, scaler, le, feature_cols, X_raw = train_model(df)

# Quick preset buttons taake khud numbers na likhne parein
st.subheader("Quick Sample Presets")
c1, c2, c3, c4 = st.columns(4)
preset_choice = st.session_state.get("preset", "Custom")

if c1.button("Sample 1 (Low)"):
    st.session_state["preset"] = "Sample 1"
    preset_choice = "Sample 1"
if c2.button("Sample 2 (Mid-Low)"):
    st.session_state["preset"] = "Sample 2"
    preset_choice = "Sample 2"
if c3.button("Sample 3 (Mid-High)"):
    st.session_state["preset"] = "Sample 3"
    preset_choice = "Sample 3"
if c4.button("Sample 4 (High)"):
    st.session_state["preset"] = "Sample 4"
    preset_choice = "Sample 4"

row_indices = {
    "Sample 1": 0,
    "Sample 2": max(0, len(X_raw) // 4),
    "Sample 3": max(0, len(X_raw) // 2),
    "Sample 4": max(0, (3 * len(X_raw)) // 4),
}

left, right = st.columns([1.3, 1])

with left:
    st.subheader("Input Features")
    user_vals = {}
    grid_cols = st.columns(2)
    for idx, col in enumerate(feature_cols):
        default_val = float(X_raw[col].median())
        if preset_choice in row_indices:
            default_val = float(X_raw.iloc[row_indices[preset_choice]][col])
        with grid_cols[idx % 2]:
            user_vals[col] = st.number_input(
                col,
                value=round(default_val, 4),
                step=0.1,
                format="%.4f",
                key=f"inp_{col}_{preset_choice}",
            )

with right:
    st.subheader("Prediction Result")
    if st.button("Predict AQI Class", type="primary", use_container_width=True):
        inp_df = pd.DataFrame([user_vals])[feature_cols]
        inp_scaled = scaler.transform(inp_df)
        pred_idx = model.predict(inp_scaled)[0]
        pred_label = le.inverse_transform([pred_idx])[0]
        st.success(f"Predicted AQI Class: **{pred_label}**")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(inp_scaled)[0]
            prob_df = pd.DataFrame({"Class": le.classes_, "Probability": np.round(probs, 3)})
            st.dataframe(prob_df, use_container_width=True, hide_index=True)