import streamlit as st
import pickle
import pandas as pd

# -------------------------------
# Load Saved Model
# -------------------------------
with open("seed_logistic_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("seed_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# -------------------------------
# Streamlit Page
# -------------------------------
st.set_page_config(
    page_title="Seeds Classification",
    page_icon="🌾",
    layout="centered"
)

st.title("🌾 Seeds Classification using Logistic Regression")
st.write("Enter the seed measurements below to predict the wheat variety.")

# -------------------------------
# User Inputs
# -------------------------------

area = st.number_input("Area", min_value=0.0, format="%.3f")

perimeter = st.number_input("Perimeter", min_value=0.0, format="%.3f")

compactness = st.number_input("Compactness", min_value=0.0, format="%.5f")

kernel_length = st.number_input("Kernel Length", min_value=0.0, format="%.3f")

kernel_width = st.number_input("Kernel Width", min_value=0.0, format="%.3f")

asymmetry = st.number_input("Asymmetry Coefficient", min_value=0.0, format="%.3f")

groove_length = st.number_input("Kernel Groove Length", min_value=0.0, format="%.3f")

# -------------------------------
# Prediction
# -------------------------------

if st.button("Predict"):

    input_data = pd.DataFrame([[
        area,
        perimeter,
        compactness,
        kernel_length,
        kernel_width,
        asymmetry,
        groove_length
    ]],
    columns=[
        "Area",
        "Perimeter",
        "Compactness",
        "Kernel_Length",
        "Kernel_Width",
        "Asymmetry_Coefficient",
        "Kernel_Groove_Length"
    ])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        result = "🌾 Kama Wheat"
    elif prediction == 2:
        result = "🌾 Rosa Wheat"
    else:
        result = "🌾 Canadian Wheat"

    st.success(f"Predicted Wheat Variety : {result}")
