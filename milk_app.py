import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("rf_milk_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Milk Adulteration Detection")
st.write("Enter milk sample details below to check if it is Pure or Adulterated:")

# Input fields
pH = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.7)
density = st.number_input("Density (g/cm³)", min_value=0.0, max_value=2.0, value=1.029)
fat = st.number_input("Fat %", min_value=0.0, max_value=10.0, value=3.5)
snf = st.number_input("SNF", min_value=0.0, max_value=15.0, value=8.4)
conductivity = st.number_input("Conductivity", min_value=0.0, max_value=10.0, value=3.1)
urea = st.number_input("Urea", min_value=0.0, max_value=5.0, value=0.28)
water = st.number_input("Water Content %", min_value=0.0, max_value=50.0, value=0.0)

if st.button("Check Milk"):
    # Prepare input
    user_input = np.array([[pH, density, fat, snf, conductivity, urea, water]])
    user_input_scaled = scaler.transform(user_input)
    prediction = model.predict(user_input_scaled)[0]

    if prediction == 0:
        st.success("✅ Milk is Pure")
    else:
        st.error("⚠ Milk is Adulterated")

