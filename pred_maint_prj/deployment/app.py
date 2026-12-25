import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "engine_predictive_maint.joblib")
model = joblib.load(model_path)

st.title("Engine Predictive Maintenance App")
st.write("""
This application predicts whether an engine requires maintenance or is operating normally based on the sensor data.
""")

# Streamlit number_input signature: label, min_value, max_value, value (default)
engine_rpm = st.number_input("Engine rpm", min_value=0, max_value=3000, value=797)
lub_oil_pres = st.number_input("Lub oil pressure", min_value=0.0, max_value=10.0, value=3.30)
fule_pres = st.number_input("Fuel pressure", min_value=0.0, max_value=25.0, value=6.65)
coolant_pres = st.number_input("Coolant pressure", min_value=0.0, max_value=10.0, value=2.33)
lub_oil_temp = st.number_input("lub oil temp", min_value=50.0, max_value=110.0, value=77.6)
coolant_temp = st.number_input("Coolant temp", min_value=50.0, max_value=210.0, value=78.4)

# Map columns to match the model training format
# Note: The model expects the exact column order and names as the training features:
# ['Engine rpm', 'Lub oil pressure', 'Fuel pressure', 'Coolant pressure', 'lub oil temp', 'Coolant temp']
input_data = pd.DataFrame([{
    "Engine rpm": engine_rpm,
    "Lub oil pressure": lub_oil_pres,
    "Fuel pressure": fule_pres,
    "Coolant pressure": coolant_pres,
    "lub oil temp": lub_oil_temp,
    "Coolant temp": coolant_temp
}])

if st.button("Predict Engine Condition"):
    # Get raw probabilities or class predictions
    proba = model.predict_proba(input_data)[:, 1][0]
    # Use the same custom 0.45 classification threshold defined during training
    prediction = 1 if proba >= 0.45 else 0
    
    # In the dataset Engine Condition: 1 = Faulty/Requires Maintenance, 0 = Healthy/Normal
    st.subheader("Prediction Result:")
    if prediction == 1:
        st.warning("The model predicts: **Requires maintenance** (Failure Risk detected)")
    else:
        st.success("The model predicts: **Operating normally** (Healthy state)")
