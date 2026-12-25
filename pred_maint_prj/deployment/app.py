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

engine_rpm = st.number_input("Engine rpm", 773, 883, 797)
lub_oil_pres = st.number_input("Lub oil pressure", 3.196, 2.403, 3.369)
fule_pres = st.number_input("Fuel pressure", 7.746, 7.643, 6.057)
coolant_pres = st.number_input("Coolant pressure", 4.534, 1.195, 1.722)
lub_oil_temp = st.number_input("lub oil temp", 75.854, 76.752, 74.296)
coolant_temp = st.number_input("Coolant temp", 86.374, 78.963, 75.222)

input_data = pd.DataFrame([{
    "Enginerpm": engine_rpm,
    "LubOilPressure": lub_oil_pres,
    "FuelPressure": fule_pres,
    "CoolantPressure": coolant_pres,
    "LubOilTemperature": lub_oil_temp,
    "CoolantTemperature": coolant_temp
}])

if st.button("Predict Engine Condition"):
    prediction = model.predict(input_data)[0]
    result = "Operating normally" if prediction == 1 else "Requires maintenance"
    st.subheader("Prediction Result:")
    if prediction == 1:
        st.success(f"The model predicts: **{result}**")
    else:
        st.warning(f"The model predicts: **{result}**")
