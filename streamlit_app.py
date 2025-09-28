# streamlit_app.py
"""
Run: streamlit run streamlit_app.py
This app loads the saved preprocessor and model and provides a small form to predict churn probability for a single customer.
"""

import streamlit as st
import pandas as pd
import joblib
import numpy as np

MODEL_DIR = "models"
preprocessor = joblib.load(f"{MODEL_DIR}/preprocessor.joblib")
# load the model file we saved (adjust filename if different)
import os
model_files = [f for f in os.listdir(MODEL_DIR) if f.endswith("_model.joblib")]
if not model_files:
    st.error("Model file not found in models/ - run churn_pipeline.py first")
else:
    model = joblib.load(os.path.join(MODEL_DIR, model_files[0]))

st.title("Churn Prediction Demo")

st.write("Fill the customer fields and click Predict.")

# NOTE: You must adapt these fields to your dataset's features.
# Here we create a small demo with commonly used fields for telco:
tenure = st.number_input("Tenure (months)", min_value=0, max_value=200, value=12)
MonthlyCharges = st.number_input("MonthlyCharges", min_value=0.0, max_value=1000.0, value=70.0)
TotalCharges = st.number_input("TotalCharges", min_value=0.0, max_value=100000.0, value=840.0)
gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("SeniorCitizen", [0,1])
Partner = st.selectbox("Partner", ["Yes","No"])
Dependents = st.selectbox("Dependents", ["Yes","No"])
PhoneService = st.selectbox("PhoneService", ["Yes","No"])
MultipleLines = st.selectbox("MultipleLines", ["Yes","No","No phone service"])
InternetService = st.selectbox("InternetService", ["DSL","Fiber optic","No"])
Contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
PaymentMethod = st.selectbox("PaymentMethod", ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])

# Build dataframe matching the same columns as training data
input_dict = {
    "tenure": [tenure],
    "MonthlyCharges": [MonthlyCharges],
    "TotalCharges": [TotalCharges],
    "gender": [gender],
    "SeniorCitizen": [SeniorCitizen],
    "Partner": [Partner],
    "Dependents": [Dependents],
    "PhoneService": [PhoneService],
    "MultipleLines": [MultipleLines],
    "InternetService": [InternetService],
    "Contract": [Contract],
    "PaymentMethod": [PaymentMethod],
    # add any other columns your model expects with reasonable defaults
}

input_df = pd.DataFrame(input_dict)

if st.button("Predict churn probability"):
    try:
        Xp = preprocessor.transform(input_df)
        prob = model.predict_proba(Xp)[:,1][0]
        st.success(f"Predicted churn probability: {prob:.3f}")
        if prob > 0.5:
            st.warning("High churn risk — recommend immediate retention action")
        else:
            st.info("Low churn risk")
    except Exception as e:
        st.error("Error preprocessing/predicting: " + str(e))
