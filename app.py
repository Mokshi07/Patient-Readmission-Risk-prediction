import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the trained model
model = joblib.load('best_model.pkl')

# Load the encoder if used
# label_encoder_diag = joblib.load('label_encoder_diag.pkl')  # Uncomment if you saved encoders

# Streamlit app title
st.title("🏥 Hospital Readmission Predictor")
st.subheader("Enter patient details to estimate the probability of readmission.")

# User inputs
age = st.selectbox("Age", ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)', '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)'])
time_in_hospital = st.number_input("Time in hospital", min_value=1, max_value=100)
num_lab_procedures = st.number_input("Num lab procedures", min_value=0)
num_procedures = st.number_input("Num procedures", min_value=0)
num_medications = st.number_input("Num medications", min_value=0)
number_outpatient = st.number_input("Number outpatient visits", min_value=0)
number_emergency = st.number_input("Number emergency visits", min_value=0)
number_inpatient = st.number_input("Number inpatient visits", min_value=0)
number_diagnoses = st.number_input("Number of diagnoses", min_value=0, max_value=20)
diag_1 = st.selectbox("Primary Diagnosis (diag_1)", ['Diabetes', 'Circulatory', 'Respiratory', 'Digestive', 'Injury', 'Musculoskeletal', 'Genitourinary', 'Neoplasms'])
diag_2 = st.selectbox("Secondary Diagnosis (diag_2)", ['Diabetes', 'Circulatory', 'Respiratory', 'Digestive', 'Injury', 'Musculoskeletal', 'Genitourinary', 'Neoplasms'])
diag_3 = st.selectbox("Tertiary Diagnosis (diag_3)", ['Diabetes', 'Circulatory', 'Respiratory', 'Digestive', 'Injury', 'Musculoskeletal', 'Genitourinary', 'Neoplasms'])

# Dummy values for categorical variables used during training (adjust as per your training data!)
A1Ctest = 'No'
change = 'No'
diabetes_med = 'Yes'

# Submit button
if st.button("🔍 Predict Readmission"):
    # Create input DataFrame matching training columns
    input_dict = {
        'age': [age],
        'time_in_hospital': [time_in_hospital],
        'num_lab_procedures': [num_lab_procedures],
        'num_procedures': [num_procedures],
        'num_medications': [num_medications],
        'number_outpatient': [number_outpatient],
        'number_emergency': [number_emergency],
        'number_inpatient': [number_inpatient],
        'number_diagnoses': [number_diagnoses],
        'diag_1': [diag_1],
        'diag_2': [diag_2],
        'diag_3': [diag_3],
        'A1Ctest': [A1Ctest],
        'change': [change],
        'diabetesMed': [diabetes_med]
    }

    input_df = pd.DataFrame(input_dict)

    # Perform one-hot encoding (just like during training)
    input_encoded = pd.get_dummies(input_df)

    # Ensure input features match training features (fill missing columns with 0)
    model_features = model.feature_names_in_
    for col in model_features:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    input_encoded = input_encoded[model_features]

    # Predict
    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    # Show result
    st.success(f"✅ Predicted: {'Readmitted' if prediction == 1 else 'Not Readmitted'}")
    st.info(f"📈 Probability of readmission: {probability:.2%}")



