import streamlit as st
import pandas as pd
import joblib
import os
from tensorflow.keras.models import load_model

# -----------------------------
# Page Config (Simple)
# -----------------------------
st.set_page_config(page_title="Insurance Charge Predictor")

# -----------------------------
# Load Model & Scaler
# -----------------------------
@st.cache_resource
def load_artifacts():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model = load_model(os.path.join(BASE_DIR, "ann_insurance_model.h5"))
    scaler = joblib.load(os.path.join(BASE_DIR, "standard_scaler.pkl"))
    return model, scaler

model, sc = load_artifacts()

# -----------------------------
# Title
# -----------------------------
st.title("Insurance Charge Predictor")

# -----------------------------
# User Inputs (Vertical)
# -----------------------------
age = st.slider("Age", 18, 65, 30)
bmi = st.number_input("BMI", 15.0, 50.0, 25.0, step=0.1)
children = st.slider("Children", 0, 5, 1)

sex = st.selectbox("Gender", ["female", "male"])
smoker = st.selectbox("Smoker", ["no", "yes"])
region = st.selectbox("Region", 
                      ["southwest", "southeast", "northwest", "northeast"])

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess_input(age, bmi, children, sex, smoker, region):

    input_encoded = pd.DataFrame(0, index=[0], columns=[
        'age', 'bmi', 'children', 'sex_male', 'smoker_yes',
        'region_northwest', 'region_southeast', 'region_southwest'
    ])

    input_encoded['age'] = age
    input_encoded['bmi'] = bmi
    input_encoded['children'] = children

    if sex == 'male':
        input_encoded['sex_male'] = 1
    if smoker == 'yes':
        input_encoded['smoker_yes'] = 1

    if region == 'northwest':
        input_encoded['region_northwest'] = 1
    elif region == 'southeast':
        input_encoded['region_southeast'] = 1
    elif region == 'southwest':
        input_encoded['region_southwest'] = 1

    return sc.transform(input_encoded)

# -----------------------------
# Risk Calculator
# -----------------------------
def calculate_risk(age, bmi, smoker):
    score = 0
    if age > 50:
        score += 1
    if bmi > 30:
        score += 1
    if smoker == "yes":
        score += 2
    return score

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Insurance Charge"):

    scaled_input = preprocess_input(age, bmi, children, sex, smoker, region)
    prediction = model.predict(scaled_input)
    predicted_charge = float(prediction[0][0])

    risk_score = calculate_risk(age, bmi, smoker)

    st.write("Estimated Insurance Charge:", round(predicted_charge, 2))

    if risk_score <= 1:
        st.write("Risk Profile: Low")
    elif risk_score == 2:
        st.write("Risk Profile: Medium")
    else:
        st.write("Risk Profile: High")
