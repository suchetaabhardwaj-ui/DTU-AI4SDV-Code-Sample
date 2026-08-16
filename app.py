import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("hepatitis_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Hepatitis Patient Survival Prediction App")
st.write("Enter patient details below to predict whether the patient will live or die.")

# Input fields
age = st.number_input("Age", 1, 120, 45)
sex = st.selectbox("Sex", ["Male", "Female"])
sex_val = 1 if sex == "Male" else 0

st.subheader("Medical Indicators (1 = Yes, 0 = No)")
steroid = st.selectbox("Steroid", [0,1])
antivirals = st.selectbox("Antivirals", [0,1])
fatigue = st.selectbox("Fatigue", [0,1])
malaise = st.selectbox("Malaise", [0,1])
anorexia = st.selectbox("Anorexia", [0,1])
liver_big = st.selectbox("Liver Big", [0,1])
liver_firm = st.selectbox("Liver Firm", [0,1])
spleen = st.selectbox("Spleen Palpable", [0,1])
spiders = st.selectbox("Spiders", [0,1])
ascites = st.selectbox("Ascites", [0,1])
varices = st.selectbox("Varices", [0,1])

st.subheader("Lab Values")
bilirubin = st.number_input("Bilirubin", 0.0, 50.0, 1.2)
alk_phosphate = st.number_input("Alk Phosphate", 0.0, 400.0, 85.0)
sgot = st.number_input("SGOT", 0.0, 1000.0, 50.0)
albumin = st.number_input("Albumin", 0.0, 10.0, 4.0)
protime = st.number_input("Protime", 0.0, 200.0, 80.0)
histology = st.selectbox("Histology", [0,1])

# Prediction
if st.button("Predict Survival"):
    new_patient = [[
        age, sex_val, steroid, antivirals, fatigue, malaise, anorexia,
        liver_big, liver_firm, spleen, spiders, ascites, varices,
        bilirubin, alk_phosphate, sgot, albumin, protime, histology
    ]]

    scaled = scaler.transform(new_patient)
    pred = model.predict(scaled)[0]

    if pred == 1:
        st.success("Prediction: Patient Will LIVE 😊")
    else:
        st.error("Prediction: Patient May DIE ⚠️")