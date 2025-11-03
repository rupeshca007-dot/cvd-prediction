import streamlit as st
import pickle
import pandas as pd
import numpy as np
import warnings

# Suppress the scikit-learn version inconsistency warning in the console
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="Trying to unpickle estimator SVC from version"
)

# Set the title and layout of the app
st.set_page_config(page_title="Heart Disease Predictor", layout="wide")

# ------------------------------
# Load the Model
# ------------------------------
model = None
try:
    with open("LogisticR.pkl", 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("Error: Model file 'LogisticR.pkl' not found. Please ensure it is in the same directory.")
except Exception as e:
    st.error(
        f"Error loading model. Ensure you have installed 'scikit-learn' "
        f"(py -m pip install scikit-learn). Details: {e}"
    )

# ------------------------------
# Application Interface
# ------------------------------
st.title("❤ Heart Disease Prediction App")
st.markdown("Enter the patient's clinical data below to predict the outcome.")

# Create the input form
with st.form("prediction_form"):
    st.header("Patient Data")

    # Organize inputs into three columns
    col1, col2, col3 = st.columns(3)

    # Column 1 Inputs
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=50)
        sex = st.selectbox("Sex", options=["Male", "Female"])
        cp = st.selectbox(
            "Chest Pain Type",
            options=["ATA", "NAP", "ASY", "TA"],
            help="ATA: Atypical Angina, NAP: Non-Anginal Pain, ASY: Asymptomatic, TA: Typical Angina"
        )
        cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)

    # Column 2 Inputs
    with col2:
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=90, max_value=200, value=120)
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=["No", "Yes"])
        resting_ecg = st.selectbox(
            "Resting ECG",
            options=["Normal", "ST", "LVH"],
            help="Normal: Normal, ST: ST-T wave abnormality, LVH: Left ventricular hypertrophy"
        )
        max_hr = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)

    # Column 3 Inputs
    with col3:
        exercise_angina = st.selectbox("Exercise Induced Angina", options=["No", "Yes"])
        oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=6.2, value=1.0, step=0.1)
        st_slope = st.selectbox("ST Slope", options=["Up", "Flat", "Down"])

    # Submit button
    submitted = st.form_submit_button("Get Prediction")

# ------------------------------
# Prediction Logic
# ------------------------------
if submitted:
    # Manual encoding for categorical values
    cp_map = {"ATA": 1, "NAP": 2, "ASY": 3, "TA": 0}
    st_slope_map = {"Up": 0, "Flat": 1, "Down": 2}

    # Prepare data dictionary
    data = {
        "Age": age,
        "Sex": 1 if sex == "Male" else 0,
        "ChestPainType": cp_map.get(cp, 0),
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": 1 if fasting_bs == "Yes" else 0,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope_map.get(st_slope, 0),
        "RestingECG_Normal": 1 if resting_ecg == "Normal" else 0,
        "RestingECG_ST": 1 if resting_ecg == "ST" else 0,
        "ExerciseAngina_Y": 1 if exercise_angina == "Yes" else 0,
    }

    # Define final column order
    final_column_order = [
        "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol",
        "FastingBS", "MaxHR", "Oldpeak", "ST_Slope",
        "RestingECG_Normal", "RestingECG_ST", "ExerciseAngina_Y"
    ]

    # Create and reorder DataFrame
    input_df = pd.DataFrame(data, index=[0])
    try:
        input_df = input_df[final_column_order]
    except KeyError as e:
        st.error(
            f"FATAL COLUMN MISMATCH: Could not enforce the required column order. "
            f"Missing column: {e}. Check the exact names in the 'data' dictionary."
        )
        input_df = pd.DataFrame(data, index=[0])

    # Run prediction
    if model:
        try:
            prediction = model.predict(input_df)
            st.subheader("Prediction using Logistic Regression:")

            if prediction[0] == 1:
                st.error("⚠ *High Probability of Heart Disease*")
                st.balloons()
            else:
                st.success("✅ *Low Probability of Heart Disease*")

        except ValueError as ve:
            st.error(f"Prediction Error: Feature names mismatch. Details: {ve}")
            st.warning(
                "Feature mismatch indicates a problem with the model file. "
                "Retrain and re-save the model using a consistent Scikit-learn Pipeline."
            )
    else:
        st.warning("Cannot run prediction: Model is not loaded.")
