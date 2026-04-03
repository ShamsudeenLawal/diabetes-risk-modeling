# packages
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import os
from streamlit_option_menu import option_menu
from utils import preprocess

# page configuration
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🩺",
    layout="wide"
)

# model features
model_features = [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age'
]

BASE_DIR = os.path.dirname(__file__)

# load models
@st.cache_resource
def load_models():
    scaler = joblib.load(os.path.join(BASE_DIR, "models/scaler.joblib"))
    encoder = joblib.load(os.path.join(BASE_DIR, "models/encoder.joblib"))
    model = joblib.load(os.path.join(BASE_DIR, "models/logistic_regression_model.joblib"))
    return scaler, encoder, model

loaded_scaler, loaded_encoder, classifier = load_models()

# sidebar
with st.sidebar:

    st.image("https://cdn-icons-png.flaticon.com/512/3774/3774299.png", width=120)

    selected = option_menu(
        menu_title="Disease Prediction System",
        options=["Diabetes Prediction"],
        icons=["activity"],
        default_index=0,
    )

    st.info(
        "Upload patient data or manually enter medical measurements to predict diabetes risk."
    )

# main page
if selected == "Diabetes Prediction":

    st.title("🩺 Diabetes Prediction using Machine Learning")

    st.markdown(
        "Enter the patient's medical measurements or upload a dataset for batch prediction."
    )

    st.divider()

    # manual prediction section
    st.subheader("Manual Patient Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        Pregnancies = st.number_input("Pregnancies", 0, 20, 1)
        SkinThickness = st.number_input("Skin Thickness", 0, 100, 20)
        BMI = st.number_input("BMI", 0.0, 70.0, 25.0)

    with col2:
        Glucose = st.number_input("Glucose Level", 0, 200, 100)
        Insulin = st.number_input("Insulin Level", 0, 900, 80)
        DiabetesPedigreeFunction = st.number_input(
            "Diabetes Pedigree Function", 0.0, 3.0, 0.5
        )

    with col3:
        BloodPressure = st.number_input("Blood Pressure", 0, 150, 70)
        Age = st.number_input("Age", 1, 120, 30)

    if st.button("Predict Diabetes Risk", use_container_width=True):

        features = [[
            Pregnancies,
            Glucose,
            BloodPressure,
            SkinThickness,
            Insulin,
            BMI,
            DiabetesPedigreeFunction,
            Age
        ]]

        features = pd.DataFrame(features, columns=model_features)

        features = preprocess(
            features,
            scalar=loaded_scaler,
            encoder=loaded_encoder
        )

        prediction = classifier.predict(features)[0]
        probability = classifier.predict_proba(features)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ The patient is likely **Diabetic**")
        else:
            st.success("✅ The patient is **Not Diabetic**")

        st.progress(float(probability))
        st.write(f"**Diabetes Probability:** {probability:.2%}")

    st.divider()

    # batch prediction section
    st.subheader("Batch Prediction from CSV File")

    uploaded_file = st.file_uploader(
        "Upload CSV file containing patient data",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        st.write("Preview of Uploaded Data")
        st.dataframe(data.head())

        # check required columns
        if not all(col in data.columns for col in model_features):

            st.error(
                f"CSV must contain the following columns:\n{model_features}"
            )

        else:

            if st.button("Run Batch Prediction"):

                processed_data = preprocess(
                    data.copy(),
                    scalar=loaded_scaler,
                    encoder=loaded_encoder
                )

                predictions = classifier.predict(processed_data)
                probabilities = classifier.predict_proba(processed_data)[:, 1]

                data["Prediction"] = predictions
                data["Diabetes Probability"] = probabilities

                data["Prediction"] = data["Prediction"].map(
                    {1: "Diabetic", 0: "Not Diabetic"}
                )

                st.success("Batch predictions completed")

                st.dataframe(data)

                csv = data.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    csv,
                    "diabetes_predictions.csv",
                    "text/csv"
                )