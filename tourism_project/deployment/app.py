"""Streamlit app - Wellness Tourism Package purchase prediction.

Loads the model committed to this folder by the GitHub Actions pipeline, collects the
customer details into a one-row DataFrame and shows the predicted purchase likelihood.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

st.set_page_config(page_title="Wellness Package Predictor", page_icon="🧳")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🧳 Wellness Tourism Package Predictor")
st.write("Enter the customer's details to estimate how likely they are to purchase "
         "the Wellness Tourism Package.")

if not MODEL_PATH.exists():
    st.error("model.joblib not found. Run the GitHub Actions pipeline so it can commit "
             "the trained model to this folder.")
    st.stop()

model = load_model()

# ------------------------------------------------------------------ inputs
st.subheader("Customer details")
c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 100, 35)
    type_of_contact = st.selectbox("Type of contact", ["Self Inquiry", "Company Invited"])
    city_tier = st.selectbox("City tier (1 = most developed)", [1, 2, 3])
    occupation = st.selectbox("Occupation",
                              ["Salaried", "Small Business", "Large Business", "Freelancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
    designation = st.selectbox("Designation",
                               ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly income", 1000, 200000, 20000, step=500)
    passport = st.selectbox("Holds a valid passport?", ["Yes", "No"])
with c2:
    num_persons = st.number_input("Number of persons visiting", 1, 10, 3)
    num_children = st.number_input("Children visiting (under 5)", 0, 5, 0)
    preferred_star = st.selectbox("Preferred property star rating", [3, 4, 5])
    num_trips = st.number_input("Average trips per year", 0, 30, 3)
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])

st.subheader("Interaction details")
c3, c4 = st.columns(2)
with c3:
    product_pitched = st.selectbox("Product pitched",
                                   ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration_of_pitch = st.number_input("Duration of pitch (minutes)", 1, 150, 15)
with c4:
    num_followups = st.number_input("Number of follow-ups", 0, 10, 4)
    pitch_satisfaction = st.slider("Pitch satisfaction score", 1, 5, 3)

# Column names/order must match the training data (Xtrain.csv)
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_persons,
    "NumberOfFollowups": num_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_satisfaction,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

with st.expander("Input sent to the model"):
    st.dataframe(input_df)

if st.button("Predict", type="primary"):
    probability = model.predict_proba(input_df)[0, 1]
    prediction = int(model.predict(input_df)[0])
    st.metric("Purchase probability", f"{probability:.1%}")
    if prediction == 1:
        st.success("Likely to purchase the Wellness Tourism Package - worth prioritising.")
    else:
        st.warning("Unlikely to purchase the Wellness Tourism Package.")
