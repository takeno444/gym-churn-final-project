import streamlit as st
import pandas as pd
import joblib

# -------------------------------------------------------
# Load trained Random Forest pipeline (rf_clf from Colab)
# -------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("best_model.pkl")
    return model

model = load_model()

st.title("🏋️‍♀️ Gym Member Churn Predictor")
st.write(
    """
This app uses a machine learning model (Random Forest) to predict whether a gym member
is at risk of **churning** (canceling their membership).

The inputs roughly match the features used during training.
"""
)

st.subheader("Enter Member Information")

# -------------------------
# Main predictive features
# -------------------------
age = st.number_input("Age", min_value=16, max_value=90, value=30)

visits_per_month = st.slider(
    "Visits Per Month (current average)",
    min_value=0, max_value=30, value=8
)

days_since_last_visit = st.slider(
    "Days Since Last Visit",
    min_value=0, max_value=365, value=7
)

avg_workout_duration = st.number_input(
    "Average Workout Duration (minutes)",
    min_value=10, max_value=240, value=60
)

# -------------------------
# Additional numeric fields
# (used in training – we keep them simple)
# -------------------------
avg_calories_burned = st.number_input(
    "Average Calories Burned Per Workout",
    min_value=50, max_value=2000, value=400
)

total_weight_lifted = st.number_input(
    "Total Weight Lifted Per Month (kg)",
    min_value=0, max_value=50000, value=3000
)

# -------------------------
# Categorical features
# -------------------------
gender = st.selectbox("Gender", ["Male", "Female", "Other"])

membership_type = st.selectbox(
    "Membership Type",
    ["Monthly", "Quarterly", "Annual"]
)

favorite_exercise = st.selectbox(
    "Favorite Exercise",
    ["Treadmill", "Squats", "Deadlift", "Pull-ups", "Bench Press", "Cycling"]
)

# -------------------------
# Build input row (must match training column names)
# -------------------------
input_dict = {
    "Age": [age],
    "Avg_Workout_Duration_Min": [avg_workout_duration],
    "Avg_Calories_Burned": [avg_calories_burned],
    "Total_Weight_Lifted_kg": [total_weight_lifted],
    "Visits_Per_Month": [visits_per_month],
    "Days_Since_Last_Visit": [days_since_last_visit],
    "Gender": [gender],
    "Membership_Type": [membership_type],
    "Favorite_Exercise": [favorite_exercise],
}

input_df = pd.DataFrame(input_dict)

st.write("### Model Input Preview")
st.dataframe(input_df)

# -------------------------
# Prediction
# -------------------------
if st.button("Predict Churn Risk"):
    proba = model.predict_proba(input_df)[0, 1]  # probability of churn = 1
    pred = model.predict(input_df)[0]

    st.write("---")
    st.subheader("Prediction Result")

    st.write(f"Estimated **churn probability**: **{proba:.2f}**")

    if proba >= 0.7:
        st.error("🔴 High Risk: This member is very likely to churn. Consider strong retention actions.")
    elif proba >= 0.5:
        st.warning("🟠 Medium Risk: This member shows some churn risk. Consider outreach or incentives.")
    else:
        st.success("🟢 Low Risk: This member is unlikely to churn in the near term.")

    st.caption(
        "Note: This prediction is based on historical patterns in the training data and should support, not replace, human judgment."
    )
