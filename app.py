import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

# -------------------------------------------------------
# Train Random Forest model from CSV (cached)
# -------------------------------------------------------
@st.cache_resource
def train_model():
    # Load data (CSV must be in the same repo)
    df = pd.read_csv("gym_members_dataset.csv")

    # ----- Data cleaning -----
    df = df.drop(columns=["Member_ID", "Name", "Address", "Phone_Number"])

    df["Join_Date"] = pd.to_datetime(df["Join_Date"])
    df["Last_Visit_Date"] = pd.to_datetime(df["Last_Visit_Date"])

    df["Days_Since_Last_Visit"] = (pd.Timestamp.today() - df["Last_Visit_Date"]).dt.days

    df = df.drop(columns=["Join_Date", "Last_Visit_Date"])

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # ----- Features / target -----
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    numeric_features = [
        "Age",
        "Avg_Workout_Duration_Min",
        "Avg_Calories_Burned",
        "Total_Weight_Lifted_kg",
        "Visits_Per_Month",
        "Days_Since_Last_Visit",
    ]

    categorical_features = ["Gender", "Membership_Type", "Favorite_Exercise"]

    # Numeric pipeline: impute, scale
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical pipeline: impute, one-hot
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    rf_clf = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=42,
            class_weight="balanced"
        )),
    ])

    # Train on full dataset (you already evaluated in Databricks)
    rf_clf.fit(X, y)

    return rf_clf

model = train_model()

# -------------------------------------------------------
# Streamlit UI
# -------------------------------------------------------
st.title("🏋️‍♀️ Gym Member Churn Predictor")

st.write(
    """
This app uses a Random Forest model trained on historical gym data
to estimate whether a member is at risk of **churning** (canceling their membership).
"""
)

st.subheader("Enter Member Information")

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

avg_calories_burned = st.number_input(
    "Average Calories Burned Per Workout",
    min_value=50, max_value=2000, value=400
)

total_weight_lifted = st.number_input(
    "Total Weight Lifted Per Month (kg)",
    min_value=0, max_value=50000, value=3000
)

gender = st.selectbox("Gender", ["Male", "Female", "Other"])

membership_type = st.selectbox(
    "Membership Type",
    ["Monthly", "Quarterly", "Annual"]
)

favorite_exercise = st.selectbox(
    "Favorite Exercise",
    ["Treadmill", "Squats", "Deadlift", "Pull-ups", "Bench Press", "Cycling"]
)

# Build input row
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

if st.button("Predict Churn Risk"):
    proba = model.predict_proba(input_df)[0, 1]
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
        "Note: This prediction is based on historical data patterns and should support, not replace, human judgment."
    )
