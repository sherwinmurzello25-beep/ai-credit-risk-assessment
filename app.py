import streamlit as st
import requests
import pandas as pd
import altair as alt

st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="💳",
    layout="centered"
)

st.title("💳 AI-Powered Credit Risk Assessment")
st.write("Assess applicant default risk using a machine learning model.")

st.sidebar.header("About")
st.sidebar.write(
    """
    This app predicts loan default risk using applicant financial,
    employment, credit, and loan profile information.
    """
)

st.sidebar.subheader("Model")
st.sidebar.write("Random Forest Classifier")
st.sidebar.write("Target: Loan Default Risk")

st.markdown("---")

st.subheader("Applicant Information")

person_age = st.slider("Applicant Age", 18, 80, 28)
person_income = st.number_input("Annual Income ($)", min_value=0.0, value=65000.0)
person_emp_length = st.slider("Employment Length (Years)", 0, 40, 5)

st.subheader("Loan Information")

loan_amnt = st.number_input("Loan Amount ($)", min_value=0.0, value=12000.0)
loan_int_rate = st.number_input("Interest Rate (%)", min_value=0.0, value=11.5)

loan_percent_income = loan_amnt / person_income if person_income > 0 else 0

loan_intent = st.selectbox(
    "Loan Intent",
    ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]
)

loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])

st.subheader("Credit Profile")

cb_person_cred_hist_length = st.slider("Credit History Length", 0, 30, 4)

person_home_ownership = st.selectbox(
    "Home Ownership",
    ["RENT", "OWN", "MORTGAGE", "OTHER"]
)

cb_person_default_on_file = st.selectbox(
    "Previous Default on File",
    ["N", "Y"]
)

st.info(f"Loan-to-Income Ratio: {loan_percent_income:.2f}")

if st.button("Predict Credit Risk"):
    applicant_data = {
        "person_age": person_age,
        "person_income": person_income,
        "person_emp_length": person_emp_length,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
        "person_home_ownership": person_home_ownership,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "cb_person_default_on_file": cb_person_default_on_file
    }

    response = requests.post("http://127.0.0.1:8000/predict", json=applicant_data)

    if response.status_code == 200:
        result = response.json()

        risk_level = result["risk_level"]
        default_probability = result["default_probability"]
        approval_probability = 1 - default_probability

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)
        col1.metric("Default Probability", f"{default_probability * 100:.2f}%")
        col2.metric("Approval Confidence", f"{approval_probability * 100:.2f}%")

        st.write("Risk Score")
        st.progress(float(default_probability))

        chart_data = pd.DataFrame({
            "Outcome": ["Default Risk", "Approval Confidence"],
            "Probability": [default_probability, approval_probability]
        })

        bar_chart = alt.Chart(chart_data).mark_bar().encode(
            x="Outcome",
            y=alt.Y("Probability", scale=alt.Scale(domain=[0, 1])),
            tooltip=["Outcome", "Probability"]
        )

        st.altair_chart(bar_chart, use_container_width=True)

        st.subheader("Risk Breakdown")

        pie_data = pd.DataFrame({
            "Category": ["Default Risk", "Approval Confidence"],
            "Value": [default_probability, approval_probability]
        })

        pie_chart = alt.Chart(pie_data).mark_arc().encode(
            theta="Value",
            color="Category",
            tooltip=["Category", "Value"]
        )

        st.altair_chart(pie_chart, use_container_width=True)

        if risk_level == "High Risk":
            st.error("⚠️ High Risk Applicant")
            st.write("Recommendation: Manual review required before loan approval.")
        else:
            st.success("✅ Low Risk Applicant")
            st.write("Recommendation: Applicant appears suitable for approval.")

    else:
        st.error("Something went wrong. Make sure FastAPI is running.")