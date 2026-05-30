from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

model = joblib.load("credit_risk_model.pkl")
model_columns = joblib.load("model_columns.pkl")

app = FastAPI()

class Applicant(BaseModel):
    person_age: int
    person_income: float
    person_emp_length: float
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: int
    person_home_ownership: str
    loan_intent: str
    loan_grade: str
    cb_person_default_on_file: str

@app.get("/")
def home():
    return {"message": "Credit Risk Assessment API"}

@app.post("/predict")
def predict(data: Applicant):
    input_dict = {
        "person_age": data.person_age,
        "person_income": data.person_income,
        "person_emp_length": data.person_emp_length,
        "loan_amnt": data.loan_amnt,
        "loan_int_rate": data.loan_int_rate,
        "loan_percent_income": data.loan_percent_income,
        "cb_person_cred_hist_length": data.cb_person_cred_hist_length,
    }

    input_df = pd.DataFrame([input_dict])

    categorical_data = {
        "person_home_ownership": data.person_home_ownership,
        "loan_intent": data.loan_intent,
        "loan_grade": data.loan_grade,
        "cb_person_default_on_file": data.cb_person_default_on_file,
    }

    for col, value in categorical_data.items():
        dummy_col = f"{col}_{value}"
        input_df[dummy_col] = 1

    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    risk_level = "High Risk" if prediction == 1 else "Low Risk"

    return {
        "risk_level": risk_level,
        "default_probability": round(float(probability), 4)
    }