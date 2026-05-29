
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


model = joblib.load("model/random_forest_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")


app_loan = FastAPI(
    title="Random Forest Prediction API v.1",
    description="FastAPI app serving a trained Random Forest model.",
    version="1.2.0"
)


class UserInput(BaseModel):
    age: float = Field(..., example=35)
    income: float = Field(..., example=75000)
    credit_score: float = Field(..., example=700)
    loan_amount: float = Field(..., example=25000)
    employment_years: float = Field(..., example=5)
    debt_ratio: float = Field(..., example=0.35)


@app_loan.get("/")
def home():
    return {
        "message": "Random Forest ML API is running.",
        "docs": "Go to /docs to test the API.",
        "prediction_endpoint": "/predict"
    }


@app_loan.post("/predict")
def predict(input_data: UserInput):

    data_dict = input_data.model_dump()

    input_df = pd.DataFrame([data_dict])
    input_df = input_df[feature_names]

    prediction = model.predict(input_df)[0]
    prediction_prob = model.predict_proba(input_df)[0]

    return {
        "prediction": int(prediction),
        "prob_class_0": float(prediction_prob[0]),
        "prob_class_1": float(prediction_prob[1])
    }
