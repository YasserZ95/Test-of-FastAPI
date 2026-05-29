# Test-of-FastAPI

This project is a simple machine learning API built with **FastAPI**.
It serves a trained **Random Forest** model and returns predictions through a REST API endpoint.

The goal of this project is to practice a basic production machine learning workflow:

```text
Train model → Save model → Load model in FastAPI → Create prediction endpoint → Deploy API
```

## Project Structure

```text
Test-of-FastAPI/
│
├── app_loan.py
├── requirements.txt
├── README.md
└── model/
    ├── random_forest_model.pkl
    └── feature_names.pkl
```

## Model

The API uses a saved Random Forest model stored in:

```text
model/random_forest_model.pkl
```

The feature names are stored in:

```text
model/feature_names.pkl
```

The model expects the following input features:

```text
age
income
credit_score
loan_amount
employment_years
debt_ratio
```

## API Endpoints

### Home Endpoint

```http
GET /
```

Returns a simple message confirming that the API is running.

Example response:

```json
{
  "message": "Random Forest ML API is running.",
  "docs": "Go to /docs to test the API.",
  "prediction_endpoint": "/predict"
}
```

### Prediction Endpoint

```http
POST /predict
```

Example input:

```json
{
  "age": 35,
  "income": 75000,
  "credit_score": 700,
  "loan_amount": 25000,
  "employment_years": 5,
  "debt_ratio": 0.35
}
```

Example output:

```json
{
  "prediction": 0,
  "prob_class_0": 0.73,
  "prob_class_1": 0.27
}
```

## Run Locally

First, install the required packages:

```bash
pip install -r requirements.txt
```

Then run the FastAPI app:

```bash
uvicorn app_loan:app_loan --host 0.0.0.0 --port 8000
```

Open the API documentation in your browser:

```text
http://127.0.0.1:8000/docs
```

## Test with Python

You can test the prediction endpoint using Python:

```python
import requests

url = "http://127.0.0.1:8000/predict"

sample_user = {
    "age": 35,
    "income": 75000,
    "credit_score": 700,
    "loan_amount": 25000,
    "employment_years": 5,
    "debt_ratio": 0.35
}

response = requests.post(url, json=sample_user)

print(response.status_code)
print(response.json())
```

## Deployment on Render

This project can be deployed as a web service on Render.

Use the following commands:

### Build Command

```bash
pip install -r requirements.txt
```

### Start Command

```bash
uvicorn app_loan:app_loan --host 0.0.0.0 --port $PORT
```

After deployment, Render will provide a public URL. The API documentation will be available at:

```text
https://your-render-url.onrender.com/docs
```

## Purpose

This project is a small demonstration of how to serve a machine learning model using FastAPI. It is intended for learning and portfolio-building purposes, not for production use.
