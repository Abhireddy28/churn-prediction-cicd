import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_VERSION = "1.0.0"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "best_model.joblib"))
label_encoders = joblib.load(os.path.join(BASE_DIR, "label_encoders.joblib"))
feature_columns = joblib.load(os.path.join(BASE_DIR, "feature_columns.joblib"))

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a telecommunications customer will churn or not",
    version=MODEL_VERSION,
)


class CustomerData(BaseModel):
    tenure_months: float
    monthly_charges_inr: float
    total_charges_inr: float
    contract_type: str
    internet_service: str
    phone_service: str
    tech_support: str
    streaming_service: str
    payment_method: str
    support_calls_last_90_days: int
    late_payments_last_6_months: int


def build_features(input_dict: dict) -> pd.DataFrame:
    """Compute engineered features and encode categorical fields for inference."""
    tenure = input_dict["tenure_months"]
    if tenure <= 12:
        tenure_cat = "0-12 months"
    elif tenure <= 24:
        tenure_cat = "13-24 months"
    elif tenure <= 48:
        tenure_cat = "25-48 months"
    else:
        tenure_cat = "49+ months"

    avg_monthly_spending = input_dict["total_charges_inr"] / (tenure + 1)
    has_tech_support = 1 if input_dict["tech_support"] == "Yes" else 0
    has_streaming = 1 if input_dict["streaming_service"] == "Yes" else 0
    total_services = has_tech_support + has_streaming
    high_support_calls = 1 if input_dict["support_calls_last_90_days"] >= 3 else 0
    late_payment_risk = 1 if input_dict["late_payments_last_6_months"] >= 2 else 0

    input_df = pd.DataFrame(
        [
            {
                "tenure_months": input_dict["tenure_months"],
                "monthly_charges_inr": input_dict["monthly_charges_inr"],
                "total_charges_inr": input_dict["total_charges_inr"],
                "contract_type": input_dict["contract_type"],
                "internet_service": input_dict["internet_service"],
                "phone_service": input_dict["phone_service"],
                "tech_support": input_dict["tech_support"],
                "streaming_service": input_dict["streaming_service"],
                "payment_method": input_dict["payment_method"],
                "support_calls_last_90_days": input_dict["support_calls_last_90_days"],
                "late_payments_last_6_months": input_dict["late_payments_last_6_months"],
                "avg_monthly_spending": avg_monthly_spending,
                "total_services": total_services,
                "high_support_calls": high_support_calls,
                "late_payment_risk": late_payment_risk,
                "tenure_category": tenure_cat,
            }
        ]
    )

    cat_cols = [
        "contract_type",
        "internet_service",
        "phone_service",
        "tech_support",
        "streaming_service",
        "payment_method",
        "tenure_category",
    ]
    for col in cat_cols:
        if col in label_encoders:
            le = label_encoders[col]
            input_df[col] = input_df[col].apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            input_df[col] = le.transform(input_df[col])

    return input_df[feature_columns]


@app.get("/health")
def health_check():
    """Return service health and active model version."""
    return {
        "status": "healthy",
        "version": MODEL_VERSION,
        "message": "Customer Churn Prediction API is running",
    }


@app.post("/predict")
def predict_churn(data: CustomerData):
    """Predict churn label and probability for a single customer record."""
    try:
        input_df = build_features(data.model_dump())
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        return {
            "prediction": "Churn" if prediction == 1 else "Not Churn",
            "churn_probability": round(float(probability), 4),
            "confidence": round(float(max(probability, 1 - probability)), 4),
            "model_version": MODEL_VERSION,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
