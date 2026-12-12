"""Automated tests for preprocessing, feature engineering, model inference, and risk segmentation."""

import pandas as pd

from src.config import BEST_MODEL_PATH, CLEANED_DATA_PATH, FEATURE_ENGINEERED_DATA_PATH
from src.predict import classify_risk, predict_batch, predict_single_customer
from src.preprocessing import clean_raw_data, engineer_features


def test_processed_datasets_exist_and_are_clean():
    assert CLEANED_DATA_PATH.exists(), "Cleaned dataset CSV should exist."
    assert FEATURE_ENGINEERED_DATA_PATH.exists(), "Feature-engineered dataset CSV should exist."
    df = pd.read_csv(CLEANED_DATA_PATH)
    assert len(df) == 7043
    assert df.isna().sum().sum() == 0
    assert "ChurnFlag" in df.columns


def test_cleaning_handles_blank_total_charges_for_zero_tenure():
    sample = pd.DataFrame(
        [
            {
                "customerID": "0001-TEST",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 50.0,
                "TotalCharges": "   ",
                "Churn": "No",
            }
        ]
    )
    cleaned = clean_raw_data(sample)
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert cleaned.loc[0, "SeniorCitizen"] == "No"
    fe = engineer_features(cleaned)
    assert fe.loc[0, "tenure_group"] == "0-12m"
    assert fe.loc[0, "has_auto_payment"] == 1
    assert fe.loc[0, "num_addon_services"] == 2


def test_risk_classification_boundaries():
    assert classify_risk(0.10) == "Low"
    assert classify_risk(0.3499) == "Low"
    assert classify_risk(0.35) == "Medium"
    assert classify_risk(0.6499) == "Medium"
    assert classify_risk(0.65) == "High"
    assert classify_risk(0.95) == "High"


def test_single_customer_prediction():
    assert BEST_MODEL_PATH.exists(), "Trained model artifact should exist."
    high_risk_profile = {
        "customerID": "9999-HIGH",
        "gender": "Male",
        "SeniorCitizen": "Yes",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 98.5,
        "TotalCharges": 197.0,
    }
    res = predict_single_customer(high_risk_profile)
    assert 0.0 <= res["churn_probability"] <= 1.0
    assert res["risk_category"] in {"Low", "Medium", "High"}
    assert res["churn_prediction"] in {"Yes", "No"}
    assert len(res["recommendations"]) >= 1


def test_batch_prediction_shape():
    df = pd.read_csv(CLEANED_DATA_PATH).head(25)
    scored = predict_batch(df)
    assert len(scored) == 25
    assert {"churn_probability", "predicted_churn", "risk_category"}.issubset(scored.columns)
