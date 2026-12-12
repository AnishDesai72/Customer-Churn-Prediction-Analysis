"""Customer churn prediction, risk segmentation, and retention recommendation module."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List
import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH, RISK_HIGH_THRESHOLD, RISK_LOW_THRESHOLD
from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    clean_raw_data,
    engineer_features,
)


@lru_cache(maxsize=2)
def load_model(model_path: Path = BEST_MODEL_PATH):
    """Load and cache the trained scikit-learn/XGBoost churn pipeline.

    If loading the serialized artifact fails (e.g. Python/scikit-learn version
    mismatch on Streamlit Cloud), retrain and save the model automatically.
    """
    if model_path.exists():
        try:
            return joblib.load(model_path)
        except Exception:
            pass

    from src.train_models import train_and_evaluate

    train_and_evaluate()
    return joblib.load(model_path)


def classify_risk(probability: float) -> str:
    """Segment churn probability into Low, Medium, or High risk categories."""
    if probability < RISK_LOW_THRESHOLD:
        return "Low"
    if probability < RISK_HIGH_THRESHOLD:
        return "Medium"
    return "High"


def prepare_customer_features(customer_data: Dict[str, Any]) -> pd.DataFrame:
    """Convert a single customer dict into a feature-engineered DataFrame ready for inference."""
    row = dict(customer_data)
    if "TotalCharges" not in row or row["TotalCharges"] is None:
        row["TotalCharges"] = float(row.get("tenure", 0)) * float(row.get("MonthlyCharges", 0.0))

    df = pd.DataFrame([row])
    cleaned = clean_raw_data(df)
    fe_df = engineer_features(cleaned)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return fe_df[feature_cols]


def generate_retention_recommendations(
    customer_data: Dict[str, Any],
    probability: float,
    risk_category: str,
) -> List[str]:
    """Generate actionable business retention recommendations tailored to customer attributes."""
    recommendations: List[str] = []

    if customer_data.get("Contract") == "Month-to-month":
        recommendations.append(
            "Offer a 12-month or 24-month contract upgrade with a loyalty discount (e.g., 10-15% off) to lock in retention."
        )

    if customer_data.get("PaymentMethod") == "Electronic check":
        recommendations.append(
            "Incentivize switching from Electronic Check to automatic bank transfer or credit card billing with a one-time bill credit."
        )

    if customer_data.get("InternetService") == "Fiber optic":
        if customer_data.get("TechSupport") == "No" or customer_data.get("OnlineSecurity") == "No":
            recommendations.append(
                "Bundle complimentary 3-month Online Security & Tech Support to increase service stickiness for this Fiber Optic subscriber."
            )

    tenure = int(customer_data.get("tenure", 0))
    if tenure <= 12:
        recommendations.append(
            "Enroll customer in early-lifecycle onboarding outreach (first 12 months show the highest churn propensity)."
        )

    monthly_charges = float(customer_data.get("MonthlyCharges", 0.0))
    if monthly_charges >= 75.0 and risk_category in {"Medium", "High"}:
        recommendations.append(
            "Conduct a proactive plan right-sizing review to ensure perceived value matches high monthly spend."
        )

    if not recommendations:
        if risk_category == "Low":
            recommendations.append(
                "Customer shows low churn risk; maintain standard engagement and consider cross-selling value-added services."
            )
        else:
            recommendations.append(
                f"Schedule a proactive retention check-in (predicted churn probability: {probability:.1%})."
            )

    return recommendations


def predict_single_customer(
    customer_data: Dict[str, Any],
    model_path: Path = BEST_MODEL_PATH,
) -> Dict[str, Any]:
    """Predict churn probability, risk category, and retention actions for one customer."""
    pipeline = load_model(model_path)
    features_df = prepare_customer_features(customer_data)

    churn_prob = float(pipeline.predict_proba(features_df)[0, 1])
    churn_pred = int(churn_prob >= 0.5)
    risk_category = classify_risk(churn_prob)
    recommendations = generate_retention_recommendations(
        customer_data, churn_prob, risk_category
    )

    return {
        "churn_probability": churn_prob,
        "churn_prediction": "Yes" if churn_pred == 1 else "No",
        "risk_category": risk_category,
        "recommendations": recommendations,
    }


def predict_batch(df: pd.DataFrame, model_path: Path = BEST_MODEL_PATH) -> pd.DataFrame:
    """Generate churn probabilities and risk categories for a batch of customers."""
    pipeline = load_model(model_path)
    cleaned = clean_raw_data(df)
    fe_df = engineer_features(cleaned)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    probs = pipeline.predict_proba(fe_df[feature_cols])[:, 1]

    result = cleaned.copy()
    result["churn_probability"] = probs.round(4)
    result["predicted_churn"] = (probs >= 0.5).astype(int)
    result["risk_category"] = [classify_risk(float(p)) for p in probs]
    return result
