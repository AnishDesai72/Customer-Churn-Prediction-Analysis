"""Data cleaning, feature engineering, and scikit-learn preprocessing pipelines."""

from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CLEANED_DATA_PATH, FEATURE_ENGINEERED_DATA_PATH

ADDON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "charge_ratio",
    "num_addon_services",
    "has_auto_payment",
    "is_month_to_month",
    "has_family_ties",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco churn data: trim strings, deduplicate, fix TotalCharges, standardize types."""
    cleaned = df.copy()

    # Strip leading/trailing whitespace from object columns
    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Drop exact duplicates and duplicate customerIDs
    cleaned = cleaned.drop_duplicates()
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["customerID"], keep="first")

    # Convert TotalCharges to numeric (blank strings for tenure==0 become NaN)
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    zero_tenure_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
    cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    # Fill any remaining TotalCharges NaNs with tenure * MonthlyCharges
    remaining_na = cleaned["TotalCharges"].isna()
    if remaining_na.any():
        cleaned.loc[remaining_na, "TotalCharges"] = (
            cleaned.loc[remaining_na, "tenure"] * cleaned.loc[remaining_na, "MonthlyCharges"]
        )

    # Standardize SeniorCitizen to Yes/No for consistent categorical handling & readable EDA
    if pd.api.types.is_numeric_dtype(cleaned["SeniorCitizen"]):
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map({1: "Yes", 0: "No"}).fillna("No")

    # Ensure numeric types
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce").fillna(0).astype(int)
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce")

    if "Churn" in cleaned.columns:
        cleaned["Churn"] = cleaned["Churn"].map({"Yes": "Yes", "No": "No"}).fillna("No")
        cleaned["ChurnFlag"] = (cleaned["Churn"] == "Yes").astype(int)

    return cleaned.reset_index(drop=True)


def _assign_tenure_group(tenure: int) -> str:
    """Bucket tenure in months into business-meaningful lifecycle bands."""
    if tenure <= 12:
        return "0-12m"
    if tenure <= 24:
        return "13-24m"
    if tenure <= 48:
        return "25-48m"
    return "49-72m"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-level domain features without using target or cross-row statistics."""
    fe = df.copy()

    fe["tenure_group"] = fe["tenure"].apply(_assign_tenure_group)
    fe["avg_monthly_spend"] = np.where(
        fe["tenure"] > 0,
        fe["TotalCharges"] / fe["tenure"],
        fe["MonthlyCharges"],
    )
    fe["charge_ratio"] = fe["MonthlyCharges"] / (fe["avg_monthly_spend"] + 1e-5)
    fe["num_addon_services"] = sum((fe[col] == "Yes").astype(int) for col in ADDON_SERVICE_COLS)
    fe["has_auto_payment"] = fe["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)
    fe["is_month_to_month"] = (fe["Contract"] == "Month-to-month").astype(int)
    fe["has_family_ties"] = ((fe["Partner"] == "Yes") | (fe["Dependents"] == "Yes")).astype(int)

    return fe


def build_preprocessor(
    numeric_features: List[str] = NUMERIC_FEATURES,
    categorical_features: List[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for scaling numeric and encoding categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def get_feature_target_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract model feature matrix X and binary target y from a feature-engineered DataFrame."""
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df["ChurnFlag"].astype(int).copy()
    return X, y


def run_preprocessing_pipeline(raw_df: pd.DataFrame, save: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run cleaning and feature engineering, optionally saving processed CSVs."""
    cleaned_df = clean_raw_data(raw_df)
    fe_df = engineer_features(cleaned_df)

    if save:
        CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(CLEANED_DATA_PATH, index=False)
        fe_df.to_csv(FEATURE_ENGINEERED_DATA_PATH, index=False)

    return cleaned_df, fe_df
