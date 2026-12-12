"""Central configuration for paths, modeling parameters, and database settings."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_PATH = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_telco_churn.csv"
FEATURE_ENGINEERED_DATA_PATH = PROCESSED_DATA_DIR / "feature_engineered_telco_churn.csv"

MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_churn_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
MODEL_COMPARISON_MD = REPORTS_DIR / "model_comparison.md"

SQL_DIR = BASE_DIR / "sql"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Public IBM Telco Customer Churn dataset mirror
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Risk segmentation thresholds (churn probability)
RISK_LOW_THRESHOLD = 0.35
RISK_HIGH_THRESHOLD = 0.65

# MySQL configuration
MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DATABASE", "customer_churn_db"),
}
