"""CLI script to initialize MySQL schema and populate customers + churn predictions."""

import json
import pandas as pd

from src.config import FEATURE_ENGINEERED_DATA_PATH, MODEL_METADATA_PATH
from src.data_loader import load_raw_data
from src.database import check_connection, initialize_database, upsert_customers_and_predictions
from src.predict import predict_batch
from src.preprocessing import run_preprocessing_pipeline


def sync_database() -> None:
    """Score all customers and sync them with MySQL."""
    status = check_connection()
    if not status["connected"]:
        print(f"[ERROR] {status['message']}")
        print("Configure MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE in .env")
        return

    if FEATURE_ENGINEERED_DATA_PATH.exists():
        df = pd.read_csv(FEATURE_ENGINEERED_DATA_PATH)
    else:
        _, df = run_preprocessing_pipeline(load_raw_data(), save=True)

    model_name = "Best Churn Model"
    if MODEL_METADATA_PATH.exists():
        meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        model_name = meta.get("best_model_name", model_name)

    scored_df = predict_batch(df)
    initialize_database()
    count = upsert_customers_and_predictions(scored_df, model_name=model_name)
    print(f"Successfully synced {count} customer records and predictions to MySQL.")


if __name__ == "__main__":
    sync_database()
