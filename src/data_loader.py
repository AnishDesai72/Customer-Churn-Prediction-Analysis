"""Data loading utilities for downloading and reading the Telco Customer Churn dataset."""

from pathlib import Path
import urllib.request
import pandas as pd

from src.config import DATASET_URL, RAW_DATA_PATH


def download_dataset(url: str = DATASET_URL, destination: Path = RAW_DATA_PATH, force: bool = False) -> Path:
    """Download the public IBM Telco Customer Churn dataset if not present locally."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        return destination

    urllib.request.urlretrieve(url, destination)
    return destination


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV into a DataFrame, downloading it if needed."""
    if not path.exists():
        download_dataset(destination=path)
    return pd.read_csv(path)
