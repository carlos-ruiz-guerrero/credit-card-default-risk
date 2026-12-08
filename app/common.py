import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from credit_default.config import (  # noqa: E402
    FINDINGS_DIR,
    PROCESSED_FILE,
)

API_URL = os.getenv(
    "API_URL",
    "http://localhost:8000",
)


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def load_finding(name: str) -> pd.DataFrame:
    path = FINDINGS_DIR / name

    if not path.exists():
        st.error(f"Falta el archivo '{name}' en reports/findings.")
        st.stop()

    return load_csv(str(path))


@st.cache_data(ttl=300)
def get_model_info() -> dict:
    response = requests.get(
        f"{API_URL}/model-info",
        timeout=10,
    )

    response.raise_for_status()

    return response.json()


@st.cache_data(ttl=300)
def load_threshold() -> dict:
    info = get_model_info()

    return {
        "threshold": info["threshold"],
        "cost_fn": info["cost_fn"],
        "cost_fp": info["cost_fp"],
    }

def predict_client(payload: dict) -> dict:
    response = requests.post(
        f"{API_URL}/predict",
        json=payload,
        timeout=10,
    )

    response.raise_for_status()

    return response.json()