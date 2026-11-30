"""Shared constants, data loaders and pipeline builders for the Streamlit app.

The feature definitions and preprocessing mirror Section 3 of the notebook
(notebooks/bridge_condition_ml.ipynb) so that the app and the notebook behave identically.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = APP_DIR / "data" / "bridges_sample.parquet"
MODEL_FILE = APP_DIR / "models" / "final_model.joblib"
METRICS_FILE = APP_DIR / "data" / "test_metrics.json"
RANDOM_STATE = 42

CLASSES = ["Good", "Fair", "Poor"]
CLASS_COLORS = {"Good": "#4c956c", "Fair": "#e9c46a", "Poor": "#bc4749"}

NUM_FEATURES = ["age", "effective_age", "log_adt", "truck_pct", "log_truck_adt", "log_length", "log_max_span",
                "deck_width", "lanes", "main_spans", "skew", "detour_km", "freeze_thaw_months",
                "temp_range_c", "precip_mm", "age_x_freeze_thaw"]
BIN_FEATURES = ["reconstructed", "is_culvert", "over_water", "urban", "nhs"]
CAT_FEATURES = ["material", "design", "owner", "deck_protection", "design_load"]
FEATURES = NUM_FEATURES + BIN_FEATURES + CAT_FEATURES

LABELS = {
    "age": "Age (years)", "effective_age": "Effective age (years since build/reconstruction)",
    "log_adt": "log10 daily traffic", "truck_pct": "Truck share (%)", "log_truck_adt": "log10 daily trucks",
    "log_length": "log10 structure length (m)", "log_max_span": "log10 max span (m)", "deck_width": "Deck width (m)",
    "lanes": "Lanes on structure", "main_spans": "Main spans", "skew": "Skew (degrees)", "detour_km": "Detour (km)",
    "freeze_thaw_months": "Freeze-thaw months / year", "temp_range_c": "Annual temperature range (°C)",
    "precip_mm": "Annual precipitation (mm)", "age_x_freeze_thaw": "Age × freeze-thaw",
}


@st.cache_data(show_spinner="Loading bridge sample...")
def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA_FILE)
    df["condition"] = pd.Categorical(df["condition"], categories=CLASSES, ordered=True)
    return df


@st.cache_resource(show_spinner="Loading trained model...")
def load_model():
    return joblib.load(MODEL_FILE)


def build_preprocessor(imputation="median", scaler="standard", add_indicator=True, min_frequency=0.005):
    """Same structure as the notebook preprocessor, with the choices exposed as options."""
    scalers = {"standard": StandardScaler(), "robust": RobustScaler(), "minmax": MinMaxScaler(), "none": "passthrough"}
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy=imputation, add_indicator=add_indicator)),
        ("scale", scalers[scaler]),
    ])
    categorical = OneHotEncoder(min_frequency=min_frequency, handle_unknown="infrequent_if_exist",
                                sparse_output=False)
    return ColumnTransformer([
        ("num", numeric, NUM_FEATURES),
        ("bin", "passthrough", BIN_FEATURES),
        ("cat", categorical, CAT_FEATURES),
    ], verbose_feature_names_out=False)


def engineer_single(raw: dict) -> pd.DataFrame:
    """Turn user inputs (raw engineering units) into the model's feature row, as in notebook Section 3.3."""
    data_year = 2025
    age = data_year - raw["year_built"]
    rebuilt = raw["year_reconstructed"] if raw["year_reconstructed"] else None
    adt, truck = raw["adt"], raw["truck_pct"]
    row = {
        "age": age,
        "effective_age": data_year - (rebuilt if rebuilt else raw["year_built"]),
        "log_adt": np.log10(adt) if adt > 0 else np.nan,
        "truck_pct": truck,
        "log_truck_adt": np.log10(adt * truck / 100 + 1),
        "log_length": np.log10(raw["length_m"]),
        "log_max_span": np.log10(raw["max_span_m"]),
        "deck_width": np.nan if raw["design"] == "Culvert" else raw["deck_width_m"],
        "lanes": raw["lanes"], "main_spans": raw["main_spans"], "skew": raw["skew"],
        "detour_km": raw["detour_km"],
        "freeze_thaw_months": raw["freeze_thaw_months"], "temp_range_c": raw["temp_range_c"],
        "precip_mm": raw["precip_mm"], "age_x_freeze_thaw": age * raw["freeze_thaw_months"],
        "reconstructed": int(bool(rebuilt)), "is_culvert": int(raw["design"] == "Culvert"),
        "over_water": int(raw["over_water"]), "urban": int(raw["urban"]), "nhs": int(raw["nhs"]),
        "material": raw["material"], "design": raw["design"], "owner": raw["owner"],
        "deck_protection": raw["deck_protection"], "design_load": raw["design_load"],
    }
    return pd.DataFrame([row])[FEATURES]


def sidebar_note():
    st.sidebar.markdown("---")
    st.sidebar.caption("MLDA CW1 · Student ID 00017589\n\nData: FHWA NBI 2025 · NOAA nClimDiv (public domain)")
