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


# ---------------------------------------------------------------- UI helpers ----------------------------------------
# Visual language: light grey canvas, white rounded cards, one blue accent, top navigation
# (layout pattern of public data portals such as shaffofxarid.uz).
PRIMARY = "#2563EB"
# US state shapes are served from app/static (Plotly would otherwise download them from a CDN at view time)
MAP_CONFIG = {"displayModeBar": False, "topojsonURL": "app/static/"}
MUTED = "#64748B"

CSS = """
<style>
.block-container {padding-top: 4.2rem; padding-bottom: 2rem; max-width: 1280px;}
/* white cards: every st.container(key="card_...") */
[class*="st-key-card"] {background: #FFFFFF; border: 1px solid #E3E8EF; border-radius: 14px;
    padding: 1.1rem 1.25rem 1rem 1.25rem; box-shadow: 0 1px 2px rgba(15, 23, 42, .04);}
[data-testid="stMetric"] {min-height: 128px; background: #FFFFFF; border: 1px solid #E3E8EF; border-radius: 14px;
    padding: .9rem 1.1rem; box-shadow: 0 1px 2px rgba(15, 23, 42, .04);}
[data-testid="stMetricLabel"] p {color: #64748B; font-size: .85rem;}
[data-testid="stMetricValue"] {font-weight: 700; color: #0F172A;}
.hero {background: linear-gradient(120deg, #1D4ED8 0%, #2563EB 45%, #60A5FA 100%); border-radius: 18px;
    padding: 1.8rem 2rem 1.6rem 2rem; color: #FFFFFF; margin-bottom: 1.1rem; position: relative; overflow: hidden;}
.hero:after {content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
    border-radius: 40px; background: rgba(255, 255, 255, .08); transform: rotate(25deg);}
.hero h1 {color: #FFFFFF; font-size: 1.9rem; font-weight: 700; margin: 0 0 .35rem 0; padding: 0;}
.hero p {color: rgba(255, 255, 255, .9); font-size: 1.02rem; margin: 0; max-width: 860px;}
.hero .eyebrow {text-transform: uppercase; letter-spacing: .08em; font-size: .75rem; font-weight: 600;
    color: rgba(255, 255, 255, .8); margin-bottom: .4rem;}
.chip {display: inline-block; background: rgba(255, 255, 255, .16); border: 1px solid rgba(255, 255, 255, .28);
    color: #FFFFFF; border-radius: 999px; padding: .2rem .7rem; font-size: .8rem; margin: .8rem .4rem 0 0;}
.card-title {font-weight: 650; font-size: 1.05rem; color: #0F172A; margin-bottom: .1rem;}
.card-sub {color: #64748B; font-size: .85rem; margin-bottom: .6rem;}
.section {text-transform: uppercase; letter-spacing: .08em; font-size: .72rem; font-weight: 600; color: #2563EB;
    margin: 1.2rem 0 .1rem 0;}
.section-title {font-size: 1.35rem; font-weight: 700; color: #0F172A; margin-bottom: .6rem;}
.footer {color: #64748B; font-size: .8rem; border-top: 1px solid #E3E8EF; margin-top: 2rem; padding-top: .8rem;}
.badge {display: inline-block; border-radius: 6px; padding: .05rem .5rem; font-size: .78rem; font-weight: 600;}
</style>
"""


def setup_page():
    """Global CSS and the plotly look; called once from the entry point."""
    import plotly.io as pio
    import plotly.graph_objects as go
    st.markdown(CSS, unsafe_allow_html=True)
    tpl = go.layout.Template(pio.templates["plotly_white"])
    tpl.layout.font = dict(family="Source Sans Pro, sans-serif", size=13, color="#334155")
    tpl.layout.colorway = [PRIMARY, "#4C956C", "#E9C46A", "#BC4749", MUTED]
    tpl.layout.margin = dict(l=10, r=10, t=40, b=10)
    tpl.layout.xaxis.gridcolor = tpl.layout.yaxis.gridcolor = "#EEF2F7"
    tpl.layout.title.font = dict(size=15, color="#0F172A")
    tpl.layout.paper_bgcolor = tpl.layout.plot_bgcolor = "rgba(0,0,0,0)"
    pio.templates["portal"] = tpl
    pio.templates.default = "portal"


def hero(title: str, subtitle: str, eyebrow: str = "", chips: list[str] | None = None):
    chips_html = "".join(f"<span class='chip'>{c}</span>" for c in (chips or []))
    st.markdown(f"<div class='hero'><div class='eyebrow'>{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p>{chips_html}</div>",
                unsafe_allow_html=True)


def kpi(col, label: str, value: str, tag: str, help: str):
    """KPI card with a grey source tag under the value (e.g. 'Data · 60k sample' or 'Model · test set')."""
    col.metric(label, value, delta=tag, delta_color="off", delta_arrow="off", help=help)


def card_header(title: str, sub: str = ""):
    st.markdown(f"<div class='card-title'>{title}</div>" + (f"<div class='card-sub'>{sub}</div>" if sub else ""),
                unsafe_allow_html=True)


def section(eyebrow: str, title: str):
    st.markdown(f"<div class='section'>{eyebrow}</div><div class='section-title'>{title}</div>", unsafe_allow_html=True)


def footer():
    st.markdown("<div class='footer'>MLDA CW1 · Student ID 00017589 · Data: FHWA National Bridge Inventory 2025 and "
                "NOAA nClimDiv (US Government works, public domain) · Screening estimates only, not a substitute for "
                "structural inspection.</div>", unsafe_allow_html=True)
