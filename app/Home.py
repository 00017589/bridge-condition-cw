import streamlit as st

from utils import CLASS_COLORS, load_data, sidebar_note

st.set_page_config(page_title="Bridge Condition ML", page_icon="🌉", layout="wide")

st.title("🌉 Predicting US Highway Bridge Condition")
st.markdown(
    """
This app accompanies the coursework notebook. It predicts whether a US highway bridge is in **Good, Fair or Poor**
condition (the FHWA rule in 23 CFR 490.409) from its structural, traffic, age and climate characteristics.

**Why it matters.** Around 7% of the 620,000 US highway bridges are rated Poor. A model that flags likely-Poor bridges
from inventory data alone could help owners prioritise inspections and maintenance budgets.
"""
)

df = load_data()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Bridges in app sample", f"{len(df):,}")
for col, cls in zip([c2, c3, c4], ["Good", "Fair", "Poor"]):
    col.metric(f"{cls}", f"{(df['condition'] == cls).mean():.1%}")

st.subheader("How to use the app")
st.markdown(
    """
| Page | What you can do |
|---|---|
| **📊 Data Exploration** | Filter bridges and explore condition by age, material, owner, traffic and climate |
| **🧹 Preprocessing** | Try different imputation, scaling and encoding choices and see their effect |
| **🤖 Training** | Train a model on the sample with your own hyperparameters and see validation scores |
| **📈 Evaluation & Prediction** | Test-set results of the final model, and a form to predict the condition of a bridge you describe |

**Data sources.** FHWA National Bridge Inventory 2025 (highway bridges) joined at county level with NOAA nClimDiv
1991–2020 climate normals. Both are U.S. Government works in the public domain. The app uses a stratified random
sample of the cleaned data so it stays fast; the full analysis is in the notebook.
"""
)
st.caption("Class colours: " + " · ".join(f"<span style='color:{c}'>■ {k}</span>" for k, c in CLASS_COLORS.items()),
           unsafe_allow_html=True)
sidebar_note()
