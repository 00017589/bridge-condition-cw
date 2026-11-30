import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils import (CAT_FEATURES, CLASSES, FEATURES, LABELS, NUM_FEATURES, RANDOM_STATE, build_preprocessor,
                   load_data, sidebar_note)

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
st.title("🧹 Data preparation choices")
st.markdown(
    "The notebook cleans the raw NBI data with fixed engineering rules (summarised below), then learns imputation, "
    "scaling and encoding from the **training set only**. Change those learned choices here and see the effect."
)
df = load_data()
sidebar_note()

with st.expander("Rule-based cleaning applied in the notebook (before the split)", expanded=False):
    st.markdown(
        """
| Problem found in EDA | Rule |
|---|---|
| Territories without NOAA climate data, bridges with no county | removed (scope = 50 states + DC) |
| Duplicate bridge IDs, build year < 1800 or > 2025 | removed |
| Fill codes: reconstruction `9999`, deck width `999.9`, detour `999`, skew `99` ("major variation") | set to missing |
| Impossible zeros (traffic, spans, span length), deck width 0 (culverts have no deck), > 20 lanes | set to missing (+ culvert flag) |
| Traffic and lengths spanning orders of magnitude | log10 transform |
"""
    )

# ---------------- Options ----------------
st.sidebar.header("Preprocessing options")
imputation = st.sidebar.selectbox("Numeric imputation", ["median", "mean", "most_frequent"])
add_indicator = st.sidebar.checkbox("Add missing-value indicator columns", value=True)
scaler = st.sidebar.selectbox("Scaling", ["standard", "robust", "minmax", "none"])
min_freq = st.sidebar.select_slider("Rare-category threshold (share of training rows)",
                                    options=[0.0, 0.001, 0.005, 0.01, 0.05], value=0.005)

train, test = train_test_split(df, test_size=0.3, stratify=df["condition"], random_state=RANDOM_STATE)

st.subheader("1. Missing values in the training data")
miss = train[NUM_FEATURES].isna().mean().mul(100).sort_values(ascending=False)
miss = miss[miss > 0]
st.plotly_chart(px.bar(miss.rename(index=LABELS), orientation="h", labels={"value": "% missing", "index": ""},
                       title="Share of missing values after cleaning (training split)"), width="stretch")

pre = build_preprocessor(imputation, scaler, add_indicator, min_freq if min_freq > 0 else None)
Xt = pd.DataFrame(pre.fit_transform(train[FEATURES]), columns=pre.get_feature_names_out(), index=train.index)

st.subheader("2. Effect on a feature's distribution")
c1, c2 = st.columns([1, 3])
feat = c1.selectbox("Feature", NUM_FEATURES, format_func=lambda c: LABELS.get(c, c))
before = train[feat]
after = Xt[feat]
c1.dataframe(pd.DataFrame({"before": before.describe(), "after": after.describe()}).round(3), width="stretch")
both = pd.concat([pd.DataFrame({"value": before, "stage": "before (raw, with NaN)"}),
                  pd.DataFrame({"value": after, "stage": f"after ({imputation} imputation, {scaler} scaling)"})])
c2.plotly_chart(px.histogram(both, x="value", facet_col="stage", nbins=60, facet_col_spacing=0.06)
                .update_xaxes(matches=None), width="stretch")
if imputation != "median" and before.isna().mean() > 0.05:
    st.warning(f"{before.isna().mean():.0%} of '{feat}' is missing: imputing with the {imputation} creates a visible "
               f"spike at a single value. The notebook uses the median (robust to skew) plus a missing indicator.")

st.subheader("3. Encoding")
enc = pre.named_transformers_["cat"]
rows = []
for f_, cats, rare in zip(CAT_FEATURES, enc.categories_, enc.infrequent_categories_ if min_freq > 0 else [None] * 5):
    rows.append({"feature": f_, "categories": len(cats), "grouped as infrequent": ", ".join(rare) if rare is not None else "—"})
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
st.write(f"Final training matrix: **{Xt.shape[0]:,} rows × {Xt.shape[1]} columns**")

st.subheader("4. Does the choice matter? Quick check with logistic regression")
st.caption("Logistic regression is scale-sensitive, so it shows the effect of these choices most clearly.")
if st.button("Train logistic regression with these settings"):
    with st.spinner("Training..."):
        pipe = Pipeline([("pre", build_preprocessor(imputation, scaler, add_indicator, min_freq if min_freq > 0 else None)),
                         ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))])
        pipe.fit(train[FEATURES], train["condition"].astype(str))
        pred = pipe.predict(test[FEATURES])
        y = test["condition"].astype(str)
        m1, m2 = st.columns(2)
        m1.metric("Macro-F1 (hold-out)", f"{f1_score(y, pred, average='macro'):.3f}")
        m2.metric("Recall on Poor", f"{recall_score(y, pred, labels=['Poor'], average='macro'):.3f}")
        if scaler == "none":
            st.warning("Without scaling, the optimiser struggles with features on very different scales.")
