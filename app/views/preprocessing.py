import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils import (kpi, CAT_FEATURES, FEATURES, LABELS, NUM_FEATURES, PRIMARY, RANDOM_STATE, build_preprocessor,
                   card_header, footer, hero, load_data)

df = load_data()
hero("Data preparation choices",
     "The notebook cleans the raw NBI data with fixed engineering rules, then learns imputation, scaling and encoding "
     "from the training set only. Change those learned choices here and see their effect.",
     eyebrow="Preprocessing")

with st.expander("Rule-based cleaning applied in the notebook (before the split)", icon=":material/rule:"):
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

left, right = st.columns([1, 3], gap="medium")
with left, st.container(key="card_pre_settings"):
    card_header("Settings", "Learned on the training split only")
    imputation = st.selectbox("Numeric imputation", ["median", "mean", "most_frequent"])
    add_indicator = st.toggle("Add missing-value indicators", value=True)
    scaler = st.selectbox("Scaling", ["standard", "robust", "minmax", "none"])
    min_freq = st.select_slider("Rare-category threshold", options=[0.0, 0.001, 0.005, 0.01, 0.05], value=0.005,
                                help="Categories rarer than this share of training rows are grouped as 'infrequent'.")

train, test = train_test_split(df, test_size=0.3, stratify=df["condition"], random_state=RANDOM_STATE)
pre = build_preprocessor(imputation, scaler, add_indicator, min_freq if min_freq > 0 else None)
Xt = pd.DataFrame(pre.fit_transform(train[FEATURES]), columns=pre.get_feature_names_out(), index=train.index)

with right:
    step = st.segmented_control("Step", ["1 · Missing values", "2 · Distribution", "3 · Encoding", "4 · Quick model"],
                                default="1 · Missing values", label_visibility="collapsed") or "1 · Missing values"
    with st.container(key="card_pre_main"):
        if step.startswith("1"):
            card_header("Missing values in the training data", "Share of missing values per feature after cleaning")
            miss = train[NUM_FEATURES].isna().mean().mul(100).sort_values(ascending=True)
            miss = miss[miss > 0].rename(index=LABELS)
            fig = px.bar(miss, orientation="h", text=miss.values, labels={"value": "% missing", "index": ""})
            fig.update_traces(marker_color=PRIMARY, texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
            fig.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
            st.caption("Deck width is missing mainly for culverts, which have no deck; the indicator column keeps that information.")
        elif step.startswith("2"):
            card_header("Effect on a feature's distribution", f"{imputation} imputation · {scaler} scaling")
            feat = st.selectbox("Feature", NUM_FEATURES, format_func=lambda c: LABELS.get(c, c))
            before, after = train[feat], Xt[feat]
            both = pd.concat([pd.DataFrame({"value": before, "stage": "before (raw, with gaps)"}),
                              pd.DataFrame({"value": after, "stage": "after preprocessing"})])
            fig = px.histogram(both, x="value", facet_col="stage", nbins=60, facet_col_spacing=0.06)
            fig.update_xaxes(matches=None).update_traces(marker_color=PRIMARY).update_layout(height=340)
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
            st.dataframe(pd.DataFrame({"before": before.describe(), "after": after.describe()}).round(3).T, width="stretch")
            if imputation != "median" and before.isna().mean() > 0.05:
                st.warning(f"{before.isna().mean():.0%} of this feature is missing: imputing with the {imputation} creates a "
                           "spike at a single value. The notebook uses the median (robust to skew) plus an indicator.")
        elif step.startswith("3"):
            card_header("One-hot encoding", "Rare categories are grouped so the model does not learn from tiny groups")
            enc = pre.named_transformers_["cat"]
            rare_lists = enc.infrequent_categories_ if min_freq > 0 else [None] * len(CAT_FEATURES)
            rows = [{"feature": f_, "categories": len(cats), "grouped as infrequent": ", ".join(rare) if rare is not None else "—"}
                    for f_, cats, rare in zip(CAT_FEATURES, enc.categories_, rare_lists)]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.metric("Final training matrix", f"{Xt.shape[0]:,} rows × {Xt.shape[1]} columns")
        else:
            card_header("Does the choice matter?", "Logistic regression is scale-sensitive, so it shows the effect most clearly")
            if st.button("Train logistic regression with these settings", type="primary", icon=":material/play_arrow:"):
                with st.spinner("Training..."):
                    pipe = Pipeline([("pre", build_preprocessor(imputation, scaler, add_indicator, min_freq if min_freq > 0 else None)),
                                     ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))])
                    pipe.fit(train[FEATURES], train["condition"].astype(str))
                    pred = pipe.predict(test[FEATURES])
                    y = test["condition"].astype(str)
                m1, m2 = st.columns(2)
                kpi(m1, "Overall score (macro-F1)", f"{f1_score(y, pred, average='macro'):.3f}", "30% hold-out split",
                    "Average F1 over Good, Fair and Poor (each class counts equally) on bridges held out from training.")
                kpi(m2, "Poor bridges caught", f"{recall_score(y, pred, labels=['Poor'], average='macro'):.1%}",
                    "30% hold-out split", "Of the held-out bridges rated Poor by inspectors, the share the model flags as Poor.")
                if scaler == "none":
                    st.warning("Without scaling, the optimiser struggles with features on very different scales.")
footer()
