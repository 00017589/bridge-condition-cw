import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import CAT_FEATURES, CLASS_COLORS, CLASSES, LABELS, NUM_FEATURES, load_data, sidebar_note

st.set_page_config(page_title="Data Exploration", page_icon="📊", layout="wide")
st.title("📊 Interactive data exploration")
st.caption("Filter the bridge sample in the sidebar; every chart and statistic updates.")

df = load_data()

# ---------------- Filters ----------------
st.sidebar.header("Filters")
classes = st.sidebar.multiselect("Condition class", CLASSES, default=CLASSES)
states = st.sidebar.multiselect("State (blank = all)", sorted(df["state"].unique()))
materials = st.sidebar.multiselect("Material (blank = all)", sorted(df["material"].unique()))
owners = st.sidebar.multiselect("Owner (blank = all)", sorted(df["owner"].unique()))
age_min, age_max = st.sidebar.slider("Age (years)", 0, int(df["age"].max()), (0, int(df["age"].max())))
ft_min, ft_max = st.sidebar.slider("Freeze-thaw months / year", 0.0, float(np.ceil(df["freeze_thaw_months"].max())),
                                   (0.0, float(np.ceil(df["freeze_thaw_months"].max()))), step=0.5)
culverts = st.sidebar.radio("Structure type", ["All", "Bridges only", "Culverts only"], horizontal=True)

mask = (df["condition"].isin(classes) & df["age"].between(age_min, age_max)
        & df["freeze_thaw_months"].between(ft_min, ft_max))
if states:
    mask &= df["state"].isin(states)
if materials:
    mask &= df["material"].isin(materials)
if owners:
    mask &= df["owner"].isin(owners)
if culverts != "All":
    mask &= df["is_culvert"] == (1 if culverts == "Culverts only" else 0)
d = df[mask]
sidebar_note()

if d.empty:
    st.warning("No bridges match these filters.")
    st.stop()

k = st.columns(5)
k[0].metric("Bridges selected", f"{len(d):,}")
for col, cls in zip(k[1:4], CLASSES):
    col.metric(f"% {cls}", f"{(d['condition'] == cls).mean():.1%}",
               delta=f"{((d['condition'] == cls).mean() - (df['condition'] == cls).mean()) * 100:+.1f} pp vs all",
               delta_color="inverse" if cls == "Poor" else "normal")
k[4].metric("Median age", f"{d['age'].median():.0f} yrs")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Condition vs age", "Categories", "Numeric features",
                                        "Climate × age", "Correlation"])

with tab1:
    c1, c2 = st.columns(2)
    counts = d["condition"].value_counts().reindex(CLASSES).reset_index()
    c1.plotly_chart(px.bar(counts, x="condition", y="count", color="condition", color_discrete_map=CLASS_COLORS,
                           title="Class distribution", text_auto=True), width="stretch")
    band = pd.cut(d["age"], bins=list(range(0, 130, 10)) + [400], right=False)
    mix = (pd.crosstab(band, d["condition"], normalize="index") * 100).reindex(columns=CLASSES, fill_value=0)
    mix.index = [f"{int(i.left)}-{int(i.left) + 9}" if i.right < 400 else "120+" for i in mix.index]
    fig = px.area(mix, title="Condition mix by age (10-year bands)", labels={"value": "% of bridges", "index": "Age"},
                  color_discrete_map=CLASS_COLORS)
    c2.plotly_chart(fig, width="stretch")
    st.info("Bridges typically move out of 'Good' between 25 and 50 years of age; the Poor share climbs steeply after 70.")

with tab2:
    cat = st.selectbox("Category", CAT_FEATURES + ["state", "urban", "over_water", "nhs", "reconstructed"],
                       format_func=lambda c: c.replace("_", " ").title())
    mix = (pd.crosstab(d[cat], d["condition"], normalize="index") * 100).reindex(columns=CLASSES, fill_value=0)
    mix = mix.sort_values("Poor", ascending=True)
    n = d[cat].value_counts()
    fig = px.bar(mix, orientation="h", color_discrete_map=CLASS_COLORS, title=f"Condition mix by {cat}",
                 labels={"value": "% of bridges", cat: ""}, height=max(350, 28 * len(mix)))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(mix.round(1).assign(bridges=n).sort_values("Poor", ascending=False), width="stretch")

with tab3:
    c1, c2 = st.columns([1, 3])
    feat = c1.selectbox("Feature", NUM_FEATURES, format_func=lambda c: LABELS.get(c, c))
    kind = c1.radio("Chart", ["Box plot", "Histogram"])
    if kind == "Box plot":
        fig = px.box(d, x="condition", y=feat, color="condition", color_discrete_map=CLASS_COLORS,
                     category_orders={"condition": CLASSES}, points=False, labels={feat: LABELS.get(feat, feat)})
    else:
        fig = px.histogram(d, x=feat, color="condition", color_discrete_map=CLASS_COLORS, barmode="overlay",
                           nbins=60, opacity=0.6, histnorm="percent", category_orders={"condition": CLASSES},
                           labels={feat: LABELS.get(feat, feat)})
    c2.plotly_chart(fig, width="stretch")
    stats = d.groupby("condition", observed=True)[feat].agg(["count", "mean", "median", "std", "skew"]).round(3)
    c1.dataframe(stats, width="stretch")

with tab4:
    tbl = d.assign(age_band=pd.cut(d["age"], [0, 25, 50, 75, 100, 400], labels=["0-25", "26-50", "51-75", "76-100", "100+"]),
                   ft=pd.cut(d["freeze_thaw_months"], [-0.1, 1, 3, 12], labels=["mild (≤1)", "moderate (1-3)", "severe (>3)"]))
    metric = st.radio("Show", ["% Poor", "% Good"], horizontal=True)
    target = "Poor" if metric == "% Poor" else "Good"
    piv = tbl.pivot_table(index="age_band", columns="ft", values="condition",
                          aggfunc=lambda s: (s == target).mean() * 100, observed=False)
    fig = px.imshow(piv.round(1), text_auto=True, aspect="auto", color_continuous_scale="Reds" if target == "Poor" else "Greens",
                    labels={"x": "Freeze-thaw exposure", "y": "Age band", "color": metric},
                    title=f"{metric} by age and freeze-thaw exposure")
    st.plotly_chart(fig, width="stretch")
    st.info("Climate matters more as bridges age: the gap between mild and severe freeze-thaw climates widens in older age bands.")

with tab5:
    chosen = st.multiselect("Features", NUM_FEATURES, default=["age", "effective_age", "log_adt", "deck_width",
                                                               "freeze_thaw_months", "temp_range_c", "precip_mm"],
                            format_func=lambda c: LABELS.get(c, c))
    if len(chosen) >= 2:
        corr = d[chosen].assign(condition_score=d["condition"].cat.codes.map({0: 2, 1: 1, 2: 0})).corr(method="spearman")
        st.plotly_chart(px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Spearman correlation (condition_score: 2 Good, 1 Fair, 0 Poor)"),
                        width="stretch")
