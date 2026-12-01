import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (kpi, MAP_CONFIG, CAT_FEATURES, CLASS_COLORS, CLASSES, LABELS, NUM_FEATURES, PRIMARY, card_header, footer, hero,
                   load_data)

df = load_data()
AGE_MAX = int(df["age"].max())
FT_MAX = float(np.ceil(df["freeze_thaw_months"].max()))

hero("Interactive data exploration",
     "Filter the bridge sample with the bar below; every indicator and chart updates instantly.",
     eyebrow="Dashboard")


def reset_filters():
    for key in ["f_class", "f_state", "f_mat", "f_owner", "f_age", "f_ft", "f_type"]:
        st.session_state.pop(key, None)


# ---------------- Filter bar ----------------
with st.container(key="card_filters"):
    f = st.columns([1.3, 1.2, 1.2, 1.2, 0.9, 0.6], vertical_alignment="bottom")
    classes = f[0].pills("Condition", CLASSES, selection_mode="multi", default=CLASSES, key="f_class")
    states = f[1].multiselect("State", sorted(df["state"].unique()), placeholder="All states", key="f_state")
    materials = f[2].multiselect("Material", sorted(df["material"].unique()), placeholder="All materials", key="f_mat")
    owners = f[3].multiselect("Owner", sorted(df["owner"].unique()), placeholder="All owners", key="f_owner")
    with f[4].popover("More filters", icon=":material/filter_list:", width="stretch"):
        age_min, age_max = st.slider("Age (years)", 0, AGE_MAX, (0, AGE_MAX), key="f_age")
        ft_min, ft_max = st.slider("Freeze-thaw months / year", 0.0, FT_MAX, (0.0, FT_MAX), step=0.5, key="f_ft")
        structure = st.segmented_control("Structure type", ["All", "Bridges", "Culverts"], default="All", key="f_type")
    f[5].button("Reset", icon=":material/restart_alt:", on_click=reset_filters, width="stretch")

classes = classes or CLASSES
mask = (df["condition"].isin(classes) & df["age"].between(age_min, age_max)
        & df["freeze_thaw_months"].between(ft_min, ft_max))
if states:
    mask &= df["state"].isin(states)
if materials:
    mask &= df["material"].isin(materials)
if owners:
    mask &= df["owner"].isin(owners)
if structure in ("Bridges", "Culverts"):
    mask &= df["is_culvert"] == (1 if structure == "Culverts" else 0)
d = df[mask]

if d.empty:
    st.warning("No bridges match these filters. Press **Reset** to clear them.")
    st.stop()

# ---------------- KPI cards ----------------
k = st.columns(5)
filtered = len(d) < len(df)
kpi(k[0], "Bridges selected", f"{len(d):,}", "of 60,000 in the app sample",
    "Number of bridges matching the filters. The app uses a random sample of 60,000 of the 621,718 cleaned bridges "
    "so that it stays fast; the class mix is the same as in the full data.")
for col, cls in zip(k[1:4], CLASSES):
    share, base = (d["condition"] == cls).mean(), (df["condition"] == cls).mean()
    tag = f"{(share - base) * 100:+.1f} pp vs all bridges" if filtered else "Data · inspector ratings"
    kpi(col, f"Rated {cls} by inspectors", f"{share:.1%}", tag,
        f"Share of the selected bridges that inspectors rated {cls}. This comes from the data, not from the model. "
        "When filters are on, the tag compares it with the whole sample (pp = percentage points).")
kpi(k[4], "Median age", f"{d['age'].median():.0f} years", "Data · 2025 minus year built",
    "Half of the selected bridges are older than this. Age is the strongest single predictor of condition.")

# ---------------- Views ----------------
view = st.segmented_control("View", ["Map", "Age", "Categories", "Numeric features", "Climate × age", "Correlation"],
                            default="Map", label_visibility="collapsed", key="view")
view = view or "Map"


def poor_share(s):
    return (s == "Poor").mean() * 100


if view == "Map":
    by_state = d.groupby("state").agg(pct_poor=("condition", poor_share), bridges=("condition", "size")).reset_index()
    by_state = by_state[by_state["bridges"] >= 30]
    c1, c2 = st.columns([3, 2])
    with c1, st.container(key="card_map"):
        card_header("Share of bridges rated Poor, by state", "States with at least 30 bridges in the current selection")
        fig = px.choropleth(by_state, locations="state", locationmode="USA-states", color="pct_poor", scope="usa",
                            color_continuous_scale="Blues", hover_name="state",
                            hover_data={"bridges": ":,", "pct_poor": ":.1f", "state": False},
                            labels={"pct_poor": "% Poor", "bridges": "Bridges"})
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=0, b=0), geo=dict(bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig, width="stretch", theme=None, config=MAP_CONFIG)
    with c2, st.container(key="card_rank"):
        card_header("Ranking", "Top 15 states by % Poor")
        top = by_state.nlargest(15, "pct_poor").sort_values("pct_poor")
        fig = px.bar(top, x="pct_poor", y="state", orientation="h", text="pct_poor",
                     labels={"pct_poor": "% Poor", "state": ""})
        fig.update_traces(marker_color=PRIMARY, texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
        fig.update_layout(height=420, margin=dict(l=0, r=30, t=0, b=0))
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    st.caption("State differences mix real exposure (climate, age of the stock) with each state's inspection practice "
               "and funding, which is why state is not used as a model feature.")

elif view == "Age":
    c1, c2 = st.columns(2)
    with c1, st.container(key="card_dist"):
        card_header("Class distribution", "Number of bridges in each condition class")
        counts = d["condition"].value_counts().reindex(CLASSES).reset_index()
        fig = px.bar(counts, x="condition", y="count", color="condition", color_discrete_map=CLASS_COLORS, text_auto=",")
        fig.update_layout(showlegend=False, height=360, xaxis_title="", yaxis_title="Bridges")
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    with c2, st.container(key="card_agemix"):
        card_header("Condition mix by age", "Share of each class within 10-year age bands")
        band = pd.cut(d["age"], bins=list(range(0, 130, 10)) + [400], right=False)
        mix = (pd.crosstab(band, d["condition"], normalize="index") * 100).reindex(columns=CLASSES, fill_value=0)
        mix.index = [f"{int(i.left)}-{int(i.left) + 9}" if i.right < 400 else "120+" for i in mix.index]
        fig = px.area(mix, labels={"value": "% of bridges", "index": "Age (years)", "condition": ""},
                      color_discrete_map=CLASS_COLORS)
        fig.update_layout(height=360, legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    st.info("Bridges typically move out of Good between 25 and 50 years of age; the Poor share climbs steeply after 70.",
            icon=":material/lightbulb:")

elif view == "Categories":
    with st.container(key="card_cat"):
        c1, c2 = st.columns([1, 3])
        cat = c1.radio("Category", CAT_FEATURES + ["state", "urban", "over_water", "nhs", "reconstructed"],
                       format_func=lambda c: c.replace("_", " ").title())
        mix = (pd.crosstab(d[cat], d["condition"], normalize="index") * 100).reindex(columns=CLASSES, fill_value=0)
        mix = mix.sort_values("Poor", ascending=True)
        with c2:
            card_header(f"Condition mix by {cat.replace('_', ' ')}", "Sorted by % Poor (worst at the top)")
            fig = px.bar(mix, orientation="h", color_discrete_map=CLASS_COLORS,
                         labels={"value": "% of bridges", cat: "", "condition": ""}, height=max(360, 26 * len(mix)))
            fig.update_layout(legend=dict(orientation="h", y=1.05, x=0))
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        st.dataframe(mix.round(1).assign(bridges=d[cat].value_counts()).sort_values("Poor", ascending=False),
                     width="stretch")

elif view == "Numeric features":
    with st.container(key="card_num"):
        c1, c2 = st.columns([1, 3])
        feat = c1.selectbox("Feature", NUM_FEATURES, format_func=lambda c: LABELS.get(c, c))
        kind = c1.segmented_control("Chart", ["Box plot", "Histogram"], default="Box plot") or "Box plot"
        if kind == "Box plot":
            fig = px.box(d, x="condition", y=feat, color="condition", color_discrete_map=CLASS_COLORS,
                         category_orders={"condition": CLASSES}, points=False, labels={feat: LABELS.get(feat, feat)})
        else:
            fig = px.histogram(d, x=feat, color="condition", color_discrete_map=CLASS_COLORS, barmode="overlay",
                               nbins=60, opacity=0.6, histnorm="percent", category_orders={"condition": CLASSES},
                               labels={feat: LABELS.get(feat, feat)})
        fig.update_layout(height=420, showlegend=kind == "Histogram", xaxis_title="" if kind == "Box plot" else None)
        with c2:
            card_header(LABELS.get(feat, feat), "Distribution by condition class")
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        c1.dataframe(d.groupby("condition", observed=True)[feat].agg(["mean", "median", "std"]).round(2), width="stretch")

elif view == "Climate × age":
    with st.container(key="card_climate"):
        c1, c2 = st.columns([1, 3])
        metric = c1.segmented_control("Show", ["% Poor", "% Good"], default="% Poor") or "% Poor"
        target = metric[2:]
        tbl = d.assign(age_band=pd.cut(d["age"], [0, 25, 50, 75, 100, 400], labels=["0-25", "26-50", "51-75", "76-100", "100+"]),
                       ft=pd.cut(d["freeze_thaw_months"], [-0.1, 1, 3, 12], labels=["mild (≤1)", "moderate (1-3)", "severe (>3)"]))
        piv = tbl.pivot_table(index="age_band", columns="ft", values="condition",
                              aggfunc=lambda s: (s == target).mean() * 100, observed=False)
        fig = px.imshow(piv.round(1), text_auto=True, aspect="auto",
                        color_continuous_scale="Blues" if target == "Poor" else "Greens",
                        labels={"x": "Freeze-thaw exposure (months/year)", "y": "Age band (years)", "color": metric})
        fig.update_layout(height=400)
        with c2:
            card_header(f"{metric} by age and freeze-thaw exposure", "Holding age roughly constant isolates the climate effect")
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        c1.info("Climate matters more as bridges age: the gap between mild and severe climates widens in older bands.",
                icon=":material/lightbulb:")

else:  # Correlation
    with st.container(key="card_corr"):
        card_header("Spearman correlation", "condition_score: 2 = Good, 1 = Fair, 0 = Poor")
        chosen = st.multiselect("Features", NUM_FEATURES, default=["age", "effective_age", "log_adt", "deck_width",
                                                                   "freeze_thaw_months", "temp_range_c", "precip_mm"],
                                format_func=lambda c: LABELS.get(c, c))
        if len(chosen) >= 2:
            corr = d[chosen].assign(condition_score=d["condition"].cat.codes.map({0: 2, 1: 1, 2: 0})).corr(method="spearman")
            fig = px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
            fig.update_layout(height=520)
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        else:
            st.info("Choose at least two features.")
footer()
