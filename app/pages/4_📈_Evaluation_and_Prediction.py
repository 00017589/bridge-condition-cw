import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import CLASS_COLORS, CLASSES, METRICS_FILE, engineer_single, load_data, load_model, sidebar_note

st.set_page_config(page_title="Evaluation & Prediction", page_icon="📈", layout="wide")
st.title("📈 Evaluation and prediction")
sidebar_note()

metrics = json.loads(METRICS_FILE.read_text())
final_name = metrics["final_model"]
tab_eval, tab_pred = st.tabs(["Test-set evaluation", "Predict a bridge"])

with tab_eval:
    st.markdown(
        f"All three tuned models were scored **once** on the held-out test set of {metrics['n_test']:,} bridges "
        f"(never used for training or tuning). The final model is **{final_name}**."
    )
    res = pd.DataFrame(metrics["results"]).T
    show = ["accuracy", "macro-F1", "macro ROC-AUC (OvR)", "TPR Poor", "TNR Poor", "AUC Poor", "PR-AUC Poor"]
    st.dataframe(res[show].style.format("{:.3f}").highlight_max(axis=0, color="#d8f3dc"), width="stretch")

    st.markdown("**Per-class one-vs-rest results (TPR = recall, TNR = specificity)**")
    per = {c: res[[f"TPR {c}", f"TNR {c}", f"AUC {c}"]].set_axis(["TPR", "TNR", "AUC"], axis=1) for c in CLASSES}
    st.dataframe(pd.concat(per, axis=1).style.format("{:.3f}"), width="stretch")

    c1, c2 = st.columns(2)
    model_choice = c1.selectbox("Confusion matrix for", list(metrics["confusion"]), index=list(metrics["confusion"]).index(final_name))
    cm = pd.DataFrame(metrics["confusion"][model_choice], index=CLASSES, columns=CLASSES)
    cm_pct = cm.div(cm.sum(axis=1), axis=0) * 100
    c1.plotly_chart(px.imshow(cm_pct.round(1), text_auto=True, color_continuous_scale="Blues",
                              labels={"x": "Predicted", "y": "True", "color": "% of true class"},
                              title=f"{model_choice}: row-normalised confusion matrix"), width="stretch")
    curve = c2.radio("Curve for the Poor class", ["ROC", "Precision-recall"], horizontal=True)
    fig = go.Figure()
    key = "roc_poor" if curve == "ROC" else "pr_poor"
    for name, pts in metrics[key].items():
        fig.add_trace(go.Scatter(x=pts["x"], y=pts["y"], mode="lines", name=name))
    if curve == "ROC":
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="random"))
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate (recall)")
    else:
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision")
    fig.update_layout(title=f"{curve} curve: Poor vs rest")
    c2.plotly_chart(fig, width="stretch")

    imp = pd.Series(metrics["importance"]).sort_values().tail(15)
    st.plotly_chart(px.bar(imp, orientation="h", labels={"value": "Mean drop in macro-F1 when shuffled", "index": ""},
                           title=f"Permutation importance ({final_name}, test sample)"), width="stretch")

with tab_pred:
    st.markdown(
        "Describe a bridge and the final model estimates the probability of each condition class. Defaults are a "
        "typical bridge from the dataset. Climate values are 1991–2020 county normals."
    )
    df = load_data()
    model = load_model()
    with st.form("bridge"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Age and structure**")
            year_built = st.number_input("Year built", 1800, 2025, 1975)
            year_rec = st.number_input("Year reconstructed (0 = never)", 0, 2025, 0)
            material = st.selectbox("Material", sorted(df["material"].unique()),
                                    index=sorted(df["material"].unique()).index("Prestressed concrete"))
            design = st.selectbox("Design", sorted(df["design"].unique()),
                                  index=sorted(df["design"].unique()).index("Stringer / multi-beam"))
            deck_protection = st.selectbox("Deck protection", sorted(df["deck_protection"].unique()))
            design_load = st.selectbox("Design load", sorted(df["design_load"].unique()),
                                       index=sorted(df["design_load"].unique()).index("HS20"))
        with c2:
            st.markdown("**Geometry and traffic**")
            length = st.number_input("Structure length (m)", 1.0, 20000.0, 30.0)
            max_span = st.number_input("Maximum span (m)", 1.0, 2000.0, 15.0)
            deck_width = st.number_input("Deck width (m)", 1.0, 100.0, 10.0)
            main_spans = st.number_input("Main spans", 1, 200, 2)
            lanes = st.number_input("Lanes on structure", 1, 20, 2)
            skew = st.slider("Skew (degrees)", 0, 89, 0)
            adt = st.number_input("Average daily traffic", 1, 500000, 1000)
            truck_pct = st.slider("Trucks (% of traffic)", 0, 100, 8)
        with c3:
            st.markdown("**Setting and climate**")
            owner = st.selectbox("Owner", sorted(df["owner"].unique()), index=sorted(df["owner"].unique()).index("County"))
            urban = st.checkbox("Urban road")
            nhs = st.checkbox("On National Highway System")
            over_water = st.checkbox("Crosses a waterway", value=True)
            detour = st.number_input("Detour length (km)", 0, 998, 10)
            ft = st.slider("Freeze-thaw months / year", 0.0, 7.0, 3.0, step=0.1)
            trange = st.slider("Annual temperature range (°C)", 15.0, 55.0, 36.0)
            precip = st.slider("Annual precipitation (mm)", 50, 3000, 1050)
        threshold = st.slider("Flag as Poor if P(Poor) ≥", 0.1, 0.9, 0.5, step=0.05,
                              help="Lower values catch more Poor bridges at the cost of more false alarms (see notebook 5.4).")
        submitted = st.form_submit_button("Predict condition", type="primary")

    if submitted:
        if year_rec and year_rec < year_built:
            st.error("Reconstruction year cannot be before the build year.")
            st.stop()
        row = engineer_single({
            "year_built": year_built, "year_reconstructed": year_rec, "adt": adt, "truck_pct": truck_pct,
            "length_m": length, "max_span_m": max_span, "deck_width_m": deck_width, "lanes": lanes,
            "main_spans": main_spans, "skew": skew, "detour_km": detour, "freeze_thaw_months": ft,
            "temp_range_c": trange, "precip_mm": precip, "over_water": over_water, "urban": urban, "nhs": nhs,
            "material": material, "design": design, "owner": owner, "deck_protection": deck_protection,
            "design_load": design_load,
        })
        proba = pd.Series(model.predict_proba(row)[0], index=model.classes_)[CLASSES]
        label = "Poor" if proba["Poor"] >= threshold else proba[["Good", "Fair"]].idxmax()
        st.subheader(f"Predicted condition: :{'red' if label == 'Poor' else 'orange' if label == 'Fair' else 'green'}[{label}]")
        st.plotly_chart(px.bar(proba.reset_index(), x="index", y=0, color="index", color_discrete_map=CLASS_COLORS,
                               labels={"index": "Class", "0": "Probability"}, text_auto=".1%",
                               title="Predicted class probabilities").update_layout(showlegend=False, yaxis_tickformat=".0%"),
                        width="stretch")
        st.caption("This is a screening estimate from inventory data, not a substitute for a structural inspection.")
