import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (kpi, LABELS, CLASS_COLORS, CLASSES, METRICS_FILE, PRIMARY, card_header, engineer_single, footer, hero, load_data,
                   load_model)

metrics = json.loads(METRICS_FILE.read_text())
final_name = metrics["final_model"]
hero("Evaluation and prediction",
     f"All three tuned models were scored once on {metrics['n_test']:,} held-out test bridges that were never used for "
     f"training or tuning. The final model is {final_name.lower()}.",
     eyebrow="Results")

tab = st.segmented_control("Section", ["Test-set evaluation", "Predict a bridge"], default="Test-set evaluation",
                           label_visibility="collapsed") or "Test-set evaluation"

if tab == "Test-set evaluation":
    res = pd.DataFrame(metrics["results"]).T
    fin = res.loc[final_name]
    cm_final = metrics["confusion"][final_name]
    poor_total, poor_caught = sum(cm_final[2]), cm_final[2][2]
    st.caption(f"Every number on this page comes from the **test set**: {metrics['n_test']:,} bridges that were never "
               "used for training or tuning.")
    k = st.columns(4)
    kpi(k[0], "Overall score (macro-F1)", f"{fin['macro-F1']:.3f}", "Always-'Fair' baseline: 0.221",
        "How well the model classifies all three classes, with Good, Fair and Poor counting equally (1.0 = perfect). "
        "It is the average of the per-class F1 scores, so the model cannot score well by ignoring the rare Poor class.")
    kpi(k[1], "Ranking quality (macro ROC-AUC)", f"{fin['macro ROC-AUC (OvR)']:.3f}", "0.5 = random guessing",
        "For each class: the chance that a randomly chosen bridge of that class gets a higher score for it than a "
        "randomly chosen bridge of another class; averaged over Good, Fair and Poor. 1.0 = perfect ranking.")
    kpi(k[2], "Poor bridges the model catches", f"{fin['TPR Poor']:.1%}", f"{poor_caught:,} of {poor_total:,} Poor bridges",
        f"Of the {poor_total:,} test bridges that inspectors rated Poor, the model correctly flagged {poor_caught:,} and "
        "missed the rest. Also called recall or true positive rate (TPR) for the Poor class.")
    kpi(k[3], "Ranking quality for Poor (ROC-AUC)", f"{fin['AUC Poor']:.3f}", "0.5 = random guessing",
        "The chance that a randomly chosen Poor bridge gets a higher Poor probability than a randomly chosen non-Poor "
        "bridge. It does not depend on any threshold, so it shows how well the model ranks bridges by risk.")

    with st.container(key="card_eval_table"):
        card_header("Model comparison on the test set", "Best value in each column highlighted")
        show = ["accuracy", "macro-F1", "macro ROC-AUC (OvR)", "TPR Poor", "TNR Poor", "AUC Poor", "PR-AUC Poor"]
        st.dataframe(res[show].style.format("{:.3f}").highlight_max(axis=0, color="#DBEAFE"), width="stretch")
        st.markdown("**Per-class one-vs-rest results** (TPR = recall, TNR = specificity)")
        per = {c: res[[f"TPR {c}", f"TNR {c}", f"AUC {c}"]].set_axis(["TPR", "TNR", "AUC"], axis=1) for c in CLASSES}
        st.dataframe(pd.concat(per, axis=1).style.format("{:.3f}"), width="stretch")

    c1, c2 = st.columns(2)
    with c1, st.container(key="card_eval_cm"):
        card_header("Confusion matrix", "Row-normalised: each row shows where the true class ended up")
        model_choice = st.selectbox("Model", list(metrics["confusion"]), index=list(metrics["confusion"]).index(final_name),
                                    label_visibility="collapsed")
        cm = pd.DataFrame(metrics["confusion"][model_choice], index=CLASSES, columns=CLASSES)
        cm_pct = cm.div(cm.sum(axis=1), axis=0) * 100
        fig = px.imshow(cm_pct.round(1), text_auto=True, color_continuous_scale="Blues",
                        labels={"x": "Predicted", "y": "True", "color": "% of true class"})
        fig.update_layout(height=360)
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    with c2, st.container(key="card_eval_curve"):
        card_header("Poor vs rest", "Threshold-independent view of how well each model ranks Poor bridges")
        curve = st.segmented_control("Curve", ["ROC", "Precision-recall"], default="ROC",
                                     label_visibility="collapsed") or "ROC"
        fig = go.Figure()
        key = "roc_poor" if curve == "ROC" else "pr_poor"
        for name, pts in metrics[key].items():
            fig.add_trace(go.Scatter(x=pts["x"], y=pts["y"], mode="lines", name=name))
        if curve == "ROC":
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94A3B8"), name="random"))
            fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate (recall)")
        else:
            fig.update_layout(xaxis_title="Recall", yaxis_title="Precision")
        fig.update_layout(height=360, legend=dict(orientation="h", y=-0.25, x=0))
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})

    with st.container(key="card_eval_imp"):
        card_header("What drives the predictions?", f"Permutation importance ({final_name}, test sample): "
                    "mean drop in macro-F1 when a feature is shuffled")
        imp = pd.Series(metrics["importance"]).sort_values().tail(15)
        imp.index = [LABELS.get(i, i.replace("_", " ").capitalize()) for i in imp.index]
        fig = px.bar(imp, orientation="h", labels={"value": "Drop in macro-F1", "index": ""})
        fig.update_traces(marker_color=PRIMARY).update_layout(showlegend=False, height=440)
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        st.caption("Precipitation and temperature range rank high partly because, together, the climate features "
                   "identify the county, so they also carry regional information (see notebook 5.5).")

else:
    df = load_data()
    model = load_model()
    st.markdown("Describe a bridge and the final model estimates the probability of each condition class. "
                "Defaults are a typical bridge; climate values are 1991–2020 county normals.")
    with st.form("bridge", border=False):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1, st.container(key="card_pred_struct", height="stretch"):
            card_header("Age and structure")
            year_built = st.number_input("Year built", 1800, 2025, 1975)
            year_rec = st.number_input("Year reconstructed (0 = never)", 0, 2025, 0)
            mats = sorted(df["material"].unique())
            material = st.selectbox("Material", mats, index=mats.index("Prestressed concrete"))
            designs = sorted(df["design"].unique())
            design = st.selectbox("Design", designs, index=designs.index("Stringer / multi-beam"))
            deck_protection = st.selectbox("Deck protection", sorted(df["deck_protection"].unique()))
            loads = sorted(df["design_load"].unique())
            design_load = st.selectbox("Design load", loads, index=loads.index("HS20"))
        with c2, st.container(key="card_pred_geom", height="stretch"):
            card_header("Geometry and traffic")
            length = st.number_input("Structure length (m)", 1.0, 20000.0, 30.0)
            max_span = st.number_input("Maximum span (m)", 1.0, 2000.0, 15.0)
            deck_width = st.number_input("Deck width (m)", 1.0, 100.0, 10.0)
            main_spans = st.number_input("Main spans", 1, 200, 2)
            lanes = st.number_input("Lanes on structure", 1, 20, 2)
            skew = st.slider("Skew (degrees)", 0, 89, 0)
            adt = st.number_input("Average daily traffic", 1, 500000, 1000)
            truck_pct = st.slider("Trucks (% of traffic)", 0, 100, 8)
        with c3, st.container(key="card_pred_setting", height="stretch"):
            card_header("Setting and climate")
            owners = sorted(df["owner"].unique())
            owner = st.selectbox("Owner", owners, index=owners.index("County"))
            urban = st.toggle("Urban road")
            nhs = st.toggle("On National Highway System")
            over_water = st.toggle("Crosses a waterway", value=True)
            detour = st.number_input("Detour length (km)", 0, 998, 10)
            ft = st.slider("Freeze-thaw months / year", 0.0, 7.0, 3.0, step=0.1)
            trange = st.slider("Annual temperature range (°C)", 15.0, 55.0, 36.0)
            precip = st.slider("Annual precipitation (mm)", 50, 3000, 1050)
        with st.container(key="card_pred_submit"):
            t1, t2 = st.columns([3, 1], vertical_alignment="bottom")
            threshold = t1.slider("Flag as Poor if P(Poor) ≥", 0.1, 0.9, 0.5, step=0.05,
                                  help="Lower values catch more Poor bridges at the cost of more false alarms (notebook 5.4).")
            submitted = t2.form_submit_button("Predict condition", type="primary", icon=":material/query_stats:",
                                              width="stretch")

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
        with st.container(key="card_pred_result"):
            r1, r2 = st.columns([1, 2], vertical_alignment="center")
            color = CLASS_COLORS[label]
            r1.markdown(f"<div class='card-sub'>Predicted condition</div>"
                        f"<div style='font-size:2.6rem;font-weight:700;color:{color}'>{label}</div>"
                        f"<div class='card-sub'>P(Poor) = {proba['Poor']:.1%} · threshold {threshold:.2f}</div>",
                        unsafe_allow_html=True)
            fig = px.bar(proba.reset_index(), x=0, y="index", orientation="h", color="index",
                         color_discrete_map=CLASS_COLORS, text_auto=".1%", labels={"index": "", "0": "Probability"})
            fig.update_layout(showlegend=False, xaxis_tickformat=".0%", height=220, xaxis_range=[0, 1])
            r2.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
            st.caption("A screening estimate from inventory data, not a substitute for a structural inspection.")
footer()
