import json

import plotly.express as px
import streamlit as st

from utils import MAP_CONFIG, METRICS_FILE, card_header, kpi, footer, hero, load_data, section

df = load_data()
metrics = json.loads(METRICS_FILE.read_text())
final = metrics["results"][metrics["final_model"]]

hero("Predicting the condition of US highway bridges",
     "A machine learning screening tool that estimates whether a bridge is in Good, Fair or Poor condition "
     "(FHWA rule, 23 CFR 490.409) from its structure, traffic, age and climate, so owners can prioritise inspections.",
     eyebrow="Machine Learning and Data Analytics · Coursework 1",
     chips=["FHWA National Bridge Inventory 2025", "NOAA nClimDiv climate", "3 models compared", "Gradient boosting"])

cm = metrics["confusion"][metrics["final_model"]]
poor_total, poor_caught = sum(cm[2]), cm[2][2]
k = st.columns(4)
kpi(k[0], "Bridges in the US inventory", "624,193", "Data · FHWA NBI 2025",
    "Every highway bridge in the FHWA National Bridge Inventory 2025. After removing territories without climate "
    "data and impossible records, 621,718 bridges were analysed in the notebook.")
kpi(k[1], "Bridges rated Poor by inspectors", f"{(df['condition'] == 'Poor').mean():.1%}", "Data · 60k app sample",
    "How common Poor bridges are. This is a fact about the data, no model involved: out of every 1,000 bridges, "
    "inspectors rated about 66 as Poor. Calculated on the app's random sample of 60,000 bridges; the national figure "
    "is 6.7%, and the training, validation and test sets all have the same 6.7% because the split was stratified.")
kpi(k[2], "Overall model score (macro-F1)", f"{final['macro-F1']:.3f}", f"Model · test set, {metrics['n_test']:,} bridges",
    f"How well the final model classifies all three classes, with Good, Fair and Poor counting equally (1.0 = perfect). "
    f"Measured on {metrics['n_test']:,} test bridges that were never used for training or tuning. For comparison, "
    "always guessing 'Fair' scores only 0.221.")
kpi(k[3], "Poor bridges the model catches", f"{final['TPR Poor']:.1%}", f"Model · test set, {poor_total:,} Poor bridges",
    f"Of the {poor_total:,} test bridges that inspectors rated Poor, the model correctly flagged {poor_caught:,} "
    f"({final['TPR Poor']:.0%}) and missed the rest. Also called recall or true positive rate (TPR). Example: of the "
    "about 66 Poor bridges in every 1,000, the model catches about 48.")

section("Explore", "What you can do in this app")
items = [
    ("views/explore.py", ":material/insights:", "Data Exploration",
     "Filter 60,000 bridges and see condition by state, age, material, traffic and climate."),
    ("views/preprocessing.py", ":material/tune:", "Preprocessing",
     "Change imputation, scaling and encoding and see the effect on the data and a quick model."),
    ("views/training.py", ":material/model_training:", "Training",
     "Pick an algorithm and its hyperparameters, train it live and compare your runs."),
    ("views/evaluation.py", ":material/fact_check:", "Evaluation & Prediction",
     "Test-set results of all three models, and predict the condition of a bridge you describe."),
]
cols = st.columns(4)
for col, (page, icon, title, text) in zip(cols, items):
    with col, st.container(key=f"card_nav_{title.split()[0].lower()}", height="stretch"):
        card_header(title, text)
        st.page_link(page, label=f"Open {title}", icon=icon)

section("Overview", "Where are the Poor bridges?")
c1, c2 = st.columns([3, 2])
with c1, st.container(key="card_home_map"):
    by_state = df.groupby("state")["condition"].apply(lambda s: (s == "Poor").mean() * 100).rename("% Poor").reset_index()
    fig = px.choropleth(by_state, locations="state", locationmode="USA-states", color="% Poor", scope="usa",
                        color_continuous_scale="Blues", hover_name="state", labels={"% Poor": "% Poor"})
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), geo=dict(bgcolor="rgba(0,0,0,0)", lakecolor="#F4F6FA"))
    card_header("Share of bridges rated Poor, by state", "App sample of 60,000 bridges · darker = more Poor bridges")
    st.plotly_chart(fig, width="stretch", theme=None, config=MAP_CONFIG)
with c2, st.container(key="card_home_findings", height="stretch"):
    card_header("Key findings")
    st.markdown(
        """
- **Age dominates.** Median age is 28 years for Good, 56 for Fair and 67 for Poor bridges.
- **Climate damage is cumulative.** At 76–100 years, 19.9% of bridges in severe freeze–thaw climates are Poor
  against 6.1% in mild ones.
- **Material matters.** Timber and masonry bridges are Poor most often, prestressed concrete least.
- **The model ranks risk well.** Flagging bridges with P(Poor) ≥ 0.3 finds 84% of Poor bridges while
  flagging 24% of the network.
- **Caveat.** State differences partly reflect inspection and funding practice, not only physical condition.
"""
    )
footer()
