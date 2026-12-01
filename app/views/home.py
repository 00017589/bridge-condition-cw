import json

import plotly.express as px
import streamlit as st

from utils import MAP_CONFIG, METRICS_FILE, card_header, footer, hero, load_data, section

df = load_data()
metrics = json.loads(METRICS_FILE.read_text())
final = metrics["results"][metrics["final_model"]]

hero("Predicting the condition of US highway bridges",
     "A machine learning screening tool that estimates whether a bridge is in Good, Fair or Poor condition "
     "(FHWA rule, 23 CFR 490.409) from its structure, traffic, age and climate, so owners can prioritise inspections.",
     eyebrow="Machine Learning and Data Analytics · Coursework 1",
     chips=["FHWA National Bridge Inventory 2025", "NOAA nClimDiv climate", "3 models compared", "Gradient boosting"])

k = st.columns(4)
k[0].metric("Bridges in the 2025 inventory", "624,193", help="Highway bridges in the FHWA National Bridge Inventory")
k[1].metric("Rated Poor", f"{(df['condition'] == 'Poor').mean():.1%}", help="Share in the app sample (6.7% nationally)")
k[2].metric("Final model macro-F1 (test)", f"{final['macro-F1']:.3f}", delta="baseline 0.221", delta_color="off")
k[3].metric("Poor bridges found (test recall)", f"{final['TPR Poor']:.0%}", help="Share of truly Poor test bridges the model flags")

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
