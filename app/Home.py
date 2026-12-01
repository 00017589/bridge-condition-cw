"""Entry point: page config, global style and the top navigation bar.

Run from the repository root:  streamlit run app/Home.py
"""
import streamlit as st

from utils import setup_page

st.set_page_config(page_title="Bridge Condition ML", page_icon="🌉", layout="wide")
setup_page()

pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/explore.py", title="Data Exploration", icon=":material/insights:"),
    st.Page("views/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
    st.Page("views/training.py", title="Training", icon=":material/model_training:"),
    st.Page("views/evaluation.py", title="Evaluation & Prediction", icon=":material/fact_check:"),
]
st.navigation(pages, position="top").run()
