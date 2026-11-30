import time

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils import CLASSES, FEATURES, RANDOM_STATE, build_preprocessor, load_data, sidebar_note

st.set_page_config(page_title="Training", page_icon="🤖", layout="wide")
st.title("🤖 Train a model")
st.markdown(
    "Choose an algorithm and its hyperparameters, train it on part of the sample, and score it on a stratified "
    "hold-out split. The notebook tunes these models with cross-validation on 80,000 bridges; here you can see "
    "how each setting changes the result."
)
df = load_data()
sidebar_note()

st.sidebar.header("Training setup")
n_rows = st.sidebar.select_slider("Bridges used", options=[5_000, 10_000, 20_000, 40_000, len(df)], value=20_000,
                                  format_func=lambda n: f"{n:,}")
algo = st.sidebar.selectbox("Algorithm", ["Histogram gradient boosting", "Random forest", "Logistic regression"])
balanced = st.sidebar.checkbox("Class weighting (balanced)", value=True,
                               help="Weights errors inversely to class frequency so the minority Poor class is not ignored.")
cw = "balanced" if balanced else None

if algo == "Logistic regression":
    C = st.sidebar.select_slider("C (inverse regularisation)", options=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
    model = LogisticRegression(C=C, max_iter=2000, class_weight=cw)
elif algo == "Random forest":
    n_est = st.sidebar.slider("Number of trees", 50, 300, 150, step=50)
    depth = st.sidebar.select_slider("Max depth", options=[5, 10, 15, 20, 25], value=20)
    leaf = st.sidebar.select_slider("Min samples per leaf", options=[1, 3, 5, 10, 20, 50], value=5)
    max_feat = st.sidebar.selectbox("Max features per split", ["sqrt", 0.3, 0.5])
    model = RandomForestClassifier(n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf, max_features=max_feat,
                                   class_weight="balanced_subsample" if balanced else None, n_jobs=-1,
                                   random_state=RANDOM_STATE)
else:
    lr = st.sidebar.select_slider("Learning rate", options=[0.01, 0.03, 0.05, 0.1, 0.2, 0.3], value=0.1)
    leaves = st.sidebar.select_slider("Max leaf nodes", options=[7, 15, 31, 63, 127], value=31)
    leaf = st.sidebar.select_slider("Min samples per leaf", options=[10, 20, 50, 100, 200], value=50)
    l2 = st.sidebar.select_slider("L2 regularisation", options=[0.0, 0.1, 1.0, 10.0], value=0.0)
    model = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=leaf,
                                           l2_regularization=l2, max_iter=500, early_stopping=True,
                                           class_weight=cw, random_state=RANDOM_STATE)

data = df if n_rows >= len(df) else df.groupby("condition", observed=True, group_keys=False).sample(
    frac=n_rows / len(df), random_state=RANDOM_STATE)
train, valid = train_test_split(data, test_size=0.25, stratify=data["condition"], random_state=RANDOM_STATE)
st.write(f"Training on **{len(train):,}** bridges, validating on **{len(valid):,}** (stratified 75/25).")

if "runs" not in st.session_state:
    st.session_state.runs = []

if st.button("🚀 Train", type="primary"):
    pipe = Pipeline([("pre", build_preprocessor()), ("model", model)])
    with st.spinner(f"Training {algo}..."):
        t0 = time.time()
        pipe.fit(train[FEATURES], train["condition"].astype(str))
        fit_s = time.time() - t0
    y = valid["condition"].astype(str)
    pred = pipe.predict(valid[FEATURES])
    train_pred = pipe.predict(train[FEATURES])
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)

    m = st.columns(5)
    m[0].metric("Macro-F1", f"{f1_score(y, pred, average='macro'):.3f}")
    m[1].metric("Balanced accuracy", f"{balanced_accuracy_score(y, pred):.3f}")
    m[2].metric("Recall Poor", f"{r[2]:.3f}")
    m[3].metric("Train macro-F1", f"{f1_score(train['condition'].astype(str), train_pred, average='macro'):.3f}",
                help="A much higher training score than validation score means overfitting.")
    m[4].metric("Fit time", f"{fit_s:.1f}s")

    c1, c2 = st.columns(2)
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=CLASSES, normalize="true") * 100, index=CLASSES, columns=CLASSES)
    c1.plotly_chart(px.imshow(cm.round(1), text_auto=True, color_continuous_scale="Blues",
                              labels={"x": "Predicted", "y": "True", "color": "% of true class"},
                              title="Confusion matrix (row-normalised)"), width="stretch")
    c2.dataframe(pd.DataFrame({"precision": p, "recall": r, "F1": f}, index=CLASSES).round(3), width="stretch")
    c2.caption("Most errors are expected between Good and Fair, which are separated by a single inspector rating point.")

    st.session_state.runs.append({"algorithm": algo, "bridges": len(train), "class weighting": balanced,
                                  "macro-F1": round(f1_score(y, pred, average="macro"), 3),
                                  "recall Poor": round(r[2], 3), "accuracy": round(accuracy_score(y, pred), 3),
                                  "fit time (s)": round(fit_s, 1)})

if st.session_state.runs:
    st.subheader("Your runs this session")
    st.dataframe(pd.DataFrame(st.session_state.runs), width="stretch")
    st.caption("Try turning class weighting off: accuracy may rise while recall on Poor collapses, which is why "
               "the notebook evaluates with macro-F1 and Poor recall rather than accuracy.")
