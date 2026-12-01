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

from utils import kpi, CLASSES, FEATURES, RANDOM_STATE, build_preprocessor, card_header, footer, hero, load_data

df = load_data()
hero("Train a model",
     "Choose an algorithm and its hyperparameters, train it on part of the sample and score it on a stratified "
     "hold-out split. The notebook tunes these models with cross-validation on 80,000 bridges; here you can see "
     "how each setting changes the result.",
     eyebrow="Training")

left, right = st.columns([1, 2.6], gap="medium")
with left, st.container(key="card_train_settings"):
    card_header("Training setup")
    algo = st.selectbox("Algorithm", ["Histogram gradient boosting", "Random forest", "Logistic regression"])
    n_rows = st.select_slider("Bridges used", options=[5_000, 10_000, 20_000, 40_000, len(df)], value=20_000,
                              format_func=lambda n: f"{n:,}")
    balanced = st.toggle("Class weighting (balanced)", value=True,
                         help="Weights errors inversely to class frequency so the minority Poor class is not ignored.")
    cw = "balanced" if balanced else None
    st.markdown("**Hyperparameters**")
    if algo == "Logistic regression":
        C = st.select_slider("C (inverse regularisation)", options=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
        model = LogisticRegression(C=C, max_iter=2000, class_weight=cw)
    elif algo == "Random forest":
        n_est = st.slider("Number of trees", 50, 300, 150, step=50)
        depth = st.select_slider("Max depth", options=[5, 10, 15, 20, 25], value=20)
        leaf = st.select_slider("Min samples per leaf", options=[1, 3, 5, 10, 20, 50], value=5)
        max_feat = st.selectbox("Max features per split", ["sqrt", 0.3, 0.5])
        model = RandomForestClassifier(n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf, max_features=max_feat,
                                       class_weight="balanced_subsample" if balanced else None, n_jobs=-1,
                                       random_state=RANDOM_STATE)
    else:
        lr = st.select_slider("Learning rate", options=[0.01, 0.03, 0.05, 0.1, 0.2, 0.3], value=0.1)
        leaves = st.select_slider("Max leaf nodes", options=[7, 15, 31, 63, 127], value=31)
        leaf = st.select_slider("Min samples per leaf", options=[10, 20, 50, 100, 200], value=50)
        l2 = st.select_slider("L2 regularisation", options=[0.0, 0.1, 1.0, 10.0], value=0.0)
        model = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=leaf,
                                               l2_regularization=l2, max_iter=500, early_stopping=True,
                                               class_weight=cw, random_state=RANDOM_STATE)
    go = st.button("Train model", type="primary", icon=":material/rocket_launch:", width="stretch")

data = df if n_rows >= len(df) else df.groupby("condition", observed=True, group_keys=False).sample(
    frac=n_rows / len(df), random_state=RANDOM_STATE)
train, valid = train_test_split(data, test_size=0.25, stratify=data["condition"], random_state=RANDOM_STATE)

if "runs" not in st.session_state:
    st.session_state.runs = []

with right:
    st.caption(f"Training on **{len(train):,}** bridges, validating on **{len(valid):,}** (stratified 75/25).")
    if go:
        pipe = Pipeline([("pre", build_preprocessor()), ("model", model)])
        with st.spinner(f"Training {algo}..."):
            t0 = time.time()
            pipe.fit(train[FEATURES], train["condition"].astype(str))
            fit_s = time.time() - t0
        y = valid["condition"].astype(str)
        pred = pipe.predict(valid[FEATURES])
        train_f1 = f1_score(train["condition"].astype(str), pipe.predict(train[FEATURES]), average="macro")
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
        macro = f1_score(y, pred, average="macro")
        st.session_state.last = dict(algo=algo, macro=macro, bal=balanced_accuracy_score(y, pred), rpoor=r[2],
                                     train_f1=train_f1, fit_s=fit_s, p=p, r=r, f=f,
                                     cm=confusion_matrix(y, pred, labels=CLASSES, normalize="true") * 100)
        st.session_state.runs.append({"algorithm": algo, "bridges": len(train), "class weighting": balanced,
                                      "macro-F1": round(macro, 3), "recall Poor": round(r[2], 3),
                                      "accuracy": round(accuracy_score(y, pred), 3), "fit time (s)": round(fit_s, 1)})

    last = st.session_state.get("last")
    if last is None:
        with st.container(key="card_train_empty"):
            card_header("No model trained yet", "Pick settings on the left and press <b>Train model</b>.")
            st.markdown("Tip: start with the defaults, then turn class weighting off and compare the recall on Poor.")
    else:
        m = st.columns(5)
        kpi(m[0], "Overall score (macro-F1)", f"{last['macro']:.3f}", "Validation split",
            "Average F1 over Good, Fair and Poor, each class counting equally (1.0 = perfect), on the 25% of the "
            "selected bridges held out from training.")
        kpi(m[1], "Balanced accuracy", f"{last['bal']:.3f}", "Validation split",
            "Average of the recall of the three classes; 0.333 is what random guessing would get.")
        kpi(m[2], "Poor bridges caught", f"{last['rpoor']:.1%}", "Validation split",
            "Of the validation bridges that inspectors rated Poor, the share this model flags as Poor (recall).")
        kpi(m[3], "Score on training data", f"{last['train_f1']:.3f}", f"gap {last['train_f1'] - last['macro']:+.3f}",
            "Macro-F1 on the bridges the model was trained on. A much higher value than the validation score means "
            "the model memorises the training data (overfitting).")
        kpi(m[4], "Training time", f"{last['fit_s']:.1f} s", f"{last['algo'].split()[0].lower()} model",
            "Time taken to fit the model on this machine.")
        c1, c2 = st.columns(2)
        with c1, st.container(key="card_train_cm"):
            card_header("Confusion matrix", f"{last['algo']} · row-normalised (%)")
            cm = pd.DataFrame(last["cm"], index=CLASSES, columns=CLASSES)
            fig = px.imshow(cm.round(1), text_auto=True, color_continuous_scale="Blues",
                            labels={"x": "Predicted", "y": "True", "color": "%"})
            fig.update_layout(height=320)
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        with c2, st.container(key="card_train_cls"):
            card_header("Per-class scores", "Validation split")
            st.dataframe(pd.DataFrame({"precision": last["p"], "recall": last["r"], "F1": last["f"]}, index=CLASSES).round(3),
                         width="stretch")
            st.caption("Most errors are expected between Good and Fair, which are separated by a single inspector rating point.")

    if st.session_state.runs:
        with st.container(key="card_runs"):
            card_header("Your runs this session", "Compare settings side by side")
            st.dataframe(pd.DataFrame(st.session_state.runs), width="stretch")
            st.caption("Turning class weighting off may raise accuracy while recall on Poor collapses, which is why "
                       "the notebook evaluates with macro-F1 and Poor recall rather than accuracy.")
footer()
