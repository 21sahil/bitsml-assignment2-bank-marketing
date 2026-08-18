"""
Streamlit demo app for the Machine Learning Assignment 2.

What it does (matches the 4 mandatory app features):
  a. Lets you upload a test CSV (same schema as test_data.csv)
  b. Lets you pick which of the 5 trained models to run
  c. Displays the evaluation metrics for that model on the uploaded data
  d. Shows a confusion matrix + full classification report

Run locally with:  streamlit run app.py
"""

import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

MODEL_DIR = "model"
TARGET_COL = "y"

st.set_page_config(page_title="ML Assignment 2 - Classification Demo", layout="wide")
st.title("Bank Marketing Classification — Model Comparison App")
st.caption(
    "Upload test data, pick a model, and see how it performs "
    "(Accuracy, AUC, Precision, Recall, F1, MCC + confusion matrix)."
)


@st.cache_resource
def load_artifacts():
    with open(os.path.join(MODEL_DIR, "columns.json")) as f:
        cols = json.load(f)
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))

    model_files = {
        "Logistic Regression": "Logistic_Regression.joblib",
        "Decision Tree": "Decision_Tree.joblib",
        "kNN": "kNN.joblib",
        "Naive Bayes": "Naive_Bayes.joblib",
        "Random Forest (Ensemble)": "Random_Forest_Ensemble.joblib",
    }
    models = {
        name: joblib.load(os.path.join(MODEL_DIR, fname))
        for name, fname in model_files.items()
        if os.path.exists(os.path.join(MODEL_DIR, fname))
    }
    return cols, label_encoder, models


cols, label_encoder, models = load_artifacts()

# ---- a. Dataset upload -----------------------------------------------------
st.sidebar.header("1. Upload test data")
uploaded = st.sidebar.file_uploader("Upload test_data.csv", type=["csv"])
use_sample = st.sidebar.checkbox("Use bundled test_data.csv instead", value=uploaded is None)

if uploaded is not None:
    data = pd.read_csv(uploaded)
elif use_sample and os.path.exists("test_data.csv"):
    data = pd.read_csv("test_data.csv")
else:
    st.info("Upload a CSV to get started (or check 'Use bundled test_data.csv').")
    st.stop()

st.subheader("Preview of uploaded data")
st.dataframe(data.head())

# ---- b. Model selection dropdown -------------------------------------------
st.sidebar.header("2. Choose a model")
model_name = st.sidebar.selectbox("Model", list(models.keys()))
pipe = models[model_name]

has_labels = TARGET_COL in data.columns
X = data.drop(columns=[TARGET_COL]) if has_labels else data

y_pred_encoded = pipe.predict(X)
y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)

proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None

st.subheader(f"Predictions — {model_name}")
result_df = data.copy()
result_df["Predicted_" + TARGET_COL] = y_pred_labels
st.dataframe(result_df.head(20))

# ---- c. Evaluation metrics + d. confusion matrix / report ------------------
if has_labels:
    y_true_encoded = label_encoder.transform(data[TARGET_COL])
    n_classes = len(label_encoder.classes_)
    average = "binary" if n_classes == 2 else "macro"

    auc = None
    if proba is not None:
        auc = roc_auc_score(
            y_true_encoded,
            proba[:, 1] if n_classes == 2 else proba,
            multi_class="ovr",
        )

    metrics = {
        "Accuracy": accuracy_score(y_true_encoded, y_pred_encoded),
        "AUC": auc,
        "Precision": precision_score(y_true_encoded, y_pred_encoded, average=average, zero_division=0),
        "Recall": recall_score(y_true_encoded, y_pred_encoded, average=average, zero_division=0),
        "F1": f1_score(y_true_encoded, y_pred_encoded, average=average, zero_division=0),
        "MCC": matthews_corrcoef(y_true_encoded, y_pred_encoded),
    }

    st.subheader("Evaluation metrics")
    metric_cols = st.columns(len(metrics))
    for col, (k, v) in zip(metric_cols, metrics.items()):
        col.metric(k, f"{v:.3f}" if v is not None else "N/A")

    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots(figsize=(4, 4))
    cm = confusion_matrix(y_true_encoded, y_pred_encoded)
    ConfusionMatrixDisplay(cm, display_labels=label_encoder.classes_).plot(ax=ax, cmap="Blues", colorbar=False)
    st.pyplot(fig)

    st.subheader("Classification Report")
    report = classification_report(
        y_true_encoded, y_pred_encoded, target_names=label_encoder.classes_.astype(str), output_dict=True
    )
    st.dataframe(pd.DataFrame(report).transpose())
else:
    st.warning(
        f"No '{TARGET_COL}' column found in the uploaded file, so metrics/confusion "
        "matrix can't be computed — showing predictions only."
    )

# ---- Bonus: compare all models side by side --------------------------------
if has_labels:
    st.subheader("All models on this data (for reference)")
    all_rows = []
    for name, m in models.items():
        yp = m.predict(X)
        pr = m.predict_proba(X) if hasattr(m, "predict_proba") else None
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_true_encoded, yp),
            "AUC": roc_auc_score(y_true_encoded, pr[:, 1] if n_classes == 2 else pr, multi_class="ovr")
            if pr is not None
            else None,
            "Precision": precision_score(y_true_encoded, yp, average=average, zero_division=0),
            "Recall": recall_score(y_true_encoded, yp, average=average, zero_division=0),
            "F1": f1_score(y_true_encoded, yp, average=average, zero_division=0),
            "MCC": matthews_corrcoef(y_true_encoded, yp),
        }
        all_rows.append(row)
    st.dataframe(pd.DataFrame(all_rows).set_index("Model").style.format("{:.3f}"))
