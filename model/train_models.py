"""
train_models.py
----------------
Trains 5 classification models on the UCI Bank Marketing dataset,
evaluates each on a held-out test split, and saves:
  - one fitted pipeline per model  -> model/<name>.joblib
  - the list of feature/target columns -> model/columns.json
  - a comparison table of metrics  -> model/comparison_table.csv
  - the held-out test split (untouched, original feature values) -> ../test_data.csv
    (this is what you upload into the Streamlit app / submit as test_data.csv)

WHY a Pipeline?
  Each saved model bundles its own preprocessing (encoding + scaling).
  That means the Streamlit app can hand a RAW uploaded CSV straight to
  `pipeline.predict(raw_df)` without re-implementing preprocessing logic
  in two places (train script vs app) and risking them drifting apart.

Run this from the project-folder root:
    python model/train_models.py --data bank-full.csv
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

TARGET_COL = "y"


def load_data(path: str) -> pd.DataFrame:
    # UCI bank-full.csv / bank-additional-full.csv are semicolon separated
    # and wrap string values in quotes -> read_csv handles both automatically.
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip().strip('"') for c in df.columns]
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "kNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Random Forest (Ensemble)": RandomForestClassifier(
            n_estimators=200, random_state=42
        ),
    }


def evaluate(y_true, y_pred, y_proba, average: str) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_proba, multi_class="ovr")
        if y_proba is not None
        else np.nan,
        "Precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "F1": f1_score(y_true, y_pred, average=average, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to raw dataset CSV")
    parser.add_argument("--out_dir", default="model", help="Where to save models")
    parser.add_argument(
        "--test_csv_out", default="test_data.csv",
        help="Where to save held-out test split (relative to the current working "
        "directory — run this script from the project root, e.g. "
        "`python model/train_models.py --data bank-full.csv`)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = load_data(args.data)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

    X = df.drop(columns=[TARGET_COL])
    y_raw = df[TARGET_COL]

    # Encode target to 0/1 (or 0..k-1 for multi-class) and remember the mapping
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    n_classes = len(label_encoder.classes_)
    average = "binary" if n_classes == 2 else "macro"

    X_train, X_test, y_train, y_test, y_train_raw, y_test_raw = train_test_split(
        X, y, y_raw, test_size=0.2, random_state=42, stratify=y
    )

    # Save the untouched test split (raw feature values + original label)
    # This is the file you submit as test_data.csv and upload into the Streamlit app.
    test_df_out = X_test.copy()
    test_df_out[TARGET_COL] = y_test_raw.values
    os.makedirs(os.path.dirname(os.path.abspath(args.test_csv_out)), exist_ok=True)
    test_df_out.to_csv(args.test_csv_out, index=False)
    print(f"Saved held-out test split -> {args.test_csv_out} ({test_df_out.shape[0]} rows)")

    results = []
    for name, clf in get_models().items():
        preprocessor = build_preprocessor(X_train)
        pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(X_test)
            y_proba = proba[:, 1] if n_classes == 2 else proba
        else:
            y_proba = None

        metrics = evaluate(y_test, y_pred, y_proba, average)
        metrics["Model"] = name
        results.append(metrics)
        print(f"{name:28s} -> " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items() if k != "Model"))

        model_path = os.path.join(args.out_dir, name.replace(" ", "_").replace("(", "").replace(")", "") + ".joblib")
        # compress=3: Random Forest / kNN pipelines can otherwise land in the
        # 50-100MB+ range, which GitHub blocks (100MB hard limit) or warns on
        # (50MB). Compression shrinks the Random Forest file from ~115MB to ~20MB.
        joblib.dump(pipe, model_path, compress=3)
        print(f"  saved -> {model_path} ({os.path.getsize(model_path) / 1e6:.1f} MB)")

    # Save label encoder + column info so the Streamlit app can reproduce everything
    joblib.dump(label_encoder, os.path.join(args.out_dir, "label_encoder.joblib"))
    with open(os.path.join(args.out_dir, "columns.json"), "w") as f:
        json.dump({"feature_columns": X.columns.tolist(), "target_column": TARGET_COL}, f, indent=2)

    comparison_df = pd.DataFrame(results)[
        ["Model", "Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    ]
    comparison_df.to_csv(os.path.join(args.out_dir, "comparison_table.csv"), index=False)
    print("\nComparison table:\n", comparison_df.to_string(index=False))
    print(f"\nSaved models + comparison table into '{args.out_dir}/'")


if __name__ == "__main__":
    main()
