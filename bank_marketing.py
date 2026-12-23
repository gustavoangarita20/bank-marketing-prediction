"""Predict whether a bank client will subscribe to a term deposit.

Data: UCI Bank Marketing (bank-full.csv), https://archive.ics.uci.edu/dataset/222
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "bank-full.csv"
OUT = ROOT / "results"


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA, sep=";")
    y = df.pop("y").map({"yes": 1, "no": 0})
    # Call duration is only known after the call ends, so using it would leak the answer.
    X = df.drop(columns="duration")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, stratify=y, random_state=42)

    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numeric = X.select_dtypes(include="number").columns.tolist()
    models = {
        "Baseline (always 'no')": DummyClassifier(strategy="most_frequent"),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Naive Bayes": GaussianNB(),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    fig, ax = plt.subplots(figsize=(7, 6))

    for name, model in models.items():
        # Preprocessing is inside the pipeline so it is learned from training data only.
        prep = ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ])
        pipe = Pipeline([("prep", prep), ("model", model)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=folds, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, prob),
            "cv_roc_auc": cv_auc,
        })
        RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=ax)
        cm = ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["no", "yes"])
        cm.ax_.set_title(name)
        slug = name.split(" (")[0].lower().replace(" ", "_")
        cm.figure_.savefig(OUT / f"confusion_{slug}.png", dpi=150, bbox_inches="tight")
        plt.close(cm.figure_)

    ax.set_title("ROC curves (test set)")
    fig.savefig(OUT / "roc_curves.png", dpi=150, bbox_inches="tight")
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT / "metrics.csv", index=False)
    print(f"{len(df):,} records, {y.mean():.1%} subscribed\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
