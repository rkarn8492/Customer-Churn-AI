"""Train, evaluate and save the churn model.

Run from the project root:  python -m src.train
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import NUM_COLS, PROJECT_ROOT, load_clean, split

MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
THRESHOLD = 0.50


def build_pipeline(feature_cols) -> Pipeline:
    """Preprocessing + balanced Logistic Regression (the chosen model)."""
    cat_cols = [c for c in feature_cols if c not in NUM_COLS]
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([
        ("prep", preprocess),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def threshold_table(model, X_train, y_train, thresholds=None) -> pd.DataFrame:
    """Out-of-fold precision/recall/F1 per threshold (training data only)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thresholds = np.arange(0.30, 0.71, 0.05) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        p = (oof >= t).astype(int)
        rows.append({
            "threshold": round(float(t), 2),
            "precision": round(precision_score(y_train, p), 3),
            "recall": round(recall_score(y_train, p), 3),
            "f1": round(f1_score(y_train, p), 3),
        })
    return pd.DataFrame(rows)


def main(save: bool = True):
    df = load_clean()
    X_train, X_test, y_train, y_test = split(df)
    model = build_pipeline(X_train.columns).fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    print(f"Train {X_train.shape}, test {X_test.shape}")
    print(classification_report(y_test, pred))
    print("Test ROC-AUC:", round(roc_auc_score(y_test, proba), 3))
    print("\nThreshold table (out-of-fold, training data):")
    print(threshold_table(build_pipeline(X_train.columns), X_train, y_train).to_string(index=False))

    if save:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        print("\nSaved:", MODEL_PATH)
    return model


if __name__ == "__main__":
    main()
