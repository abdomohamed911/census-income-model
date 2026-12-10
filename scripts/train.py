"""Train both candidates, choose by cross-validation, then score the held-out split."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.data import EXCLUDED, load_dataset, split_xy
from src.pipeline import SEED, candidates

ARTIFACTS = Path("artifacts")
REPORTS = Path("reports")


def main() -> None:
    train, test = load_dataset()
    x_train, y_train = split_xy(train)
    x_test, y_test = split_xy(test)

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    for name, pipeline in candidates().items():
        scores = cross_val_score(pipeline, x_train, y_train, cv=folds, scoring="roc_auc", n_jobs=1)
        cv_results[name] = {
            "cv_roc_auc_mean": round(float(scores.mean()), 4),
            "cv_roc_auc_std": round(float(scores.std()), 4),
            "folds": [round(float(s), 4) for s in scores],
        }
        print(f"{name}: CV ROC AUC {scores.mean():.4f} +- {scores.std():.4f}")

    best_name = max(cv_results, key=lambda n: cv_results[n]["cv_roc_auc_mean"])
    best = candidates()[best_name]
    best.fit(x_train, y_train)
    print(f"chosen model: {best_name}")

    probabilities = best.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()

    metrics = {
        "model": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "UCI Adult (census income)",
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "positive_rate_train": round(float(y_train.mean()), 4),
            "positive_rate_test": round(float(y_test.mean()), 4),
            "features": list(x_train.columns),
            "excluded_columns": EXCLUDED,
        },
        "cross_validation": cv_results,
        "test": {
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
            "average_precision": round(float(average_precision_score(y_test, probabilities)), 4),
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "precision": round(float(precision_score(y_test, predictions)), 4),
            "recall": round(float(recall_score(y_test, predictions)), 4),
            "f1": round(float(f1_score(y_test, predictions)), 4),
            "brier": round(float(brier_score_loss(y_test, probabilities)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "threshold": 0.5,
        },
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
    }

    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump(best, ARTIFACTS / "model.joblib")
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    main()
