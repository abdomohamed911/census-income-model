import json
from pathlib import Path

import joblib

from src.data import load_dataset, split_xy

ROOT = Path(__file__).resolve().parent.parent


def test_metrics_beat_a_sanity_threshold():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert metrics["test"]["roc_auc"] > 0.85
    assert metrics["test"]["accuracy"] > 0.80
    assert metrics["dataset"]["test_rows"] == 16281


def test_model_scores_a_person_with_a_probability():
    model = joblib.load(ROOT / "artifacts" / "model.joblib")
    _, test = load_dataset()
    features, _ = split_xy(test.iloc[:50])
    probabilities = model.predict_proba(features)[:, 1]
    assert probabilities.shape == (50,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert probabilities.std() > 0
