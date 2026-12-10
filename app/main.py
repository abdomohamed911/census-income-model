"""A small form that scores one person with the trained model."""
from __future__ import annotations

import html
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse

from src.data import load_dataset

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "artifacts" / "model.joblib"
METRICS = ROOT / "reports" / "metrics.json"

app = FastAPI(title="Census income model")

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Will this person earn over 50K?</title>
<style>
  :root {{ color-scheme: light dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 20px 16px 48px; background: #f6f7f9; color: #14161a;
         font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  main {{ max-width: 680px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  p.lede {{ margin: 0 0 18px; color: #555c68; }}
  form {{ background: #fff; border: 1px solid #e2e6ec; border-radius: 12px; padding: 16px; }}
  label {{ display: block; font-size: 13px; font-weight: 600; color: #3d4450; margin: 0 0 4px; }}
  .row {{ margin: 0 0 14px; }}
  input, select {{ width: 100%; padding: 11px 12px; font-size: 16px; border: 1px solid #c8cdd6;
                   border-radius: 9px; background: #fff; color: inherit; }}
  .grid {{ display: grid; gap: 12px; grid-template-columns: 1fr 1fr; }}
  button {{ width: 100%; margin-top: 6px; padding: 13px; font-size: 16px; font-weight: 600; border: 0;
            border-radius: 10px; background: #1f6feb; color: #fff; }}
  .result {{ background: #fff; border: 1px solid #e2e6ec; border-left: 4px solid #1f6feb;
             border-radius: 12px; padding: 16px; margin: 0 0 14px; }}
  .result .prob {{ font-size: 30px; font-weight: 700; margin: 4px 0 2px; }}
  .label {{ font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: #6b7280; }}
  .note {{ font-size: 13px; color: #6b7280; margin: 16px 0 0; }}
</style>
</head>
<body>
<main>
  <h1>Will this person earn over 50K a year?</h1>
  <p class="lede">A gradient boosting or logistic regression model trained on the UCI Adult census data
  answers for one made-up person you describe below. The number is the model's probability, not a fact.</p>
  {result}
  <form method="post" action="/predict">
    <div class="grid">
      <div class="row"><label for="age">Age</label><input id="age" name="age" type="number" min="17" max="90" value="{age}" required></div>
      <div class="row"><label for="hours_week">Hours per week</label><input id="hours_week" name="hours_week" type="number" min="1" max="99" value="{hours_week}" required></div>
    </div>
    <div class="row"><label for="education">Education</label><select id="education" name="education">{education}</select></div>
    <div class="row"><label for="occupation">Occupation</label><select id="occupation" name="occupation">{occupation}</select></div>
    <div class="row"><label for="marital_status">Marital status</label><select id="marital_status" name="marital_status">{marital_status}</select></div>
    <div class="row"><label for="workclass">Workclass</label><select id="workclass" name="workclass">{workclass}</select></div>
    <div class="grid">
      <div class="row"><label for="capital_gain">Capital gain</label><input id="capital_gain" name="capital_gain" type="number" min="0" max="99999" value="{capital_gain}" required></div>
      <div class="row"><label for="capital_loss">Capital loss</label><input id="capital_loss" name="capital_loss" type="number" min="0" max="99999" value="{capital_loss}" required></div>
    </div>
    <button type="submit">Score this person</button>
  </form>
  <p class="note">{note}</p>
</main>
</body>
</html>
"""


@lru_cache(maxsize=1)
def model():
    return joblib.load(MODEL)


@lru_cache(maxsize=1)
def metrics() -> dict:
    return json.loads(METRICS.read_text())


@lru_cache(maxsize=1)
def choices() -> dict[str, list[str]]:
    train, _ = load_dataset()
    education = (
        train[["education", "education_num"]]
        .drop_duplicates()
        .sort_values("education_num")
        .itertuples(index=False)
    )
    return {
        "education": [f"{row.education}|{row.education_num}" for row in education],
        "occupation": sorted(train["occupation"].dropna().unique()),
        "marital_status": sorted(train["marital_status"].dropna().unique()),
        "workclass": sorted(train["workclass"].dropna().unique()),
        "native_country": sorted(train["native_country"].dropna().unique()),
    }


def options(name: str, selected: str) -> str:
    return "".join(
        f'<option value="{html.escape(value, quote=True)}"'
        f'{" selected" if value == selected else ""}>{html.escape(value.split("|")[0])}</option>'
        for value in choices()[name]
    )


def page(result: str = "", values: dict | None = None) -> str:
    values = values or {
        "age": 35,
        "hours_week": 40,
        "capital_gain": 0,
        "capital_loss": 0,
        "education": "Bachelors|13",
        "occupation": "Exec-managerial",
        "marital_status": "Married-civ-spouse",
        "workclass": "Private",
    }
    test = metrics()["test"]
    note = (
        f"Model: {html.escape(metrics()['model'].replace('_', ' '))}, "
        f"ROC AUC {test['roc_auc']:.3f} and accuracy {test['accuracy']:.3f} on "
        f"{metrics()['dataset']['test_rows']:,} held-out rows it never saw. Sex, race and relationship "
        "are left out of the features on purpose, so the score is not driven by protected attributes. "
        "The data is a 1994 census sample, so the output describes that decade, not today."
    )
    return PAGE.format(
        result=result,
        note=note,
        age=values["age"],
        hours_week=values["hours_week"],
        capital_gain=values["capital_gain"],
        capital_loss=values["capital_loss"],
        education=options("education", values["education"]),
        occupation=options("occupation", values["occupation"]),
        marital_status=options("marital_status", values["marital_status"]),
        workclass=options("workclass", values["workclass"]),
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return page()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": metrics()["model"]}


@app.post("/predict", response_class=HTMLResponse)
def predict(
    age: int = Form(...),
    hours_week: int = Form(...),
    education: str = Form(...),
    occupation: str = Form(...),
    marital_status: str = Form(...),
    workclass: str = Form(...),
    capital_gain: int = Form(...),
    capital_loss: int = Form(...),
) -> str:
    education_name, education_num = education.split("|")
    person = pd.DataFrame(
        [
            {
                "age": age,
                "education_num": int(education_num),
                "capital_gain": capital_gain,
                "capital_loss": capital_loss,
                "hours_week": hours_week,
                "workclass": workclass,
                "education": education_name,
                "marital_status": marital_status,
                "occupation": occupation,
                "native_country": "United-States",
            }
        ]
    )
    person["has_capital_gain"] = int(capital_gain > 0)
    hours = hours_week
    person["hours_band"] = (
        "part_time" if hours <= 24 else "short_week" if hours <= 34 else "full_time" if hours <= 40
        else "long_week" if hours <= 49 else "very_long"
    )
    probability = float(model().predict_proba(person)[0, 1])
    verdict = "over 50K" if probability >= 0.5 else "50K or less"
    result = (
        '<section class="result">'
        f'<p class="label">Model says</p>'
        f'<p class="prob">{probability * 100:.1f}%</p>'
        f'<p>chance of earning more than 50K, so this person is scored as <strong>{verdict}</strong>.</p>'
        "</section>"
    )
    return page(
        result,
        {
            "age": age,
            "hours_week": hours_week,
            "capital_gain": capital_gain,
            "capital_loss": capital_loss,
            "education": education,
            "occupation": occupation,
            "marital_status": marital_status,
            "workclass": workclass,
        },
    )
