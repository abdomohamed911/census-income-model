# Census income model: pandas and scikit-learn

Predicting whether a person earns more than 50K a year from the UCI Adult census data, in
Python. The work is the ordinary data path: clean the raw census files, build features,
compare two models with cross-validation, then report honest numbers on a held-out split.

## Results

The dataset ships its own split, so `adult.data` (32,561 rows) is used for training and
`adult.test` (16,281 rows) is scored once, at the end. Model choice comes from 5-fold
stratified cross-validation on the training rows only.

| Model | CV ROC AUC (5-fold) |
| --- | --- |
| Logistic regression | 0.9074 ± 0.0035 |
| Histogram gradient boosting (chosen) | **0.9262 ± 0.0028** |

Held-out test split, 16,281 rows, threshold 0.5:

| Metric | Value |
| --- | --- |
| ROC AUC | 0.9266 |
| Average precision | 0.8246 |
| Accuracy | 0.8733 |
| Precision | 0.7767 |
| Recall | 0.6511 |
| F1 | 0.7083 |
| Brier score | 0.0882 |

Confusion matrix: 11,715 true negatives, 720 false positives, 1,342 false negatives, 2,504
true positives. The positive class is 24% of the data, which is why average precision and
recall matter more than accuracy here.

Every number above is written by `scripts/train.py` into `reports/metrics.json`; none of it is
typed by hand. Training takes about 11 seconds on one vCPU.

## Data cleaning and features

The raw files have no header, a space after every comma, `?` for missing values, and the test
labels end with a full stop (`<=50K.`). `src/data.py` fixes all four.

Twelve input features go into the model: age, education level (numeric), capital gain, capital
loss, hours per week, a flag for any capital gain, plus workclass, education, marital status,
occupation, native country and an hours-per-week band. One-hot encoding expands them to 77
columns.

Four columns are left out on purpose:

- `fnlwgt` is a census sampling weight, not something about a person.
- `sex` and `race` are protected attributes. A model trained on them learns 1994 pay gaps
  rather than qualifications, so the score is not allowed to use them.
- `relationship` encodes sex again through Husband/Wife, so it goes too.

## Live demo

<https://census-income-model.onrender.com>

The page lets you describe one person and returns the model's probability. It is a model
output on a 1994 sample, not advice about a real person.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/train.py            # writes artifacts/model.joblib and reports/metrics.json
uvicorn app.main:app --reload      # http://127.0.0.1:8000
```

## Tests

```bash
python -m pytest -q      # 10 tests
```

They cover the cleaning (split sizes, no `?` left, labels normalised, protected columns
absent), the preprocessor (dense, no NaN, expected width), the saved model (metrics above a
sanity floor, probabilities in range and not constant) and the HTTP routes.

## Data and licence

UCI Machine Learning Repository, Adult dataset (census income), extracted from the 1994
Census by Barry Becker and donated by Ronny Kohavi. The files are committed under
`data/raw/` so training is reproducible offline; `data/raw/adult.names` carries the original
description.

## Limits

- The data is from 1994. The output describes that sample, not today's labour market.
- This is a benchmark dataset with known fairness problems around sex, race and
  native country. Excluding the protected columns reduces but does not remove that; the
  remaining features are correlated with them.
- Recall at the default threshold is 0.65, so a third of the people who do earn over 50K are
  labelled below it.
