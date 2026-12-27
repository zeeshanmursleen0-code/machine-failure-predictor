# Machine Failure Predictor

PySquad, Project 3: PyTorch + MLflow.
---

## 👨‍💻 Made by PySquad.

- Mian Abdullah Tariq
- Zeeshan Mursleen
- Muhammad Dayan

*BS Artificial Intelligence — Group Project 3*

Estimates whether a machine's sensor readings indicate a failure.

## Data
AI4I 2020 Predictive Maintenance Dataset (S. Matzka), UCI Machine Learning Repository,
CC BY 4.0. The data is synthetic.
https://archive.ics.uci.edu/dataset/601

Put the file at `data/ai4i2020.csv`.

## Run
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python -m src.data_prep
    python -m src.tune
    python -m src.predict
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Then open `web/index.html`.

## Method
- 70/15/15 stratified split; scaler fitted on training data only
- Network 10 -> hidden1 -> hidden2 -> 1 with dropout
- Weighted `BCEWithLogitsLoss` because failures are rare
- 30 Optuna trials, judged by validation PR-AUC
- Early stopping on validation loss
- Alert threshold chosen on validation data (F2 score); test set used once

## Limits
Synthetic data with no machine history, so it detects risky conditions and cannot say
when a machine will fail. The web scores are risk scores, not calibrated probabilities.
