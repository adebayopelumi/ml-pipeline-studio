# ML Pipeline Studio

**Train, explain and use machine-learning models — no code needed.**

[![CI](https://github.com/adebayopelumi/ml-pipeline-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/adebayopelumi/ml-pipeline-studio/actions/workflows/ci.yml)

A full-stack Python application that turns any CSV file into a tuned, explainable machine-learning model, with a guided web interface, a REST API and production tooling.

![The Results page: model comparison, scores and the current model](docs/images/results.jpg)

| 14 | 3 | 9 | 0.843 |
|:--:|:--:|:--:|:--:|
| algorithms, ready to train | problem types, detected automatically | evaluation metrics, explained in plain English | ROC AUC on the demo churn dataset |

---

## Why it exists

**The challenge.** Teams often have valuable data in CSV files but no fast, repeatable way to turn it into a model. Notebooks are hard to share, and black-box predictions are hard to act on.

**What it does.** ML Pipeline Studio handles data checks, training, tuning, evaluation, explanation and prediction in a web app anyone can use, plus a REST API so other systems can use the models too.

**The outcome.** On a public telecom dataset of 7,043 customers, the app trained and tuned a churn model in under a minute, reaching **80.8% accuracy** and **0.843 ROC AUC**, and showed exactly which factors drive churn.

---

## How it works

A guided five-step pipeline, laid out as a numbered checklist with sensible defaults at every stage. A first model takes minutes, and an expert still has full control.

1. **Data** — upload a CSV or point to a file. The data is validated and cleaned automatically.
2. **Target** — pick the column to predict. The problem type (binary, multiclass or regression) is detected for you.
3. **Train** — let the app pick an algorithm or choose from 14, then tune it with Optuna, set hyperparameters by hand, or use the defaults.
4. **Evaluate** — scores, charts and SHAP explanations, each described in plain English.
5. **Predict** — score one record in a form or a whole CSV file, then download the results.

A progress bar along the bottom of the app tracks every stage and shows the current model's headline score.

---

## A walk through the app

The screenshots below come from a demo run on the public telecom churn dataset (7,043 customers, 20 columns).

### Train

![The Train page after a run](docs/images/train.jpg)

- Detected the task automatically: binary classification (will this customer leave?).
- Auto-picked **XGBoost** and tuned it with **Optuna over 20 trials**. Any of the 14 algorithms can be chosen and tuned by hand instead.
- Trained a **Random Forest** on the same data for a head-to-head comparison.
- Logged every run to **MLflow** and listed it under Recent runs, with the latest scores always visible in the side panel.

### Evaluate

Every score comes with a plain-English explanation, so non-specialists understand what the model gets right and where it struggles. The tuned XGBoost model beat the Random Forest baseline on all five metrics: accuracy, precision, recall, F1 and ROC AUC.

| SHAP: what drives each prediction | ROC curve: AUC 0.843 | Confusion matrix |
|:--:|:--:|:--:|
| ![SHAP beeswarm chart](docs/images/shap-beeswarm.jpg) | ![ROC curve](docs/images/roc-curve.jpg) | ![Confusion matrix](docs/images/confusion-matrix.jpg) |
| Each dot is a customer. Short tenure and month-to-month contracts push churn risk up the most. | The model ranks a customer who leaves above one who stays 84% of the time. | Hits and misses on held-out customers, with each cell explained and a better decision threshold suggested. |

Results also include feature importances, a precision-recall curve, per-class scores, a metric history chart and an **Excel report** export.

### Predict

| Why this prediction? | The result |
|:--:|:--:|
| ![SHAP explanation for one prediction](docs/images/prediction-explained.jpg) | ![Prediction, confidence and risk gauge](docs/images/prediction-result.jpg) |

- Every prediction is explained. This new month-to-month, fiber-optic customer gets a **76% churn risk**, flagged **High**, driven mostly by very short tenure and the contract type.
- The input form is built automatically from the training data.
- **Batch mode** scores a whole CSV file and returns a downloadable result.

### On any device

![Login screen and the app on a phone](docs/images/mobile-and-login.jpg)

Secure login, an admin page to manage users, and a responsive layout that works on desktop, tablet and phone.

---

## Features

- **Automatic problem detection** — binary, multiclass or regression, picked from the target column.
- **14 algorithms** — Random Forest, Logistic Regression, Gradient Boosting, XGBoost, LightGBM and SVM for classification; Random Forest, Linear, Ridge, Lasso, Gradient Boosting, XGBoost, LightGBM and SVR for regression.
- **Hyperparameter tuning** — Optuna auto-tuning, full manual control, or sensible defaults.
- **Model comparison** — train a second algorithm and compare every metric side by side.
- **Explainable AI** — SHAP charts for the whole model and for each individual prediction, plus plain-English explanations of every score.
- **9 evaluation metrics** — accuracy, precision, recall, F1 and ROC AUC for classification; RMSE, MAE, R² and MAPE for regression.
- **Single and batch prediction** — score one record in a form or a whole CSV file at once.
- **Secure and multi-user** — login with hashed passwords, admin user management and a private workspace per user.
- **Production tooling** — FastAPI service, MLflow tracking and model registry, drift checks, Docker and CI.

---

## Under the hood

| Layer | What's in it |
|---|---|
| **Interfaces** | Streamlit web app (Train · Results · Predict · Admin) with login and a private workspace per user. FastAPI REST service for predictions, training and model info. |
| **Core ML library** (`src/`) | **Data:** loading, validation, cleaning and a scikit-learn preprocessing pipeline. **Modeling:** problem detection, algorithm registry, Optuna tuning, training and evaluation. **Explainability:** SHAP values for global importance and individual predictions. **Monitoring:** Kolmogorov–Smirnov drift tests, performance alerts and prediction logs. |
| **Storage & tracking** | Saved model and preprocessing pipeline per user. MLflow experiment tracking and a model registry with a production alias. YAML config for paths, splits and tracking. |
| **Delivery** | Dockerfile and docker-compose for one-command setup. GitHub Actions CI that lints with ruff and runs the test suite on every push. Runs on Streamlit Cloud with secrets kept out of the code. Makefile shortcuts to train, tune, serve, test and open MLflow. |

| Folder | Contents |
|---|---|
| `app/` | Streamlit app: `main.py`, the shared visual theme, and one module per page |
| `src/data/` | Loading, cleaning, validation and preprocessing |
| `src/core/` | Problem detection, algorithm registry and metrics |
| `src/models/` | Training, tuning, evaluation, prediction and the MLflow registry |
| `src/explainability/` | SHAP explanations |
| `src/monitoring/` | Drift detection and prediction logging |
| `src/api/` | FastAPI service |
| `configs/` | Pipeline settings (`config.yaml`) |
| `tests/` | Test suite |

---

## Getting started

Requires Python 3.11 or newer.

Clone the repo and install dependencies:

```bash
git clone https://github.com/adebayopelumi/ml-pipeline-studio.git
cd ml-pipeline-studio
pip install -r requirements.txt
```

Copy the example login config, then set your own users and cookie key in it (plain-text passwords are hashed automatically):

```bash
cp config/auth_config.example.yaml config/auth_config.yaml
```

Run the app, then open http://localhost:8501:

```bash
streamlit run app/main.py
```

### Other ways to run it

| Task | Command |
|---|---|
| Start the REST API (docs at http://localhost:8000/docs) | `make serve` |
| Open the MLflow tracking UI | `make mlflow-ui` |
| Run the tests | `make test` |
| Lint | `make lint` |
| Run the app in Docker | `docker compose up --build` |

### REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service and model status |
| `GET` | `/model-info` | Details of the loaded model |
| `POST` | `/predict` | Score one record |
| `POST` | `/predict/batch` | Score many records |
| `POST` | `/train` | Train a new model |
| `GET` | `/algorithms` | Algorithms available for a problem type |
| `GET` | `/metrics` | Metrics available for a problem type |

---

## Built with

Python · Streamlit · scikit-learn · XGBoost · LightGBM · Optuna · SHAP · MLflow · FastAPI · Plotly · pandas · Docker

---

## License

MIT
