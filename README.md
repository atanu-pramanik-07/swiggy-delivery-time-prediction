<div align="center">

# 🛵 Swiggy Delivery Time Prediction

**Predict food-delivery ETAs in minutes from order, rider, traffic and weather data, and ship the model with a fully automated MLOps pipeline.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Stacking-2ECC71)
![MLflow](https://img.shields.io/badge/MLflow-DagsHub-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-Pipeline-945DD6?logo=dvc&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![AWS EC2](https://img.shields.io/badge/Deployed%20on-AWS%20EC2-FF9900?logo=amazonec2&logoColor=white)

[![Delivery ETA app demo](./delivery-eta-demo.gif)](./delivery-eta-demo.gif)

*Pick a preset or enter a custom order, get an ETA in minutes, and compare recent predictions.*

[Results](#-model-results) • [Approach](#-how-i-improved-the-model) • [Architecture](#-architecture) • [Run Locally](#-run-locally) • [API](#-api) • [CI/CD](#-cicd--ec2-deployment) • [Structure](#-project-structure)

</div>

---

## ✨ Highlights

- 📉 **35.6% lower MAE** than the linear baseline (4.69 → 3.02 min), with **R² up from 0.60 to 0.84**
- 🧪 **9 notebooks** covering cleaning, EDA, missing-data strategies, model selection, tuning and stacking
- 🔁 **Reproducible DVC pipeline** from raw CSV to a registered model
- 📦 **Experiment tracking and model registry** with MLflow on DagsHub
- 🐳 **Dockerized FastAPI app** with an interactive ETA dashboard
- 🚀 **GitHub Actions CI/CD** that gates on model quality, then deploys to **AWS EC2**

---

## 📊 Model Results

Moving from the linear baseline to LightGBM cut mean absolute error by **1.67 minutes** (**35.6%**) and lifted R² from **0.60 to 0.84**.

| Notebook experiment | Evaluation | MAE ↓ | R² ↑ |
| --- | --- | ---: | ---: |
| [Linear Regression baseline](notebooks/Baseline%20Model.ipynb) | 80/20 split, complete rows | 4.69 min | 0.60 |
| [Random Forest with imputation](notebooks/Exp%201%20Drop%20vs%20Impute.ipynb) | 80/20 split, rows with missing values retained | 3.30 min | 0.80 |
| [Random Forest with complete rows](notebooks/Exp%201%20Drop%20vs%20Impute.ipynb) | 80/20 split, complete rows | 3.09 min | 0.83 |
| [LightGBM model selection](notebooks/Exp%202%20Model%20Selection.ipynb) | 80/20 split used for model selection | **3.02 min** | **0.84** |
| [Final stacking pipeline](notebooks/Final%20Pipeline.ipynb) | 3-fold CV on the training split | 3.068 min | — |

> **How to read this:** MAE is the average gap, in minutes, between predicted and actual delivery time. R² is the share of delivery-time variation the model explains.

> ⚠️ **Evaluation caveats**
> - The LightGBM search used the 20% split to choose models, so its score is a **validation result**.
> - The missing-data experiments score different sets of orders, because dropping rows changes the data.
> - The stack's CV score uses a different protocol, so the notebooks do **not** show that it beats LightGBM on an independent holdout.

---

## 🧠 How I Improved the Model

| Step | What I did |
| :-: | --- |
| **1️⃣ Clean and engineer** | Standardized missing-value markers, removed invalid ages and ratings, and flagged bad coordinates. Built Haversine distance, pickup wait, time of day, weekend flag and distance bands. See the [cleaning](notebooks/Data%20Cleaning.ipynb) and [EDA](notebooks/EDA.ipynb) notebooks. |
| **2️⃣ Handle missing data** | Compared dropping rows, mode/KNN imputation and missing-value indicators. Random Forest had the lowest observed MAE on complete rows, so later experiments used them. |
| **3️⃣ Compare six regressors** | Evaluated SVR, Random Forest, KNN, Gradient Boosting, XGBoost and LightGBM. LightGBM had the lowest MAE. Tree models capture interactions such as distance × traffic that the linear baseline can only model additively. |
| **4️⃣ Tune with Optuna** | [50 LightGBM trials](notebooks/Exp%203%20LGBM%20HP%20Tuning.ipynb) and [20 Random Forest trials](notebooks/Exp%204%20RF%20HP%20Tuning.ipynb), each scored with 5-fold CV on MAE. |
| **5️⃣ Stack the best models** | Combined Random Forest and LightGBM and compared Linear Regression, KNN and Decision Tree as the [meta-model](notebooks/Exp%205%20Stacking%20Regressor%20HP%20Tuning.ipynb). Linear Regression won (12 of 20 trials, lowest mean MAE). `TransformedTargetRegressor` with a `PowerTransformer` converts predictions back to minutes. |

---

## 🏗 Architecture

```mermaid
flowchart LR
    A[Raw CSV<br/>45,593 orders] --> B[Data Cleaning]
    B --> C[Train/Test Split<br/>75/25]
    C --> D[Preprocessing]
    D --> E[Training<br/>RF + LightGBM Stack]
    E --> F[Evaluation]
    F --> G[(MLflow Registry<br/>DagsHub)]
    G --> H[FastAPI App]
    H --> I[Docker Image]
    I --> J[AWS EC2]
```

The pipeline stages are defined in [`dvc.yaml`](dvc.yaml). Parameters live in [`params.yaml`](params.yaml). The automated pipeline uses a **75/25 split**, while the exploratory notebooks use **80/20**.

---

## 🚀 Run Locally

**Prerequisites:** Python 3.13, a DagsHub token, and access to the `Production` model in the project's DagsHub MLflow registry.

The app needs `run_information.json` and `models/preprocessor.joblib`. If they are missing, restore them from the DVC remote (requires AWS credentials with access):

```bash
python -m pip install "dvc[s3]"
dvc pull run_information.json models/preprocessor.joblib
```

<details open>
<summary><b>🪟 Windows PowerShell</b></summary>

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dockers.txt

$env:DAGSHUB_USER_TOKEN = "<your-dagshub-token>"
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```
</details>

<details open>
<summary><b>🐳 Docker</b></summary>

```bash
export DAGSHUB_USER_TOKEN="<your-dagshub-token>"

docker build -t swiggy-delivery-app .
docker run --rm -p 8000:8000 -e DAGSHUB_USER_TOKEN swiggy-delivery-app
```
</details>

Then open the [web app](http://localhost:8000/) or the [interactive API docs](http://localhost:8000/docs).

---

## 🔌 API

| Method | Endpoint | Description |
| :-: | --- | --- |
| `GET` | `/` | Delivery ETA dashboard with scenario presets and session prediction history |
| `POST` | `/predict` | Validates inputs, runs preprocessing and inference, returns `pred` in minutes |
| `GET` | `/health` | Application health check |
| `GET` | `/docs` | Swagger UI with request schema and field examples |

---

## ⚙️ CI/CD & EC2 Deployment

Every change goes through the [GitHub Actions workflow](.github/workflows/ci-cd.yaml):

```mermaid
flowchart LR
    P[Push] --> S1[Pull artifacts<br/>from S3]
    S1 --> S2[Test Staging model<br/>registry + performance]
    S2 --> G{MAE ≤ 5 min?}
    G -- No --> X[❌ Pipeline fails]
    G -- Yes --> S3[Promote model<br/>to Production]
    S3 --> S4[Build Docker image]
    S4 --> S5[Push image]
    S5 --> S6[Deploy to AWS EC2]
```

| Stage | What happens |
| --- | --- |
| **Pull artifacts** | DVC-tracked artifacts are fetched from S3 |
| **Test** | [`test_model_registry.py`](tests/test_model_registry.py) and [`test_model_perf.py`](tests/test_model_perf.py) run against the Staging model |
| **Quality gate** | Promotion only proceeds if the Staging model's MAE is **at most 5 minutes** |
| **Promote** | [`promote_model_to_prod.py`](scripts/promote_model_to_prod.py) moves the model to Production |
| **Build and push** | The Docker image is built and pushed |
| **Deploy** | The image is deployed to an **AWS EC2** instance |

---

## 🧱 Tech Stack

| Layer | Tools |
| --- | --- |
| **Modeling** | scikit-learn, LightGBM, XGBoost, Optuna |
| **Experiment tracking** | MLflow, DagsHub |
| **Data and pipeline versioning** | DVC with an S3 remote |
| **Serving** | FastAPI, Uvicorn, vanilla JS dashboard |
| **Packaging** | Docker |
| **CI/CD** | GitHub Actions |
| **Hosting** | AWS EC2 |

---

## 📁 Project Structure

```text
.
├── README.md
├── delivery-eta-demo.gif          # App demo shown at the top of the README
├── app.py                         # FastAPI prediction endpoint and static app
├── static/
│   ├── index.html                 # Delivery ETA dashboard
│   ├── app.js                     # Scenario presets and prediction history
│   └── styles.css
├── notebooks/
│   ├── Data Cleaning.ipynb
│   ├── EDA.ipynb
│   ├── Baseline Model.ipynb
│   ├── Exp 1 Drop vs Impute.ipynb
│   ├── Exp 2 Model Selection.ipynb
│   ├── Exp 3 LGBM HP Tuning.ipynb
│   ├── Exp 4 RF HP Tuning.ipynb
│   ├── Exp 5 Stacking Regressor HP Tuning.ipynb
│   └── Final Pipeline.ipynb
├── src/
│   ├── data/
│   │   ├── data_cleaning.py
│   │   └── data_preparation.py
│   ├── features/
│   │   └── data_preprocessing.py
│   └── models/
│       ├── train.py
│       ├── evaluation.py
│       └── register_model.py
├── data/
│   ├── raw/                       # Source CSV and its DVC tracking file
│   ├── cleaned/                   # Cleaned dataset
│   ├── interim/                   # Train and test splits
│   └── processed/                 # Transformed train and test data
├── models/
│   ├── preprocessor.joblib        # Fitted preprocessor used by FastAPI
│   ├── model.joblib               # Trained regressor with target transformation
│   ├── stacking_regressor.joblib
│   └── power_transformer.joblib
├── scripts/
│   ├── data_clean.py              # Feature preparation for API requests
│   ├── promote_model_to_prod.py
│   └── sample_predictions.py
├── tests/
│   ├── test_model_registry.py
│   └── test_model_perf.py
├── .github/
│   └── workflows/
│       └── ci-cd.yaml             # Model checks, Docker build, and EC2 deployment
├── dvc.yaml                       # Pipeline stages
├── dvc.lock                       # Recorded pipeline dependencies and outputs
├── params.yaml                    # Split and model settings
├── run_information.json           # MLflow run and model metadata
├── Dockerfile
├── requirements-dockers.txt       # App runtime dependencies
└── requirements-dev.txt           # Training and testing dependencies
```

---

<div align="center">

**Built by Atanu Pramanik**

⭐ If you found this project useful, consider giving it a star!

</div>