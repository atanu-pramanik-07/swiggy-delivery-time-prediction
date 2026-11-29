import json
import os
from pathlib import Path

import dagshub
import joblib
import mlflow
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

TRACKING_URI = "https://dagshub.com/atanu-pramanik-07/swiggy-delivery-time-prediction.mlflow"
ROOT_PATH = Path(__file__).parent.parent


@pytest.fixture(scope="module", autouse=True)
def setup_mlflow():
    if os.getenv("MLFLOW_TRACKING_USERNAME") and os.getenv("MLFLOW_TRACKING_PASSWORD"):
        mlflow.set_tracking_uri(TRACKING_URI)
    else:
        dagshub.init(
            repo_owner="atanu-pramanik-07",
            repo_name="swiggy-delivery-time-prediction",
            mlflow=True,
        )


@pytest.fixture(scope="module")
def model_name():
    run_info_path = ROOT_PATH / "run_information.json"
    with open(run_info_path, "r", encoding="utf-8") as f:
        return json.load(f)["model_name"]


@pytest.fixture(scope="module")
def model_pipe(model_name):
    stage = "Staging"
    model_path = f"models:/{model_name}/{stage}"
    model = mlflow.sklearn.load_model(model_path)

    preprocessor_path = ROOT_PATH / "models" / "preprocessor.joblib"
    preprocessor = joblib.load(preprocessor_path)

    return Pipeline(steps=[
        ("preprocess", preprocessor),
        ("regressor", model),
    ])


@pytest.fixture(scope="module")
def test_data():
    test_data_path = ROOT_PATH / "data" / "interim" / "test.csv"
    df = pd.read_csv(test_data_path).dropna()
    X = df.drop(columns=["time_taken"])
    y = df["time_taken"]
    return X, y


@pytest.mark.parametrize("threshold_error", [5])
def test_model_performance(model_name, model_pipe, test_data, threshold_error):
    X, y = test_data
    y_pred = model_pipe.predict(X)
    mean_error = mean_absolute_error(y, y_pred)

    assert mean_error <= threshold_error, (
        f"MAE {mean_error:.2f} exceeds threshold of {threshold_error} minutes"
    )
    print(f"The avg error is {mean_error:.2f}")
    print(f"The {model_name} model passed the performance test")