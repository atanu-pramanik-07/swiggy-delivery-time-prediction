import json
import os
from pathlib import Path

import dagshub
import mlflow
import pytest
from mlflow import MlflowClient

TRACKING_URI = "https://dagshub.com/atanu-pramanik-07/swiggy-delivery-time-prediction.mlflow"
ROOT_PATH = Path(__file__).parent.parent


@pytest.fixture(scope="module", autouse=True)
def setup_mlflow():
    # Map DAGSHUB_USER_TOKEN from GitHub Actions directly to MLflow env vars
    token = os.getenv("DAGSHUB_USER_TOKEN")
    if token:
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", "atanu-pramanik-07")
        os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", token)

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
    with open(ROOT_PATH / "run_information.json", "r", encoding="utf-8") as f:
        return json.load(f)["model_name"]


def test_load_model_from_registry(model_name):
    client = MlflowClient()

    stage = None
    latest_version = None
    for candidate in ("Staging", "Production"):
        versions = client.get_latest_versions(name=model_name, stages=[candidate])
        if versions:
            stage = candidate
            latest_version = versions[0].version
            break

    assert latest_version is not None, (
        f"No model found in Staging or Production for '{model_name}'"
    )

    model_path = f"models:/{model_name}/{stage}"
    model = mlflow.sklearn.load_model(model_path)

    assert model is not None, "Failed to load model from registry"
    print(f"The {model_name} model v{latest_version} ({stage}) loaded successfully")