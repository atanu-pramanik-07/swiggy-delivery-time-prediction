import json
import os
import dagshub
import mlflow
import pytest
from mlflow import MlflowClient

TRACKING_URI = "https://dagshub.com/atanu-pramanik-07/swiggy-delivery-time-prediction.mlflow"


@pytest.fixture(scope="module", autouse=True)
def setup_mlflow():
    # In CI, use MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD to avoid interactive login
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
    with open("run_information.json", "r", encoding="utf-8") as f:
        return json.load(f)["model_name"]


@pytest.mark.parametrize("stage", ["Staging"])
def test_load_model_from_registry(model_name, stage):
    client = MlflowClient()
    latest_versions = client.get_latest_versions(name=model_name, stages=[stage])
    latest_version = latest_versions[0].version if latest_versions else None

    assert latest_version is not None, f"No model found at '{stage}' stage for '{model_name}'"

    model_path = f"models:/{model_name}/{stage}"
    model = mlflow.sklearn.load_model(model_path)

    assert model is not None, "Failed to load model from registry"
    print(f"The {model_name} model v{latest_version} ({stage}) loaded successfully")