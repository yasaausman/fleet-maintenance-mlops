"""MLflow helpers: log a fitted pipeline, register it, and move the 'champion' alias."""
import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from fleet.config import EXPERIMENT, MLFLOW_URI, MODEL_NAME
from fleet.features import FEATURES

# Models are saved with skops (MLflow 3 default), which refuses to load unknown types instead of
# running arbitrary pickle code. These are the only extra types our pipeline needs.
TRUSTED_TYPES = ["numpy.dtype", "sklearn.compose._column_transformer._RemainderColsList"]


def setup():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient()


def log_and_register(pipe, sample_df, tags: dict) -> str:
    """Call inside an active run. Returns the new model version."""
    X = sample_df[FEATURES].head(50)
    sig = infer_signature(X, pipe.predict_proba(X)[:, 1])
    info = mlflow.sklearn.log_model(pipe, name="model", signature=sig, input_example=X.head(3),
                                    registered_model_name=MODEL_NAME,
                                    skops_trusted_types=TRUSTED_TYPES)
    client = MlflowClient()
    version = str(info.registered_model_version)
    for k, v in tags.items():
        client.set_model_version_tag(MODEL_NAME, version, k, str(v))
    return version


def set_champion(version: str):
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)


def champion():
    """(version, tags, model) for the current champion, or None if there is none yet."""
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except mlflow.exceptions.MlflowException:
        return None
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    return mv.version, dict(mv.tags), model
