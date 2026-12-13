"""MLflow experiment tracking and model registry (champion / challenger aliases)."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from healloop.config import CONFIG_DIR, MLFLOW_URI, RAW_DIR  # noqa: E402

EXPERIMENT = "healloop"


class BundleWrapper(mlflow.pyfunc.PythonModel):
    """Lets the whole HealLoopModel live in the MLflow registry as one pyfunc model."""

    def load_context(self, context):
        with open(context.artifacts["bundle"], "rb") as fh:
            self.bundle = pickle.load(fh)

    def predict(self, context, model_input, params=None):
        return self.bundle.score(model_input)


def setup() -> MlflowClient:
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient(MLFLOW_URI)


def file_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def config_hash() -> str:
    return file_hash([CONFIG_DIR / "subsets.yaml", CONFIG_DIR / "rules.yaml"])


def data_hash(subset: str, extra: list[Path] | None = None) -> str:
    return file_hash([RAW_DIR / f"train_{subset}.txt"] + (extra or []))


def model_name(subset: str) -> str:
    return f"healloop-{subset}"


def log_bundle(bundle, metrics: dict, params: dict, run_name: str, artifacts: dict[str, Path] | None = None,
               register: bool = True) -> tuple[str, str | None]:
    """Log one training run; returns (run_id, registered_version)."""
    client = setup()
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})
        mlflow.set_tags({"subset": bundle.subset, "kind": params.get("kind", "train")})
        with tempfile.TemporaryDirectory() as tmp:
            info_path = Path(tmp) / "train_info.json"
            info_path.write_text(json.dumps(bundle.train_info, indent=2, default=str))
            mlflow.log_artifact(str(info_path))
            imp = bundle.rul.feature_importance(20)
            imp_path = Path(tmp) / "feature_importance.json"
            imp_path.write_text(imp.round(4).to_json())
            mlflow.log_artifact(str(imp_path))
            for name, p in (artifacts or {}).items():
                if Path(p).exists():
                    mlflow.log_artifact(str(p))
            bpath = Path(tmp) / "bundle.pkl"
            with open(bpath, "wb") as fh:
                pickle.dump(bundle, fh)
            version = None
            if register:
                info = mlflow.pyfunc.log_model(name="model", python_model=BundleWrapper(),
                                               artifacts={"bundle": str(bpath)},
                                               registered_model_name=model_name(bundle.subset))
                version = str(info.registered_model_version)
    return run.info.run_id, version


def set_alias(subset: str, alias: str, version: str) -> None:
    setup().set_registered_model_alias(model_name(subset), alias, version)


def get_alias_version(subset: str, alias: str) -> str | None:
    try:
        return setup().get_model_version_by_alias(model_name(subset), alias).version
    except Exception:
        return None


def load_bundle(subset: str, alias: str = "champion"):
    setup()
    m = mlflow.pyfunc.load_model(f"models:/{model_name(subset)}@{alias}")
    return m.unwrap_python_model().bundle


def run_metrics(subset: str, alias: str) -> dict:
    client = setup()
    mv = client.get_model_version_by_alias(model_name(subset), alias)
    return client.get_run(mv.run_id).data.metrics
