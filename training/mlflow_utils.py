"""
MLflow utilities for training workflows.

This module centralizes MLflow configuration and logging helpers
used during model training. It ensures consistent experiment
tracking, artifact storage, and reproducibility across runs.
"""
import json
import os
from pathlib import Path

import mlflow


def setup_mlflow():
    """
    Initialize MLflow tracking configuration.

    Sets the tracking URI to a local SQLite-backed store and
    activates the experiment used for Whisper LoRA training runs.

    This function should be called once at the beginning of a
    training job before any MLflow logging occurs.

    Notes:
        - Uses a local SQLite database located at `db/mlflow.db`.
        - Automatically creates the experiment if it does not exist.
        - Suitable for local development and small-team workflows.
        - For production environments, consider migrating to
          a managed MLflow tracking server with Postgres.

    Returns:
        None
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///db/mlflow.db")
    experiment = os.getenv("MLFLOW_EXPERIMENT_NAME", "whisper-lora")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)


def log_config(cfg, output_dir: str):
    """
    Persist and log the training configuration to MLflow.

    Serializes the provided configuration object into a JSON file
    and logs it as an artifact, enabling reproducibility and
    experiment auditing.

    Args:
        cfg:
            Training configuration object. Typically a dataclass
            or structured config containing hyperparameters,
            dataset paths, and runtime settings.

        output_dir (str):
            Directory where the configuration file will be saved
            before being uploaded to MLflow.

    Returns:
        None

    Raises:
        OSError:
            If the configuration file cannot be written.

    Example:
        >>> setup_mlflow()
        >>> with mlflow.start_run():
        >>>     log_config(cfg, "outputs/run_1")
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = output_dir / "training_config.json"
    with open(cfg_path, "w") as f:
        json.dump(cfg.__dict__, f, indent=2)

    mlflow.log_artifact(str(cfg_path))
