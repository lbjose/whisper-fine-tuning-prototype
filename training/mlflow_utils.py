"""
MLflow utilities for training workflows.

This module centralizes MLflow configuration and logging helpers
used during model training. It ensures consistent experiment
tracking, artifact storage, and reproducibility across runs.
"""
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
    mlflow.set_tracking_uri("sqlite:///db/mlflow.db")
    mlflow.set_experiment("whisper-lora")
