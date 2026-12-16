import sqlite3

from fastapi.testclient import TestClient

from api.main import app
from api.routes import status as status_module
from api.routes import train as train_module
from db import repository


def create_database(path):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT UNIQUE,
            status TEXT,
            params_json TEXT,
            started_at TEXT,
            finished_at TEXT,
            notes TEXT,
            trained_by TEXT
        );
        """
    )
    connection.close()


def test_health():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_training_job_lifecycle(tmp_path, monkeypatch):
    database = tmp_path / "annotations.db"
    create_database(database)
    monkeypatch.setattr(repository, "DB_PATH", database)
    monkeypatch.setattr(train_module, "get_connection", repository.get_connection)
    monkeypatch.setattr(status_module, "get_connection", repository.get_connection)

    queued_messages = []
    monkeypatch.setattr(train_module, "push_trigger", queued_messages.append)
    monkeypatch.setattr(status_module, "notify_slack", lambda _message: None)

    client = TestClient(app)
    response = client.post(
        "/train",
        json={
            "params": {"model_name": "openai/whisper-tiny", "num_epochs": 1},
            "trained_by": "test-suite",
        },
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    assert queued_messages[0]["job_id"] == job_id

    response = client.get(f"/status/{job_id}")
    assert response.status_code == 200
    assert response.json()["status"] == "queued"

    response = client.post(
        "/status/update",
        json={
            "job_id": job_id,
            "status": "completed",
            "model_name": "openai/whisper-tiny",
            "message": "done",
        },
    )
    assert response.status_code == 200
    assert client.get(f"/status/{job_id}").json()["status"] == "completed"


def test_unknown_job_returns_404(tmp_path, monkeypatch):
    database = tmp_path / "annotations.db"
    create_database(database)
    monkeypatch.setattr(repository, "DB_PATH", database)
    monkeypatch.setattr(status_module, "get_connection", repository.get_connection)

    response = TestClient(app).get("/status/not-found")
    assert response.status_code == 404
