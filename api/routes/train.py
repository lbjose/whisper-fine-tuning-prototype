"""
Training router.

This module provides an endpoint to create and queue new model
training jobs. When a request is received, a job record is
persisted in the database and a trigger is sent to the training
broker for asynchronous execution.
"""
import json
import uuid

# from datetime import datetime, timezone
from fastapi import APIRouter

from api.models import TrainRequest, TrainResponse
from broker.queue import push_trigger
from db.repository import get_connection

router = APIRouter(prefix="/train", tags=["train"])


@router.post("", response_model=TrainResponse)
def create_training(req: TrainRequest):
    """
    Create and queue a new training job.

    This endpoint:

    1. Generates a unique job ID.
    2. Stores the training request in the `training_runs` table.
    3. Marks the job status as **queued**.
    4. Sends a trigger message to the training broker for
       asynchronous processing.

    The job timestamps are initialized to the current UTC time
    for traceability until the worker updates them.

    Args:
        req (TrainRequest):
            Training configuration payload containing:

            - params (dict): Model training parameters
            - notes (str | None): Optional job notes
            - trained_by (str | None): Identifier of the user/system
              initiating the training

    Returns:
        dict:
            Confirmation response with the created job metadata.

            Example:
                {
                    "job_id": "<uuid>",
                    "status": "queued"
                }

    Notes:
        - Training execution is asynchronous.
        - The returned job_id should be used to poll the
          `/status/{job_id}` endpoint.
    """
    job_id = str(uuid.uuid4())
    # now = datetime.now(timezone.utc).isoformat()
    conn = get_connection()
    cur = conn.cursor()
    notes = req.notes
    trained_by = req.trained_by
    cur.execute("""
        INSERT INTO training_runs (
            run_id, status, params_json, started_at, finished_at, notes, trained_by
        )
        VALUES (?, ?, ?, NULL, NULL, ?, ?)
    """, (
        job_id,
        "queued",
        json.dumps(req.params),
        # now,
        # now,
        notes,
        trained_by
    ))
    conn.commit()
    conn.close()
    req.params["job_id"] = job_id
    push_trigger(req.params)
    return {
        "job_id": job_id,
        "status": "queued"
    }
