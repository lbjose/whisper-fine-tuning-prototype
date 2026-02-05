"""
Status API router.

This module provides endpoints to retrieve and update the status of
training jobs stored in the database. It is typically used by training
orchestration services and UI dashboards to monitor job progress.
"""

import json

from fastapi import APIRouter, HTTPException
from api.models import StatusUpdate, JobStatusResponse
from db.repository import get_connection

router = APIRouter(prefix="/status", tags=["status"])


@router.get("/{job_id}", response_model=JobStatusResponse)
def get_status(job_id: str):
    """
    Retrieve the status of a training job.

    Fetches the training run metadata from the database using the
    provided job ID and returns structured job details.

    Args:
        job_id (str):
            Unique identifier of the training run.

    Returns:
        dict:
            A dictionary containing:
            - job_id (str): Training run ID
            - status (str): Current job status
            - params (dict): Parsed training parameters
            - started_at (str | None): Job start timestamp
            - finished_at (str | None): Job completion timestamp
            - notes (str | None): Optional status notes or messages

    Raises:
        HTTPException:
            404 error if the job is not found.
    """
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT run_id, status, params_json, started_at, finished_at, notes
        FROM training_runs
        WHERE run_id = ?
    """, (job_id,))

    row = cur.fetchone()
    conn.close()

    if not row:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "job_id": row[0],
        "status": row[1],
        "params": json.loads(row[2]),
        "started_at": row[3],
        "finished_at": row[4],
        "notes": row[5]
    }



@router.post("/update")
def update_status(update: StatusUpdate):
    """
    Update the status of a training job.

    Modifies the job record based on the provided status update:

    - Sets `started_at` when status becomes **running**
    - Sets `finished_at` when status becomes **completed** or **failed**
    - Updates optional notes/messages
    - Persists changes to the database

    Args:
        update (StatusUpdate):
            Request body containing:

            - job_id (str): Training run identifier
            - status (str): New job status
            - message (str | None): Optional status message

    Returns:
        dict:
            Confirmation response indicating success.

            Example:
                {"update": True}

    Raises:
        HTTPException:
            404 error if the specified job does not exist.
    """
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT run_id FROM training_runs WHERE run_id = ?", (update.job_id,))
    if not cur.fetchone():
        raise HTTPException(status_code=404, detail="Job not found")

    fields = []
    values = []

    fields.append("status = ?")
    values.append(update.status)

    if update.status == "running":
        fields.append("started_at = datetime('now')")

    if update.status in ["completed", "failed"]:
        fields.append("finished_at = datetime('now')")

    if update.message:
        fields.append("notes = ?")
        values.append(update.message)

    values.append(update.job_id)

    query = f"UPDATE training_runs SET {', '.join(fields)} WHERE run_id = ?"
    cur.execute(query, tuple(values))
    conn.commit()
    conn.close()
    return {"update": True}
