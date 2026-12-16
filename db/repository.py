"""
Database Repository Layer
========================

All SQLite interactions for the Whisper Fine-Tuning Prototype live here.

Design goals:
- No SQL inside Streamlit app code
- Single source of truth for persistence
- Easy to swap SQLite for another DB later
"""

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

DB_PATH = Path(
    os.getenv("DATABASE_PATH", Path(__file__).resolve().parent / "annotations.db")
)


def get_connection():
    """Return a SQLite connection."""
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def get_next_pending_clip() -> Optional[Tuple]:
    """
    Fetch the next pending dataset annotation.
    Returns a row tuple or None if exhausted.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, audio_path, ground_truth_text, predicted_text,
               language, source, speaker_id, noise
        FROM dataset_annotations
        WHERE status = 'pending'
        ORDER BY id
        LIMIT 1
        """
    )
    row = cur.fetchone()
    conn.close()
    return row


def update_dataset_annotation(
    row_id: int,
    predicted_text: str,
    corrected_text: str,
    status: str,
):
    """Update annotation result and status."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE dataset_annotations
        SET predicted_text = ?,
            corrected_text = ?,
            status = ?,
            created_at = ?
        WHERE id = ?
        """,
        (
            predicted_text,
            corrected_text,
            status,
            datetime.utcnow().isoformat(),
            row_id,
        ),
    )
    conn.commit()
    conn.close()


def get_approved_count() -> int:
    """Return count of approved dataset annotations."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
            SELECT SUM(cnt) FROM (
                SELECT COUNT(*) AS cnt
                FROM dataset_annotations
                WHERE status = 'approved'

                UNION ALL

                SELECT COUNT(*) AS cnt
                FROM live_annotations
                WHERE status = 'approved'
            )
        """

    )
    count = cur.fetchone()[0]
    conn.close()
    return count


def create_training_run(params: Dict[str, Any]):
    """Create a queued training run."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO training_runs (status, params_json, started_at)
        VALUES (?, ?, ?)
        """,
        (
            "queued",
            json.dumps(params),
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def get_last_training_run() -> Optional[Tuple]:
    """Fetch the most recent training run."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT status, started_at, finished_at, params_json
        FROM training_runs
        ORDER BY id DESC
        LIMIT 1
        """
    )
    row = cur.fetchone()
    conn.close()
    return row


def save_whisper_prediction(row_id: int, predicted_text: str):
    """
    Persist Whisper inference output for a dataset sample.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE dataset_annotations
        SET predicted_text = ?
        WHERE id = ?
        """,
        (predicted_text, row_id),
    )
    conn.commit()
    conn.close()


def save_live_annotation(
    audio_path: str,
    predicted_text: str,
    corrected_text: str,
    language: str,
    source: str,
    noise: str,
):
    """
    Save a live-uploaded audio sample and its transcription.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO live_annotations (
            audio_path,
            predicted_text,
            corrected_text,
            language,
            source,
            noise,
            status,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            audio_path,
            predicted_text,
            corrected_text,
            language,
            source,
            noise,
            "annotated",
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def get_recent_annotations(limit: int = 50):
    """
    Fetch recently annotated samples from both dataset and live sources.
    """
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT *
        FROM (
            SELECT
                id,
                audio_path,
                ground_truth_text,
                predicted_text,
                corrected_text,
                'dataset' AS source_type,
                created_at
            FROM dataset_annotations
            WHERE status = 'annotated'

            UNION ALL

            SELECT
                id,
                audio_path,
                NULL AS ground_truth_text,
                predicted_text,
                corrected_text,
                'live' AS source_type,
                created_at
            FROM live_annotations
            WHERE status = 'annotated'
        )
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,),
    )

    rows = cur.fetchall()
    conn.close()
    return rows


def update_annotation_text(
    row_id: int,
    corrected_text: str,
    source_type: str,
):
    """
    Update the corrected transcription for an annotation.

    Args:
        row_id: Primary key of the annotation
        corrected_text: Updated final transcription
        source_type: 'dataset' or 'live'
    """
    if source_type not in {"dataset", "live"}:
        raise ValueError(f"Invalid source_type: {source_type}")

    table = (
        "dataset_annotations"
        if source_type == "dataset"
        else "live_annotations"
    )

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        f"""
        UPDATE {table}
        SET corrected_text = ?,
            status = 'approved'
        WHERE id = ?
        """,
        (corrected_text, row_id),
    )
    conn.commit()
    conn.close()
