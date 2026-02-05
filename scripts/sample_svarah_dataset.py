"""
Svarah Dataset Sampling Script (SQLite-backed)
==============================================

Samples a balanced ~1 hour subset from the AI4Bharat Svarah dataset
and persists metadata directly into SQLite.

Design goals:
- Idempotent (safe to re-run)
- Balanced by Indian state (accent proxy)
- Suitable for LoRA fine-tuning on limited GPUs
"""

from collections import defaultdict
from pathlib import Path
from datetime import datetime, timezone
import sqlite3

from datasets import load_dataset
import soundfile as sf



TARGET_TOTAL_SECONDS = 60 * 60        # 1 hour
MAX_SECONDS_PER_STATE = 180           # 3 minutes per state
MAX_CLIP_SECONDS = 20
OUT_DIR = Path("data/raw/svarah")
DB_PATH = Path("db/annotations.db")


def get_db_connection():
    """
    Create and return a SQLite database connection.

    The connection targets the annotations database used to
    track dataset metadata for transcription workflows.

    Returns:
        sqlite3.Connection:
            Active connection to the SQLite database.
    """
    return sqlite3.connect(DB_PATH)


def insert_dataset_row(
    cursor,
    audio_path,
    ground_truth_text,
    language,
    source,
    speaker_id,
    noise,
    status,
    created_at,
):
    """
    Insert a dataset annotation row into SQLite.

    Uses `INSERT OR IGNORE` to ensure idempotency, preventing
    duplicate records when the script is re-run.

    Args:
        cursor (sqlite3.Cursor): Active database cursor.
        audio_path (Path | str): Filesystem path to the stored audio clip.
        ground_truth_text (str): Reference transcription provided by the dataset.
        language (str): Language code associated with the audio.
        source (str): Dataset origin (e.g., "svarah").
        speaker_id (str): Speaker identifier or proxy attribute such as state.
        noise (str): Noise classification or placeholder if unknown.
        status (str): Annotation lifecycle state (e.g., pending, reviewed).
        created_at (str): ISO-formatted UTC timestamp.

    Returns:
        None

    Design Notes:
        - `predicted_text` and `corrected_text` are initialized
          as NULL to support downstream transcription workflows.
    """
    cursor.execute(
        """
        INSERT OR IGNORE INTO dataset_annotations (
            audio_path,
            ground_truth_text,
            predicted_text,
            corrected_text,
            language,
            source,
            speaker_id,
            noise,
            status,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(audio_path),
            ground_truth_text,
            None,
            None,
            language,
            source,
            speaker_id,
            noise,
            status,
            created_at,
        ),
    )


def sample_svarah_dataset():
    """
    Sample a balanced subset of the Svarah dataset and persist metadata.

    The function iterates through the dataset, filters clips based on
    duration constraints, enforces per-state balancing, writes audio
    locally, and records annotation metadata in SQLite.

    Sampling Strategy:
        - Caps total duration to ~1 hour.
        - Limits each state to ~3 minutes to reduce accent bias.
        - Skips clips longer than 20 seconds to maintain
          training efficiency.

    Workflow:
        1. Create output directory.
        2. Load dataset split.
        3. Filter clips by duration.
        4. Enforce state-level quotas.
        5. Save audio files.
        6. Insert metadata into SQLite.
        7. Commit transaction.

    Returns:
        None
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("ai4bharat/Svarah", split="test")

    conn = get_db_connection()
    cur = conn.cursor()

    state_seconds = defaultdict(float)
    total_seconds = 0.0
    file_idx = 0
    now = datetime.now(timezone.utc).isoformat()

    for row in ds:
        if total_seconds >= TARGET_TOTAL_SECONDS:
            break

        audio_dict = row["audio_filepath"]
        audio = audio_dict["array"]
        sr = audio_dict["sampling_rate"]
        duration = audio.shape[0] / sr

        # Clip-level filtering
        if duration > MAX_CLIP_SECONDS:
            continue

        state = row.get("native_place_state", "unknown") or "unknown"
        if state_seconds[state] + duration > MAX_SECONDS_PER_STATE:
            continue

        # Save audio
        fname = f"svarah_{file_idx:05d}.wav"
        out_path = OUT_DIR / fname
        sf.write(out_path, audio, sr)

        # Persist metadata
        insert_dataset_row(
            cursor=cur,
            audio_path=out_path,
            ground_truth_text=row["text"],
            language="en",
            source="svarah",
            speaker_id=state,
            noise="unknown",
            status="pending",
            created_at=now,
        )

        state_seconds[state] += duration
        total_seconds += duration
        file_idx += 1

    conn.commit()
    conn.close()

    print("Sampling complete")
    print(f"Total clips: {file_idx}")
    print(f"Total duration (min): {round(total_seconds / 60, 2)}")
    print(f"States covered: {len(state_seconds)}")


def main():
    """
    Script entrypoint.

    Executes the dataset sampling pipeline. Intended to be run
    as a standalone utility during dataset preparation stages
    of the training workflow.

    Returns:
        None
    """
    sample_svarah_dataset()


if __name__ == "__main__":
    main()
