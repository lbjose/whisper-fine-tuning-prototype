"""
Initialize SQLite database for annotation workflows.
"""

import os
import sqlite3
from pathlib import Path

DB_PATH = Path(os.getenv("DATABASE_PATH", "db/annotations.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

# Dataset annotations (Svarah, pre-annotated)
cur.execute("""
CREATE TABLE IF NOT EXISTS dataset_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    audio_path TEXT UNIQUE,
    ground_truth_text TEXT,
    predicted_text TEXT,
    corrected_text TEXT,
    language TEXT,
    source TEXT,
    speaker_id TEXT,
    noise TEXT,
    status TEXT,
    created_at TEXT
)
""")

# Live upload annotations
cur.execute("""
CREATE TABLE IF NOT EXISTS live_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    audio_path TEXT UNIQUE,
    predicted_text TEXT,
    corrected_text TEXT,
    language TEXT,
    source TEXT,
    noise TEXT,
    status TEXT,
    created_at TEXT
)
""")


cur.execute("""
CREATE TABLE IF NOT EXISTS training_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    status TEXT,          -- queued / running / completed / failed
    params_json TEXT,
    started_at TEXT,
    finished_at TEXT,
    notes TEXT,
    trained_by TEXT
)
""")

# Lightweight migration for databases created by older versions.
columns = {row[1] for row in cur.execute("PRAGMA table_info(training_runs)")}
if "trained_by" not in columns:
    cur.execute("ALTER TABLE training_runs ADD COLUMN trained_by TEXT")


conn.commit()
conn.close()

print(f"Database initialized at {DB_PATH}")
