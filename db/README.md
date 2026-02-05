# Database

This project uses SQLite for managing annotation state.

## Tables

- dataset_annotations: pre-annotated dataset audio (Svarah)
- live_annotations: user-uploaded audio

The database is initialized using `init_db.py` and is not committed to version control.
