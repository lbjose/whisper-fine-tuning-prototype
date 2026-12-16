"""
Dataset loader for Whisper fine-tuning.

This module provides a PyTorch Dataset implementation that reads
approved speech annotations from a SQLite database, performs
audio normalization, and returns model-ready samples.

Key responsibilities:
- Fetch approved annotations from multiple tables
- Load audio files from disk
- Convert stereo audio to mono
- Resample audio to the target sampling rate
- Return tensors compatible with Whisper training pipelines
"""

import sqlite3

import librosa
import soundfile as sf
import torch
from torch.utils.data import Dataset

TARGET_SR = 16000


class WhisperAnnotationDataset(Dataset):
    """
    PyTorch Dataset for loading approved speech annotations.

    This dataset pulls audio-transcription pairs from a SQLite database
    and prepares them for Whisper fine-tuning.

    Processing performed per sample:
    - Loads waveform using SoundFile
    - Converts multi-channel audio to mono
    - Resamples audio to the target sampling rate (16 kHz)
    - Converts audio into a float32 tensor

    The dataset aggregates records from both offline annotation
    workflows and live correction pipelines, ensuring that only
    human-approved transcripts are used for training.

    Args:
        db_path:
            Path to the SQLite database containing annotation tables.

    Attributes:
        db_path:
            Database location used for fetching samples.

        rows:
            Cached list of (audio_path, transcript) tuples.
            Loaded once during initialization to avoid repeated
            database queries during training.
    """
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.rows = self._load_rows()

    def _load_rows(self):
        """
        Fetch approved annotation records from the database.

        Combines results from both dataset_annotations and
        live_annotations tables to produce a unified training set.

        Returns:
            List[Tuple[str, str]]:
                A list of (audio_path, corrected_text) pairs.
        """
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute(
            """
            SELECT audio_path, corrected_text
            FROM dataset_annotations
            WHERE status = 'approved'

            UNION ALL

            SELECT audio_path, corrected_text
            FROM live_annotations
            WHERE status = 'approved'
            """
        )
        rows = cur.fetchall()
        conn.close()
        return rows

    def __len__(self):
        """
        Return the total number of approved samples available.

        Required by PyTorch for dataset iteration.

        Returns:
            int: Number of dataset samples.
        """
        return len(self.rows)

    def __getitem__(self, idx):
        """
        Retrieve and preprocess a single training sample.

        Args:
            idx:
                Index of the sample to retrieve.

        Returns:
            Dict[str, Any]:
                {
                    "audio": Float tensor containing the waveform,
                    "text": Ground-truth transcription
                }
        """
        audio_path, text = self.rows[idx]

        audio, sr = sf.read(audio_path)

        # mono
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # resample
        if sr != TARGET_SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)

        return {
            "audio": torch.tensor(audio, dtype=torch.float32),
            "text": text,
        }

    def get_all(self):
        """
        Return all cached annotation rows.

        Returns:
            List[Tuple[str, str]]: All dataset records.
        """
        return self.rows
