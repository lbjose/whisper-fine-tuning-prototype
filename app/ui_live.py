"""
Live transcription UI for the Whisper fine-tuning prototype.

This module provides an interface for uploading new audio samples,
running Whisper inference on demand, and saving corrected transcripts
for future training and analysis.
"""

from pathlib import Path
from uuid import uuid4

import soundfile as sf
import streamlit as st

from app.whisper_utils import run_whisper
from db import repository as repo


def reset_live_uploader():
    st.session_state.pop("live_audio_uploader", None)
    st.session_state.pop("live_prediction", None)


def render_live_tab():
    """
    Render the live transcription interface.

    Allows users to upload an audio file, optionally run Whisper
    inference, review the generated transcript, and save corrected
    results to the database as new annotation samples.
    """

    st.markdown(
        """
        Upload an audio file to generate a Whisper transcription.
        You can review and correct the output before saving it
        as a new annotation sample.
        """
    )
    if "live_prediction" not in st.session_state:
        st.session_state.live_prediction = None

    uploaded_file = st.file_uploader(
        "Upload audio file",
        type=["wav", "mp3"],
        key="live_audio_uploader"
    )

    if not uploaded_file:
        st.info("Please upload an audio file to begin.")
        return

    # ---- Save uploaded file locally ----
    save_dir = Path("data/raw/self_recorded")
    save_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(uploaded_file.name).name
    audio_path = save_dir / f"{uuid4().hex}_{safe_name}"
    with open(audio_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # ---- Load and play audio ----
    audio, sr = sf.read(audio_path)
    st.audio(audio, sample_rate=sr)

    # ---- Whisper inference (on demand) ----
    prediction = None
    if st.button("▶ Run Whisper Inference", key="live_run_whisper"):
        with st.spinner("Running Whisper..."):
            st.session_state.live_prediction = run_whisper(audio, sr)
    prediction = st.session_state.live_prediction

    if prediction:
        st.text_area(
            "Whisper Prediction",
            prediction,
            disabled=True,
            height=120,
        )

        corrected = st.text_area(
            "Final Transcription",
            prediction,
            height=120,
        )

        if st.button("Save Sample", type="primary", key="live_save", on_click=reset_live_uploader):
            repo.save_live_annotation(
                audio_path=str(audio_path),
                predicted_text=prediction,
                corrected_text=corrected,
                language="en",
                source="live_upload",
                noise="unknown",
            )
            st.success("Live sample saved successfully")
            st.rerun()
